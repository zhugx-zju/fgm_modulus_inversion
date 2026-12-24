"""Shape-grouped dataset loading and equivalent modulus calculation."""
from bisect import bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from fgm_asm.load_case import displacement_to_dofs
from .utils_data import ARRAY_NAMES, SHARED_FIELDS, SPLITS
from .utils_process import GridDataset, ShapeBatchSampler
from .utils_test import generate_noise_data


def apparent_modulus_MPa(displacement_mm, conditions_physical, thickness_mm, min_axial_strain):
    """Return [B,1,1,1] equivalent moduli from the width-averaged axial extension."""
    length, width, force = conditions_physical.double().unbind(dim=1)
    axial = displacement_mm[:, 0]
    end_difference = axial[:, :, -1].double() - axial[:, :, 0].double()
    extension = (end_difference.sum(dim=1) - 0.5 * (end_difference[:, 0] + end_difference[:, -1])) / (axial.shape[1] - 1)
    strain = extension / length
    valid = torch.isfinite(strain) & (strain >= min_axial_strain)
    scale = (force / (width * thickness_mm)) / torch.where(valid, strain, torch.nan)
    return scale[:, None, None, None]


def _noisy_displacement(displacement, parent, seed, epoch, fixed_percent, levels):
    sequence = np.random.SeedSequence([seed, epoch, parent])
    level = float(np.random.default_rng(sequence.spawn(1)[0]).choice(levels)) if levels else fixed_percent
    if level == 0.0:
        return displacement
    noise_seed = int(sequence.generate_state(1)[0])
    return generate_noise_data(displacement.double(), noise_level=level, seed=noise_seed)


class GridCollator:
    """Collate variable-grid samples into normalized and physical batch tensors."""

    def __init__(self, manifest, settings, *, training):
        self.normalization = dict(manifest['normalization'])
        self.thickness = float(manifest['configuration']['thickness_mm'])
        self.nu = float(manifest['configuration']['nu'])
        self.noise_percent = float(settings['noise_percent'])
        if not np.isfinite(self.noise_percent) or self.noise_percent < 0:
            raise ValueError('noise_percent must be nonnegative and finite')
        self.seed, self.epoch, self.training = settings['seed'], 0, training
        self.train_noise_levels = tuple(settings.get('train_noise_levels', ())) if training else ()
        self.noise_enabled = bool(self.noise_percent or any(self.train_noise_levels))
        dtype = settings['tensor_dtype']
        if dtype not in ('float32', 'float64'):
            raise ValueError('tensor_dtype must be float32 or float64')
        self.numpy_dtype, self.dtype = np.dtype(dtype), getattr(torch, dtype)

    def __call__(self, samples):
        shape = samples[0]['shape']
        if any(s['shape'] != shape for s in samples):
            raise ValueError('A batch must contain one complete (Ny,Nx) shape')
        if any(not np.array_equal(samples[0]['topology'][k], s['topology'][k])
               for s in samples for k in SHARED_FIELDS):
            raise ValueError('One batch must share topology/boundary indices')
        arrays = {key: np.stack([s[key] for s in samples]) for key in ARRAY_NAMES}
        if (any(not np.isfinite(value).all() for value in arrays.values())
                or np.any(arrays['output'] <= 0)
                or not np.array_equal(arrays['dof'], displacement_to_dofs(arrays['input']))):
            raise ValueError('Invalid values or displacement/DOF pairing in batch')
        if self.noise_enabled:
            noisy = []
            for values, sample in zip(arrays['input'], samples):
                parent = int(sample['parameters']['parent_id'][0])
                noisy.append(_noisy_displacement(
                    torch.from_numpy(values), parent, self.seed,
                    self.epoch, self.noise_percent, self.train_noise_levels).numpy())
            arrays['input'] = np.asarray(noisy, dtype=self.numpy_dtype)
        observed = arrays['input'].astype(self.numpy_dtype)
        arrays['dof'] = displacement_to_dofs(observed)
        tensor = lambda value: torch.from_numpy(np.asarray(value).copy())
        conditions = np.stack([s['conditions_physical'] for s in samples]).astype(np.float64)
        scales = self.normalization
        batch = dict(
            input=tensor(observed / scales['displacement_mm']).to(self.dtype),
            output=tensor(arrays['output'].astype(self.numpy_dtype) / scales['modulus_MPa']).to(self.dtype),
            conditions=tensor(conditions / np.array([scales['length_mm'], scales['length_mm'], scales['force_N']])).to(self.dtype),
            conditions_physical=tensor(conditions),
            dof=tensor(arrays['dof']).to(self.dtype),
            parameters={key: tensor(np.stack([s['parameters'][key] for s in samples]))
                        for key in samples[0]['parameters']},
            topology={key: tensor(samples[0]['topology'][key]).long() for key in SHARED_FIELDS},
            shape=shape, normalization=scales, thickness_mm=self.thickness, nu=self.nu,
        )
        if any(not torch.isfinite(batch[k]).all() for k in ('input', 'output', 'conditions')):
            raise ValueError('Normalization produced non-finite network quantities')
        return batch


class GridDataLoader(DataLoader):
    def set_epoch(self, epoch: int):
        self.batch_sampler.set_epoch(epoch)
        self.collate_fn.epoch = epoch if self.collate_fn.training else 0


def resolve_device(requested='auto'):
    if requested == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    device = torch.device(requested)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use device=auto or a CUDA-enabled PyTorch environment')
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    return device


class ResidentGridLoader:
    """Preload shape-grouped tensors onto the target device with online noise augmentation."""

    def __init__(self, dataset, manifest, settings, device):
        self.dataset = dataset
        self.device = device
        self.batch_sampler = ShapeBatchSampler(
            dataset, settings['batch_size'], shuffle=dataset.split == 'train', seed=settings['seed'])
        self.seed, self.epoch, self.training = settings['seed'], 0, dataset.split == 'train'
        self.noise_percent = float(settings['noise_percent'])
        if not np.isfinite(self.noise_percent) or self.noise_percent < 0:
            raise ValueError('noise_percent must be finite and nonnegative')
        self.train_noise_levels = tuple(settings.get('train_noise_levels', ())) if self.training else ()
        self.noise_enabled = bool(self.noise_percent or any(self.train_noise_levels))
        clean_settings = dict(settings, noise_percent=0.0, train_noise_levels=())
        self.collate_fn = GridCollator(manifest, clean_settings, training=self.training)
        dtype = getattr(torch, settings['tensor_dtype'])
        self.groups = []
        try:
            for group_id, group in enumerate(dataset.groups):
                start = dataset.ends[group_id - 1] if group_id else 0
                clean = self.collate_fn([dataset[i] for i in range(start, start + group['count'])])
                parameters = clean['parameters']
                batch = batch_to_device(clean, device, dtype=dtype)
                batch['parameters'] = parameters
                if self.noise_enabled and not self.training:
                    batch = self._noise(batch)
                self.groups.append(batch)
        except torch.OutOfMemoryError as exc:
            raise RuntimeError(
                'Resident dataset does not fit the selected device; set NETWORK_DATA.loading_mode=stream') from exc
        dataset._arrays.clear()
        self.resident_bytes = self._storage_bytes()

    @staticmethod
    def _slice(batch, indices, cpu_indices=None):
        cpu_indices = indices.cpu() if cpu_indices is None else cpu_indices
        selected = {}
        for key, value in batch.items():
            if key == 'parameters':
                selected[key] = {k: v.index_select(0, cpu_indices) for k, v in value.items()}
            elif isinstance(value, torch.Tensor):
                selected[key] = value.index_select(0, indices)
            else:
                selected[key] = value
        return selected

    def _noise(self, batch):
        ny, nx = batch['shape']
        dof = batch['dof']
        displacement = dof.reshape(-1, ny, nx, 2).permute(0, 3, 1, 2)
        noisy = torch.empty_like(displacement)
        for i, parent in enumerate(batch['parameters']['parent_id'].flatten().tolist()):
            noisy[i] = _noisy_displacement(
                displacement[i], parent, self.seed,
                self.epoch, self.noise_percent, self.train_noise_levels)
        return dict(
            batch,
            dof=noisy.permute(0, 2, 3, 1).reshape(len(noisy), -1),
            input=noisy / batch['normalization']['displacement_mm'],
        )

    def _storage_bytes(self):
        storages = {}
        def visit(value):
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                storages[(str(value.device), storage.data_ptr())] = storage.nbytes()
            elif isinstance(value, dict):
                for child in value.values():
                    visit(child)
        for batch in self.groups:
            visit(batch)
        return sum(storages.values())

    def set_epoch(self, epoch):
        self.batch_sampler.set_epoch(epoch)
        self.epoch = epoch if self.training else 0

    def __len__(self):
        return len(self.batch_sampler)

    def __iter__(self):
        for indices in self.batch_sampler:
            group_id = bisect_right(self.dataset.ends, indices[0])
            start = self.dataset.ends[group_id - 1] if group_id else 0
            if any(i < start or i >= self.dataset.ends[group_id] for i in indices):
                raise ValueError('Shape sampler mixed incompatible groups')
            cpu_ids = torch.tensor(indices, dtype=torch.long) - start
            ids = cpu_ids.to(self.device)
            batch = self._slice(self.groups[group_id], ids, cpu_ids)
            if self.noise_enabled and self.training:
                batch = self._noise(batch)
            yield batch


def load_grid_data(cfg, *, splits=SPLITS) -> dict[str, GridDataLoader | ResidentGridLoader]:
    """Load train/val/test splits grouped by finite-element grid shape."""
    settings = dict(cfg.NETWORK_DATA) if hasattr(cfg, 'NETWORK_DATA') else vars(cfg).copy()
    levels = tuple(float(level) for level in settings.get('train_noise_levels', ()))
    if (len(set(levels)) != len(levels) or any(not np.isfinite(level) or level < 0 for level in levels)
            or (levels and settings['noise_percent'] != 0.0)):
        raise ValueError('Train noise levels must be unique, finite and nonnegative, with fixed noise_percent=0')
    settings['train_noise_levels'] = levels
    if not splits or len(set(splits)) != len(splits) or any(s not in SPLITS for s in splits):
        raise ValueError('splits must be a nonempty unique subset of train/val/test')
    root = Path(settings['dataset_root']).resolve()
    manifest = json.loads((root / 'dataset_manifest.json').read_text(encoding='utf-8'))
    from .utils_data import FORCE_SOURCE
    if (manifest.get('schema_version') != 3 or manifest.get('status') != 'completed'
            or manifest.get('force_source') != FORCE_SOURCE
            or manifest.get('loading_mode') != 'two_end_traction'
            or manifest.get('conditions_columns') != ['L_mm', 'H_mm', 'F_N']
            or any(manifest['units'].get(k) != v for k, v in dict(
                length='mm', displacement='mm', force='N', modulus='MPa', force_cache='N/mm').items())):
        raise ValueError('Expected completed schema-3 dataset; regenerate incompatible caches in a new directory')
    norm = manifest.get('normalization', {})
    names = ('length_mm', 'force_N', 'modulus_MPa', 'displacement_mm', 'force_per_thickness_N_per_mm')
    if any(k not in norm or not np.isfinite(norm[k]) or norm[k] <= 0 for k in names):
        raise ValueError('Missing/invalid dataset normalization scales')
    thickness = manifest['configuration']['thickness_mm']
    if (not np.isfinite(thickness) or thickness <= 0
            or not np.isclose(norm['displacement_mm'], norm['force_N'] / (thickness * norm['modulus_MPa']), rtol=1e-12)
            or not np.isclose(norm['force_per_thickness_N_per_mm'], norm['force_N'] / thickness, rtol=1e-12)):
        raise ValueError('Normalization scales disagree with thickness and physical units')
    for key in ('seed', 'num_workers'):
        if isinstance(settings[key], bool) or not isinstance(settings[key], int) or settings[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    datasets = {s: GridDataset(root, s, manifest, verify_hashes=settings['verify_hashes']) for s in SPLITS}
    all_ids, all_parents, families = set(), set(), Counter()
    for split, dataset in datasets.items():
        if len(dataset) != manifest['summary']['mixed_splits'][split]:
            raise ValueError(f'{split} sample count disagrees with manifest')
        if set(dataset.parent_ids) & all_parents or set(dataset.sample_ids) & all_ids:
            raise ValueError('Sample/parent identities cross dataset splits')
        all_ids.update(dataset.sample_ids)
        all_parents.update(dataset.parent_ids)
        for fi in dataset.family_ids:
            if fi not in (1, 2, 3):
                raise ValueError('Unknown material family identity')
            families[('exp', 'bil', 'grf')[fi - 1]] += 1
    if dict(families) != manifest['summary']['mixed_counts']:
        raise ValueError('Mixed family counts disagree with manifest')
    if len(set(datasets['train'].parent_ids)) != norm['training_parent_count']:
        raise ValueError('Normalization training-parent count disagrees with training split')
    parent_hash = hashlib.sha256(np.asarray(sorted(set(datasets['train'].parent_ids)), dtype='<i8').tobytes()).hexdigest()
    if parent_hash != norm['training_parent_ids_sha256']:
        raise ValueError('Normalization training-parent identity hash disagrees with training split')
    mode = settings.get('loading_mode', 'resident')
    if mode not in ('resident', 'stream'):
        raise ValueError('loading_mode must be resident or stream')
    requested = cfg.NETWORK_TRAIN['device'] if hasattr(cfg, 'NETWORK_TRAIN') else getattr(cfg, 'device', 'auto')
    device = resolve_device(requested)
    if mode == 'resident':
        return {split: ResidentGridLoader(datasets[split], manifest, settings, device) for split in splits}
    loaders = {}
    for split, dataset in datasets.items():
        if split not in splits:
            continue
        sampler = ShapeBatchSampler(dataset, settings['batch_size'], shuffle=split == 'train', seed=settings['seed'])
        collator = GridCollator(manifest, settings, training=split == 'train')
        generator = torch.Generator().manual_seed(settings['seed'])
        loaders[split] = GridDataLoader(
            dataset, batch_sampler=sampler, collate_fn=collator,
            num_workers=settings['num_workers'], pin_memory=settings['pin_memory'], generator=generator)
    return loaders


def batch_to_device(batch: dict, device, dtype=None) -> dict:
    """Transfer a prepared batch to the target device while keeping integer indices intact."""
    def transfer(value, cast_float=False):
        if isinstance(value, torch.Tensor):
            target_dtype = (dtype or value.dtype) if cast_float and value.is_floating_point() else value.dtype
            return value.to(device=device, dtype=target_dtype)
        if isinstance(value, dict):
            return {key: transfer(v, cast_float) for key, v in value.items()}
        return value
    cast_fields = {'input', 'output', 'conditions', 'dof'}
    return {key: transfer(value, key in cast_fields) for key, value in batch.items()}
