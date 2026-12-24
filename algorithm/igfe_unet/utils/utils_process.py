from bisect import bisect_right
from pathlib import Path
import re
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import Sampler
from .utils_data import ARRAY_NAMES, SAMPLE_FIELDS, SHARED_FIELDS, SPLITS
from lib.experiment_data import file_sha256


class GridDataset(Dataset):
    """One frozen mixed split; large arrays stay memory-mapped on the CPU."""

    def __init__(self, root: Path, split: str, manifest: dict, *, verify_hashes: bool = True):
        if split not in SPLITS:
            raise ValueError(f'Unknown frozen split: {split}')
        self.root, self.split = Path(root).resolve(), split
        self.groups, self.shape_indices, self.ends, self._arrays = [], {}, [], {}
        self.sample_ids, self.parent_ids, self.family_ids = [], [], []
        count = 0
        for relative, files in sorted(manifest['files'].items()):
            parts = Path(relative).parts
            if len(parts) != 3 or parts[1:] != ('data_mix', split):
                continue
            match = re.fullmatch(r'grid_([0-9]+)x([0-9]+)', parts[0])
            directory = (self.root / relative).resolve()
            if match is None or not directory.is_relative_to(self.root):
                raise ValueError(f'Invalid grid directory in manifest: {relative}')
            ny, nx = map(int, match.groups())
            if min(ny, nx) < 2 or (ny, nx) in self.shape_indices:
                raise ValueError(f'Invalid/duplicated grid shape: {relative}')
            expected = {f'{name}.npy' for name in ARRAY_NAMES} | {'parameters.npz'}
            if set(files) != expected or {p.name for p in directory.iterdir()} != expected:
                raise ValueError(f'Expected six paired NumPy files: {directory}')
            if verify_hashes:
                for name, entry in files.items():
                    if file_sha256(directory / name) != entry['sha256']:
                        raise ValueError(f'File hash mismatch: {directory / name}')
            with np.load(directory / 'parameters.npz', allow_pickle=False) as archive:
                params = {key:archive[key] for key in archive.files}
            if set(params) != set(SAMPLE_FIELDS + SHARED_FIELDS):
                raise ValueError(f'Unexpected parameter fields: {directory}')
            size = len(params['conditions'])
            if (size < 1 or params['conditions'].shape != (size, 3)
                    or not np.isfinite(params['conditions']).all() or np.any(params['conditions'] <= 0)
                    or any(params[k].shape != (size, 1) for k in SAMPLE_FIELDS if k != 'conditions')
                    or not np.all(params['split_id'] == SPLITS.index(split))):
                raise ValueError(f'Invalid sample axis or split identity: {directory}')
            nelem, ndof = (ny-1)*(nx-1), 2*ny*nx
            shapes = dict(input=(size,2,ny,nx), output=(size,1,ny,nx),
                          dof=(size,ndof), force=(size,ndof), force_ele=(size,nelem,8,1))
            for key in ARRAY_NAMES:
                array = np.load(directory / f'{key}.npy', mmap_mode='r', allow_pickle=False)
                if array.shape != shapes[key] or array.dtype != np.dtype(manifest['configuration']['storage_dtype']):
                    raise ValueError(f'Invalid shape/dtype: {directory / (key + ".npy")}')
            nodes, dofs = params['element_nodes'], params['element_dofs']
            fixed, free = params['fixed_dofs'], params['free_dofs']
            if (nodes.shape != (nelem,4) or dofs.shape != (nelem,8)
                    or any(not np.issubdtype(params[k].dtype, np.integer) for k in SHARED_FIELDS)
                    or np.any(nodes < 0) or np.any(nodes >= ny*nx)
                    or np.any(dofs < 0) or np.any(dofs >= ndof)
                    or fixed.ndim != 1 or free.ndim != 1 or len(fixed) != 3
                    or not np.array_equal(np.sort(np.r_[fixed,free]), np.arange(ndof))):
                raise ValueError(f'Invalid zero-based topology/boundary indices: {directory}')
            self.groups.append(dict(directory=directory, shape=(ny,nx), count=size, parameters=params))
            self.shape_indices[(ny,nx)] = np.arange(count,count+size)
            count += size
            self.ends.append(count)
            for key, values in (('sample_ids', params['sample_id']), ('parent_ids', params['parent_id']),
                                ('family_ids', params['family_id'])):
                getattr(self,key).extend(values.ravel().tolist())
        if len(self.sample_ids) != len(set(self.sample_ids)) or any(s < 1 for s in self.sample_ids):
            raise ValueError(f'Duplicate/invalid sample identity in {split}')

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_arrays'] = {}
        return state

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        group_id = bisect_right(self.ends,index)
        group = self.groups[group_id]
        offset = index - (self.ends[group_id-1] if group_id else 0)
        if group_id not in self._arrays:
            self._arrays[group_id] = {key:np.load(group['directory'] / f'{key}.npy',
                mmap_mode='r', allow_pickle=False) for key in ARRAY_NAMES}
        params = group['parameters']
        return {**{key:value[offset] for key,value in self._arrays[group_id].items()},
                'conditions_physical':params['conditions'][offset],
                'parameters':{key:params[key][offset] for key in SAMPLE_FIELDS if key != 'conditions'},
                'topology':{key:params[key] for key in SHARED_FIELDS}, 'shape':group['shape']}


class ShapeBatchSampler(Sampler):
    """Shuffle within each exact shape, then shuffle batches across shapes."""

    def __init__(self, dataset: GridDataset, batch_size: int, *, shuffle: bool, seed: int):
        if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        self.dataset, self.batch_size, self.shuffle, self.seed = dataset,batch_size,shuffle,seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        if isinstance(epoch,bool) or not isinstance(epoch,int) or epoch < 0:
            raise ValueError('epoch must be a nonnegative integer')
        self.epoch = epoch

    def __len__(self):
        return sum((len(ids)+self.batch_size-1)//self.batch_size for ids in self.dataset.shape_indices.values())

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch]))
        batches = []
        for indices in self.dataset.shape_indices.values():
            order = rng.permutation(indices) if self.shuffle else indices
            batches.extend(order[start:start+self.batch_size].tolist() for start in range(0,len(order),self.batch_size))
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches
