"""Paired validation/test evaluation, modulus-range extrapolation, and result plotting."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import platform
import sys
import time
import numpy as np
import pandas as pd
import torch
from config import (
    NETWORK_ECDF_TICKS_PERCENT,
    NETWORK_ERROR_FIELD_MAX_PERCENT,
    NETWORK_SCALING_NOISE_ECDF_TICKS_PERCENT,
    NETWORK_SCALING_NOISE_METHODS,
    NETWORK_SCALING_NOISE_PLOT_STYLES,
)
from lib.experiment_data import file_sha256
from lib.results_io import (
    _add_panel_labels,
    _apply_axis_style,
    field_colorbar,
    plot_modulus_range,
    publication_style,
    save_figure,
    style_axis,
)
from lib.run_layout import active_source_files, json_value
from ..architectures.losses import nodal_weights
from ..architectures.unet import UNet
from ..utils.utils_data import make_prediction_protocol
from ..utils.utils_test import (
    generate_noise_data,
    load_test_data,
    load_validation_data,
    relative_modulus_errors,
)
from ..utils.utils_training import apparent_modulus_MPa, resolve_device


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def load_prediction_model(path, *, device='auto', dtype='float32', training_manifest=None,
                          expected_name='MSE', require_protocol=False):
    """Load a trained U-Net checkpoint without loading training arrays or labels."""
    path = Path(path).resolve()
    saved = torch.load(path, map_location='cpu', weights_only=True)
    name = 'MSE' if saved['settings']['method'] == 'MSE' else saved['settings']['method']
    if name != 'MSE' or saved.get('model_name', name) != name or (expected_name is not None and expected_name != name):
        raise ValueError('Only MSE U-Net checkpoints are supported')
    protocol = saved.get('prediction_protocol')
    protocol_source = 'checkpoint' if protocol is not None else None
    if training_manifest is not None:
        manifest_path = Path(training_manifest).resolve()
        if file_sha256(manifest_path) != saved['dataset_manifest_sha256']:
            raise ValueError('Explicit training manifest does not match checkpoint dataset identity')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['normalization'] != saved['normalization']:
            raise ValueError('Training manifest normalization does not match checkpoint')
        recovered = make_prediction_protocol(manifest)
        if protocol is not None and protocol != recovered:
            raise ValueError('Checkpoint prediction definitions disagree with explicit training manifest')
        protocol = recovered
        protocol_source = 'explicit_hash_matched_manifest'
    if require_protocol and protocol is None:
        raise ValueError('Checkpoint lacks prediction definitions; supply --training-manifest explicitly')
    if dtype not in ('float32', 'float64'):
        raise ValueError('Prediction dtype must be float32 or float64')
    scale_mode = saved['settings'].get('modulus_scale', 'global')
    floor = saved['settings'].get('min_axial_strain', 0.0)
    if scale_mode not in ('global', 'apparent') or (scale_mode == 'apparent' and (not np.isfinite(floor) or floor <= 0.0)):
        raise ValueError('Checkpoint has invalid modulus scaling settings')
    if protocol is not None and protocol['mesh_settings']['pooling_stages'] != len(saved['model_spec']['nfilters']) - 2:
        raise ValueError('Checkpoint mesh alignment does not match network pooling stages')
    device = resolve_device(device)
    spec = {k: saved['model_spec'][k] for k in ('nfilters', 'kernel_size', 'use_batch_norm')}
    net = UNet(**spec).to(device=device, dtype=getattr(torch, dtype))
    net.load_state_dict(saved['model'])
    net.eval()
    return net, dict(saved, model_name=name, prediction_protocol=protocol, protocol_source=protocol_source)


def _predict_apparent_fields(net, saved, displacement, physical, thickness, device, dtype):
    """Predict dimensionless modulus fields and rescale to MPa via equivalent modulus."""
    physical = torch.tensor([physical] * len(displacement), dtype=torch.float64, device=device)
    strain_floor = saved['settings']['min_axial_strain']
    observed = torch.as_tensor(displacement, dtype=getattr(torch, dtype), device=device)
    observed = observed.contiguous(memory_format=torch.channels_last)
    normal = saved['normalization']
    scale = apparent_modulus_MPa(observed, physical, thickness, strain_floor)
    if not torch.isfinite(scale).all():
        raise ValueError('Cannot predict with a nonpositive or invalid axial extension')
    with torch.inference_mode():
        ratio, _, statuses = _network_predictions(net, observed / normal['displacement_mm'], warmup=0)
    if any(info['status'] != 'completed' for info in statuses):
        raise RuntimeError(f'Controlled prediction failed: {statuses}')
    prediction = (ratio.double() * scale).cpu().numpy()[:, 0]
    return prediction, scale.flatten().cpu().numpy()


def run_modulus_range(configuration, checkpoint, output, *, training_manifest=None, plots=True):
    """Generate independent finite-element observations across modulus and load ranges."""
    from fgm_asm.fem_forward import peak_principal_strain
    from fgm_asm.material import generate_fgm_modulus
    from fgm_asm.mesh import MeshInfo
    from fgm_asm.research import solve_equal_apparent_field

    output, checkpoint = (Path(path).resolve() for path in (output, checkpoint))
    if output.exists():
        raise FileExistsError(f'Modulus-range evaluation requires a new output directory: {output}')
    settings = configuration.NETWORK_MODULUS_RANGE
    generation = configuration.DATASET_GENERATION
    case_names = [name for name, _, _, _ in settings['cases']]
    if len(case_names) != len(set(case_names)) or not set(settings['figure_cases']) <= set(case_names):
        raise ValueError('Modulus-range case names must be unique and figure cases must be available')
    dtype = configuration.NETWORK_DATA['tensor_dtype']
    device = resolve_device(configuration.NETWORK_TRAIN['device'])
    net, saved = load_prediction_model(checkpoint, device=str(device), dtype=dtype, expected_name='MSE',
                                       training_manifest=training_manifest, require_protocol=True)
    if saved['settings'].get('modulus_scale') != 'apparent':
        raise ValueError('Modulus-range evaluation requires an equivalent-modulus checkpoint')
    protocol = saved['prediction_protocol']
    length, width = settings['length_mm'], settings['width_mm']
    thickness, nu = protocol['thickness_mm'], protocol['nu']
    mesh = MeshInfo.from_density(length, width, **protocol['mesh_settings'])
    shape = mesh.nods_y, mesh.nods_x
    weights = nodal_weights(shape, device='cpu', dtype=torch.float64).numpy()
    bounds = [bounds for group in generation['groups'] for bounds in group['materials'].values()]
    nominal_modulus = min(b['modulus_MPa'][0] for b in bounds), max(b['modulus_MPa'][1] for b in bounds)
    nominal_force = min(b['force_N'][0] for b in bounds), max(b['force_N'][1] for b in bounds)

    rows = []
    references, observations, uniforms, predictions = [], [], [], []
    for name, material, target, force in settings['cases']:
        family = material.split('_', 1)[0]
        prescribed, _ = generate_fgm_modulus(mesh, family, nu=nu, **settings['materials'][material])
        truth, displacement, forward = solve_equal_apparent_field(
            mesh, force, thickness, nu, prescribed, target, settings['equality_rtol'])
        strain = peak_principal_strain(mesh, displacement.transpose(1, 2, 0).reshape(-1))
        if not np.isfinite(strain) or strain > generation['max_principal_strain']:
            raise ValueError(f'{name}: maximum principal strain exceeds the configured limit')
        batch_prediction, scale = _predict_apparent_fields(
            net, saved, displacement[None], (length, width, force), thickness, device, dtype)
        prediction, = batch_prediction
        equivalent_modulus = float(scale[0])
        np.testing.assert_allclose(equivalent_modulus, target, rtol=1.e-6, atol=0., err_msg=name)
        uniform = np.full_like(truth, equivalent_modulus)
        truth_centered = truth - np.sum(weights * truth)
        prediction_centered = prediction - np.sum(weights * prediction)
        shape_error = 100 * np.sqrt(np.sum(weights * (prediction_centered - truth_centered)**2)
                                    / np.sum(weights * truth_centered**2))
        rows.append(dict(
            case=name, family=family.upper(), material=material, figure_candidate=name in settings['figure_cases'],
            force_N=force, E_eq_MPa=equivalent_modulus, E_min_MPa=float(truth.min()), E_max_MPa=float(truth.max()),
            peak_abs_principal_strain_percent=100*strain, axial_extension_mm=forward['axial_extension_mm'],
            uniform_relative_l1_percent=relative_modulus_errors(truth, uniform)['relative_l1_percent'],
            shape_centered_relative_l2_percent=float(shape_error),
            **relative_modulus_errors(truth, prediction)))
        references.append(truth)
        observations.append(displacement)
        uniforms.append(uniform)
        predictions.append(prediction)

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'fields.npz', case=np.array(case_names),
                        family=np.array([row['family'] for row in rows]), x_mm=mesh.plot_x[0], y_mm=mesh.plot_y[:, 0],
                        reference_MPa=references, displacement_mm=observations,
                        uniform_MPa=uniforms, prediction_MPa=predictions)
    pd.DataFrame(rows).to_csv(output/'case_metrics.csv', index=False)
    source_root = Path(__file__).resolve().parents[2]
    metadata = dict(status='completed', settings=settings, figure_cases=settings['figure_cases'], shape=shape,
                    conditions=dict(length_mm=length, width_mm=width, thickness_mm=thickness, nu=nu, noise_percent=0.),
                    nominal_modulus_range_MPa=nominal_modulus, nominal_force_range_N=nominal_force,
                    observations='New finite-element displacement solutions for each prescribed modulus field and tensile force.',
                    checkpoint=checkpoint, checkpoint_sha256=file_sha256(checkpoint),
                    dataset_manifest_sha256=saved['dataset_manifest_sha256'], protocol_source=saved['protocol_source'],
                    normalization=saved['normalization'], device=str(device), dtype=dtype, torch_version=str(torch.__version__),
                    python_version=sys.version, platform=platform.platform(), command=sys.argv,
                    source_sha256={p.relative_to(source_root).as_posix():file_sha256(p)
                                   for p in active_source_files(source_root)},
                    files={name:file_sha256(output/name) for name in ('fields.npz','case_metrics.csv')})
    (output/'evaluation.json').write_text(json.dumps(json_value(metadata),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if plots:
        plot_modulus_range(output, configuration)
    return metadata


def _forward_check(modulus, conditions, displacement, thickness, nu):
    from fgm_asm.mesh import MeshInfo
    from fgm_asm.research import solve_forward
    ny,nx = modulus.shape
    length,height,force = conditions
    start = time.perf_counter()
    mesh = MeshInfo(length,height,nx-1,ny-1)
    u,_ = solve_forward(mesh,force,thickness,nu,modulus.ravel())
    w = nodal_weights((ny,nx),device='cpu',dtype=torch.float64).numpy().ravel()[:,None]
    measured = displacement.transpose(1,2,0).reshape(-1,2)
    difference = u.reshape(-1,2)-measured
    error = 100*np.sqrt(np.sum(w*difference**2)/np.sum(w*measured**2))
    return float(error),1000*(time.perf_counter()-start)


def _adjoint(displacement,conditions,thickness,nu,initial,settings,*,
             name='synthetic_test',remove_rigid_body=False):
    """Use the H1 inverse solver with the assembled FE mass on the common grid."""
    from fgm_asm.mesh import MeshInfo
    from fgm_asm.research import make_observation_case
    from fgm_asm.inverse_solver import lbfgs_inverse_solver_scipy
    ny,nx = displacement.shape[1:]
    length,height,force = conditions
    start = time.perf_counter()
    mesh = MeshInfo(length,height,nx-1,ny-1)
    case = make_observation_case(mesh,name,force,thickness,mesh.coord,
        displacement.transpose(1,2,0).reshape(-1,2),remove_rigid_body=remove_rigid_body,
        use_consistent_mass=True)
    result = lbfgs_inverse_solver_scipy(mesh,E_init=np.full(mesh.n_nod,initial),
        gamma=settings['adjoint_gamma'],observation_cases=[case],nu=nu,
        max_iter=settings['adjoint_max_iter'],max_fun=settings['adjoint_max_fun'],
        ftol=settings['adjoint_ftol'],gtol=settings['adjoint_gtol'])
    info = dict(status='completed' if result['converged'] else 'optimizer_not_converged',
        optimizer_message=result['message'],iterations=result['n_iterations'],
        gradient_inf=float(np.max(np.abs(result['final_gradient']))),
        observation_weight='consistent_q4_mass')
    return result['E_final'].reshape(ny,nx),1000*(time.perf_counter()-start),info


def _network_predictions(net, inputs, warmup):
    n, _, ny, nx = inputs.shape
    device = inputs.device
    info = [dict(status='completed', optimizer_message='', iterations=0, gradient_inf=None) for _ in range(n)]
    try:
        for _ in range(warmup):
            net(inputs)
        _sync(device)
        start = time.perf_counter()
        prediction = net(inputs)
        _sync(device)
        return prediction, [(time.perf_counter() - start) * 1000 / n] * n, info
    except FloatingPointError:
        values = inputs.new_full((n, 1, ny, nx), float('nan'))
        times = []
        for i in range(n):
            _sync(device)
            start = time.perf_counter()
            try:
                values[i] = net(inputs[i:i + 1])[0]
            except FloatingPointError as exc:
                info[i].update(status='prediction_failed', optimizer_message=str(exc))
            _sync(device)
            times.append(1000 * (time.perf_counter() - start))
        return values, times, info


class Testing:
    def __init__(self, cfg, checkpoints=None, *, loader=None):
        setup_start = time.perf_counter()
        self.cfg = cfg
        self.settings = dict(cfg.NETWORK_EVALUATION)
        if self.settings.get('split', 'test') not in ('val', 'test'):
            raise ValueError('Evaluation split must be val or test')
        self.root = Path(cfg.NETWORK_DATA['dataset_root']).resolve()
        self.manifest = json.loads((self.root / 'dataset_manifest.json').read_text(encoding='utf-8'))
        self.dataset_hash = file_sha256(self.root / 'dataset_manifest.json')
        self.normalization = self.manifest['normalization']
        self.device = resolve_device(cfg.NETWORK_TRAIN['device'])
        self.dtype = getattr(torch, cfg.NETWORK_DATA['tensor_dtype'])
        self.levels = tuple(float(x) for x in self.settings['noise_levels'])
        if not self.levels or len(set(self.levels)) != len(self.levels) or any(not np.isfinite(x) or x < 0 for x in self.levels):
            raise ValueError('noise_levels must be explicit, finite, nonnegative and unique')
        if self.settings['warmup'] < 0 or not isinstance(self.settings['warmup'], int):
            raise ValueError('warmup must be a nonnegative integer')
        if not isinstance(self.settings['seed'], int) or self.settings['seed'] < 0:
            raise ValueError('Evaluation seed must be a nonnegative integer')
        self.models = {}
        include_reference = self.settings.get('include_apparent_reference', False)
        compare_variants = self.settings.get('compare_mse_variants', False)
        if compare_variants and self.settings['include_adjoint']:
            raise ValueError('Run adjoint evaluation separately from the MSE variant comparison')
        comparison_specs = []
        comparison_protocols = []
        variants = set()
        checkpoints = self.settings['checkpoints'] if checkpoints is None else checkpoints
        for name, path in checkpoints.items():
            if not name or not name.isascii() or name in ('A', 'apparent_reference'):
                raise ValueError('Use a unique ASCII run ID outside the reserved reference names')
            path = Path(path).resolve()
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if saved['dataset_manifest_sha256'] != self.dataset_hash or saved['normalization'] != self.normalization:
                raise ValueError('Checkpoint dataset identity or normalization mismatch')
            if saved['settings']['method'] != 'MSE':
                raise ValueError('Only MSE checkpoints are supported')
            protocol = saved.get('reader_settings')
            run_record = path.parent / 'training.json'
            epochs_requested = None
            if run_record.is_file():
                run = json.loads(run_record.read_text(encoding='utf-8'))
                if (run['dataset_manifest_sha256'] != self.dataset_hash or run['selected_epoch'] != saved['epoch']
                        or run['normalization'] != self.normalization):
                    raise ValueError('Training record does not match the evaluated checkpoint')
                protocol = run['reader_settings']
                epochs_requested = run['epochs_requested']
            spec = {k: saved['model_spec'][k] for k in ('nfilters', 'kernel_size', 'use_batch_norm')}
            modulus_scale = saved['settings'].get('modulus_scale', 'global')
            min_axial_strain = saved['settings'].get('min_axial_strain') if modulus_scale == 'apparent' else None
            train_noise_levels = tuple((protocol or {}).get('train_noise_levels', ()))
            variants.add((modulus_scale, train_noise_levels))
            if not compare_variants:
                spec.update(modulus_scale=modulus_scale, min_axial_strain=min_axial_strain)
            comparison_specs.append(spec)
            if protocol is not None:
                comparison_protocols.append(
                    tuple(protocol[k] for k in ('seed', 'noise_percent', 'batch_size', 'tensor_dtype'))
                    + (epochs_requested, saved['settings']['learning_rate'],
                       saved['settings']['lr_patience'], saved['settings']['stop_patience'],
                       protocol.get('loading_mode', 'resident'),
                       () if compare_variants else train_noise_levels))
            net, _ = load_prediction_model(path, device=str(self.device), dtype=cfg.NETWORK_DATA['tensor_dtype'])
            self.models[name] = dict(
                net=net, path=str(path), sha256=file_sha256(path),
                training_manifest=str(self.root / 'dataset_manifest.json'),
                training_manifest_sha256=self.dataset_hash,
                normalization=self.normalization,
                epoch=saved['epoch'], method='MSE', model_name='MSE',
                modulus_scale=modulus_scale, min_axial_strain=min_axial_strain,
                train_noise_levels=train_noise_levels,
                training_reader_settings=protocol,
                epochs_requested=epochs_requested,
            )
        if len(comparison_specs)>1 and any(s!=comparison_specs[0] for s in comparison_specs[1:]):
            raise ValueError('Compared runs require the same backbone. Use --compare-mse-variants for MSE ablations.')
        if len(comparison_protocols)>1 and any(s!=comparison_protocols[0] for s in comparison_protocols[1:]):
            raise ValueError('Compared runs require matched seeds, fixed noise, loader, batches, dtype, learning rates and epoch budgets')
        apparent_thresholds = {m['min_axial_strain'] for m in self.models.values() if m['modulus_scale']=='apparent'}
        if compare_variants and (len(variants) + int(include_reference) < 2 or len(variants) != len(self.models)
                or len(comparison_protocols) != len(self.models)
                or len(apparent_thresholds) > 1):
            raise ValueError('Require distinct MSE variants with matching training records and apparent-strain thresholds')
        self.reference_min_strain = None
        if include_reference:
            if len(apparent_thresholds) > 1:
                raise ValueError('The apparent-modulus reference requires a common apparent-strain threshold')
            self.reference_min_strain = next(iter(apparent_thresholds), cfg.NETWORK_TRAIN.get('min_axial_strain', 1e-6))
            if not np.isfinite(self.reference_min_strain) or self.reference_min_strain <= 0:
                raise ValueError('min_axial_strain must be positive and finite')
        self.training_conditions_verified=len(comparison_protocols)==len(comparison_specs)
        if self.settings['include_adjoint']:
            gamma = self.settings['adjoint_gamma']
            if gamma is None or not np.isfinite(gamma) or gamma<0 or not self.settings['adjoint_gamma_source'].strip():
                raise ValueError('Adjoint comparison requires explicit gamma and its validation/source note')
        if not self.models and not self.settings['include_adjoint'] and not include_reference:
            raise ValueError('Supply checkpoint paths or enable a reference prediction')
        split=self.settings.get('split','test')
        self.loader = (load_validation_data(cfg) if split=='val' else load_test_data(cfg)) if loader is None else loader
        if self.loader.dataset.split != split:
            raise ValueError('Supplied evaluation loader does not match the declared split')
        available = set(self.loader.dataset.sample_ids)
        requested = tuple(self.settings['sample_ids'])
        fields = tuple(self.settings['field_sample_ids'])
        if len(requested)!=len(set(requested)) or set(requested)-available:
            raise ValueError('Evaluation sample IDs must be unique identities in the declared frozen split')
        self.sample_ids = set(requested) if requested else available
        if set(fields)-self.sample_ids:
            raise ValueError('Field sample IDs must belong to the declared evaluation samples')
        self.setup_seconds=time.perf_counter()-setup_start

    def run(self,output,*,plots=True):
        output = Path(output).resolve()
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f'Refusing to overwrite evaluation: {output}')
        output.mkdir(parents=True,exist_ok=True)
        settings=self.settings
        model_records={k:{a:b for a,b in v.items() if a!='net'} for k,v in self.models.items()}
        if self.reference_min_strain is not None:
            model_records['apparent_reference'] = dict(model_name='Apparent Modulus', physics_weight=0.,
                min_axial_strain=self.reference_min_strain, definition='E(x,y) = E_app from the observed axial extension')
        methods=list(model_records)
        if settings['include_adjoint']: methods.append('A')
        code_root = Path(__file__).resolve().parents[2]
        metadata = dict(status='running',training_conditions_verified=self.training_conditions_verified,
            setup_seconds=self.setup_seconds,dataset_root=str(self.root),dataset_manifest_sha256=self.dataset_hash,
            normalization=self.normalization,device=str(self.device),torch_version=str(torch.__version__),
            command=sys.argv,python_version=platform.python_version(),platform=platform.platform(),
            metric='Whole-field relative L1 uses equal nodal weights. Width-centered relative L2 uses nodal area weights.',
            settings=settings,sample_ids=sorted(self.sample_ids),methods=methods,
            models=model_records,
            source_sha256={str(p.relative_to(code_root)):file_sha256(p) for p in active_source_files(code_root)},
            timing='Prediction is synchronized batch-forward time divided by batch size. Synthetic online_ms sums noise/normalization, prediction, result transfer/metrics and optional FE return solve; initial loading, disk saving, DIC processing and gamma selection are excluded and must be accounted separately for end-to-end cost. Adjoint prediction includes mesh/observation setup and iterations.',
            interpretation='Synthetic truth comparison; finite nonconverged adjoint outputs remain in statistics and retain their status.',
            files={})
        record_path=output/'evaluation.json'
        def save_record():
            record_path.write_text(json.dumps(json_value(metadata),indent=2,allow_nan=False)+'\n',encoding='utf-8')
        save_record();rows=[];groups=defaultdict(list);warmed=set();started=time.perf_counter()
        try:
            with torch.inference_mode():
                for batch in self.loader:
                    ids=batch['parameters']['sample_id'].flatten().tolist()
                    selected=[i for i,sid in enumerate(ids) if sid in self.sample_ids]
                    if not selected: continue
                    ny,nx=batch['shape'];n=len(selected)
                    index=torch.tensor(selected,device=batch['input'].device)
                    physical_conditions = batch['conditions_physical'].index_select(0,index)
                    physical = physical_conditions.cpu().numpy()
                    clean=batch['dof'].index_select(0,index).reshape(n,ny,nx,2).permute(0,3,1,2)
                    reference=(batch['output'].index_select(0,index).double()*self.normalization['modulus_MPa']).cpu().numpy()
                    parents=[int(batch['parameters']['parent_id'][i,0]) for i in selected]
                    families=[('exp','bil','grf')[int(batch['parameters']['family_id'][i,0])-1] for i in selected]
                    for noise in self.levels:
                        _sync(self.device);prep_start=time.perf_counter();observed=clean.clone()
                        seeds=[]
                        for i,parent in enumerate(parents):
                            seed=int(np.random.SeedSequence([settings['seed'],parent]).generate_state(1)[0]);seeds.append(seed)
                            if noise:
                                observed[i]=generate_noise_data(clean[i].double(),noise_level=noise,seed=seed)
                        _sync(self.device);preparation_ms=1000*(time.perf_counter()-prep_start)/n
                        observations=observed.cpu().numpy()
                        results={};times={};status={};postprocessing={};sample_scales={}
                        for name,model in self.models.items():
                            warmkey=(name,ny,nx,n)
                            warmup=settings['warmup'] if warmkey not in warmed else 0
                            normal = model['normalization']
                            prediction, times[name], status[name] = _network_predictions(
                                model['net'], observed / normal['displacement_mm'], warmup)
                            warmed.add(warmkey)
                            post_start=time.perf_counter()
                            scale = normal['modulus_MPa']
                            if model['modulus_scale'] == 'apparent':
                                scale = apparent_modulus_MPa(observed, physical_conditions, batch['thickness_mm'],
                                                             model['min_axial_strain'])
                                scales = scale.flatten().cpu().numpy()
                                for i in np.flatnonzero(~np.isfinite(scales)):
                                    status[name][i].update(status='prediction_failed',
                                        optimizer_message='Observed axial strain is invalid or below min_axial_strain')
                            else:
                                scales = np.full(n, scale)
                            sample_scales[name] = scales
                            results[name]=(prediction.double()*scale).cpu().numpy()
                            postprocessing[name]=1000*(time.perf_counter()-post_start)/n
                        if self.reference_min_strain is not None:
                            name='apparent_reference'
                            start=time.perf_counter()
                            scale=apparent_modulus_MPa(observed,physical_conditions,batch['thickness_mm'],
                                                       self.reference_min_strain)
                            sample_scales[name]=scale.flatten().cpu().numpy()
                            results[name]=np.broadcast_to(sample_scales[name][:,None,None,None],(n,1,ny,nx))
                            times[name]=[1000*(time.perf_counter()-start)/n]*n
                            postprocessing[name]=0.
                            status[name]=[dict(status='completed' if valid else 'prediction_failed',
                                optimizer_message='' if valid else 'Observed axial strain is invalid or below min_axial_strain',
                                iterations=0,gradient_inf=None) for valid in np.isfinite(sample_scales[name])]
                        if settings['include_adjoint']:
                            values=[];times['A']=[];status['A']=[]
                            for i in range(n):
                                value,ms,info=_adjoint(observations[i],physical[i],batch['thickness_mm'],batch['nu'],
                                                     self.normalization['modulus_MPa'],settings)
                                values.append(value[None]);times['A'].append(ms);status['A'].append(info)
                            results['A']=np.stack(values)
                            postprocessing['A']=0.
                        for i,j in enumerate(selected):
                            sample=int(ids[j]);observation_hash=hashlib.sha256(observations[i].tobytes()).hexdigest()
                            predictions=np.stack([results[name][i] for name in methods])
                            groups[(ny,nx)].append(dict(sample_id=sample,parent_id=parents[i],family=families[i],
                                noise_percent=noise,noise_seed=seeds[i],conditions=physical[i],
                                displacement=observations[i],reference=reference[i],predictions=predictions))
                            for name in methods:
                                prediction=results[name][i,0]
                                info=status[name][i]
                                metric_start=time.perf_counter()
                                errors = (relative_modulus_errors(reference[i,0],prediction)
                                          if np.isfinite(prediction).all()
                                          else dict(relative_l1_percent=np.nan, transverse_relative_l2_percent=np.nan))
                                metric_ms=1000*(time.perf_counter()-metric_start)
                                model=model_records.get(name,{})
                                row=dict(method=name,model_name=model.get('model_name','A'),physics_weight=model.get('physics_weight'),
                                    split=settings.get('split','test'),sample_id=sample,parent_id=parents[i],family=families[i],Ny=ny,Nx=nx,
                                    noise_percent=noise,noise_seed=seeds[i],observation_sha256=observation_hash,
                                    L_mm=float(physical[i,0]),H_mm=float(physical[i,1]),F_N=float(physical[i,2]),
                                    modulus_scale_MPa=sample_scales[name][i] if name in sample_scales else None,
                                    **errors,**info,
                                    preparation_ms=preparation_ms,prediction_ms=times[name][i],
                                    prediction_batch_size=1 if name=='A' else n,
                                    postprocessing_ms=postprocessing[name]+metric_ms,
                                    forward_ms=0.,relative_displacement_l2_percent=None)
                                if settings['forward_check'] and np.isfinite(prediction).all():
                                    error,ms=_forward_check(prediction,physical[i],observations[i],batch['thickness_mm'],batch['nu'])
                                    row.update(forward_ms=ms,relative_displacement_l2_percent=error)
                                row['online_ms']=sum(row[k] for k in ('preparation_ms','prediction_ms','postprocessing_ms','forward_ms'))
                                rows.append(row)
            frame=pd.DataFrame(rows)
            keys=['sample_id','noise_percent','noise_seed']
            reference_keys=None
            for method in methods:
                paired=frame.loc[frame.method==method,keys+['observation_sha256']].sort_values(keys).reset_index(drop=True)
                if paired.duplicated(keys).any() or (reference_keys is not None and not paired.equals(reference_keys)):
                    raise ValueError('Compared methods do not share identical sample/noise/observation pairs')
                reference_keys=paired
            frame.to_csv(output/'per_sample.csv',index=False)
            statistics=[]
            for (method,noise),values in frame.groupby(['method','noise_percent']):
                for family,subset in [('all',values),*values.groupby('family')]:
                    errors=subset.relative_l1_percent
                    model=model_records.get(method,{})
                    statistics.append(dict(method=method,model_name=model.get('model_name','A'),physics_weight=model.get('physics_weight'),
                        split=settings.get('split','test'),noise_percent=noise,family=family,count=len(subset),
                        mean_l1_percent=errors.mean(),median_l1_percent=errors.median(),p90_l1_percent=errors.quantile(.9),
                        median_transverse_l2_percent=subset.transverse_relative_l2_percent.median(),
                        std_l1_percent=errors.std(ddof=1) if len(errors)>1 else 0.,
                        finite_count=int(errors.notna().sum()),prediction_failed_count=int((subset.status=='prediction_failed').sum()),
                        nonconverged_count=int((subset.status=='optimizer_not_converged').sum()),
                        mean_prediction_ms=subset.prediction_ms.mean(),mean_preparation_ms=subset.preparation_ms.mean(),
                        mean_forward_ms=subset.forward_ms.mean(),mean_online_ms=subset.online_ms.mean()))
            pd.DataFrame(statistics).to_csv(output/'noise_statistics.csv',index=False)
            for (ny,nx),records in groups.items():
                folder=output/f'grid_{ny}x{nx}';folder.mkdir()
                np.savez_compressed(folder/'predictions.npz',methods=np.asarray(methods),
                    **{key:np.asarray([r[key] for r in records]) for key in records[0]})
            for p in sorted(output.rglob('*')):
                if p.is_file() and p!=record_path:
                    metadata['files'][str(p.relative_to(output))]=file_sha256(p)
            metadata.update(status='evaluated',elapsed_seconds=time.perf_counter()-started,rows=len(rows))
            save_record()
            if plots:
                try: plot_evaluation(output,configuration=self.cfg)
                except Exception as exc:
                    metadata.update(status='plot_failed',error=f'{type(exc).__name__}: {exc}')
                    save_record();raise
            metadata['plots_completed']=bool(plots)
            metadata['status']='completed';save_record()
        except Exception as exc:
            if metadata['status']!='plot_failed':
                metadata.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            save_record();raise
        return metadata


_FAMILIES = ('bil', 'exp', 'grf', 'all')


def _dataset_title(family):
    return 'MIX' if family=='all' else family.upper()


def _method_grid(levels, figsize, *, ylabel=''):
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(len(levels),len(_FAMILIES),figsize=figsize,
                          squeeze=False,sharex=True,sharey=True)
    for row,noise in enumerate(levels):
        for col,family in enumerate(_FAMILIES):
            ax=axes[row,col]
            if row==0:
                ax.set_title(_dataset_title(family),fontsize=14,fontweight='normal',pad=6)
            if col==0:
                noise_label=rf'$\delta = {noise:g}\%$'
                ax.set_ylabel(f'{noise_label}\n{ylabel}' if ylabel else noise_label,
                              fontsize=13,labelpad=6)
            _apply_axis_style(ax)
            ax.tick_params(labelsize=11.5,length=3.5,width=.8)
            if row<len(levels)-1:
                ax.tick_params(labelbottom=False)
            if col>0:
                ax.tick_params(labelleft=False)
    _add_panel_labels(list(axes[:,0]),x=-.29,y=1.02,fontsize=14)
    return fig,axes


def _plot_noise_ecdf(output, errors, levels, methods, styles, configuration, *, ticks, legend_options=None):
    import matplotlib.pyplot as plt

    fig,axes=_method_grid(levels,(10.4,10.8),ylabel='')
    left_pad=max(.8,.024*(ticks[-1]-ticks[0]))
    for row,noise in enumerate(levels):
        for col,family in enumerate(_FAMILIES):
            ax=axes[row,col]
            for method in methods:
                values=errors.get((method,noise,family),())
                if not len(values):
                    continue
                probabilities=np.arange(1,len(values)+1)/len(values)
                style=styles[method]
                plot_kw=dict(color=style['color'],linestyle=style['linestyle'],
                             linewidth=style.get('linewidth',1.8),label=style['label'],
                             zorder=style.get('zorder',3))
                if style.get('marker'):
                    marker_positions=style.get('markevery',0.18)
                    if 'marker_probabilities' in style:
                        marker_positions=np.searchsorted(probabilities,style['marker_probabilities']).tolist()
                    plot_kw.update(
                        marker=style['marker'],
                        markersize=style.get('markersize', 4.4),
                        markerfacecolor=style.get('markerfacecolor', 'white'),
                        markeredgecolor=style.get('markeredgecolor', style['color']),
                        markeredgewidth=style.get('markeredgewidth', 1.1),
                        markevery=marker_positions,
                    )
                ax.plot(values,probabilities,**plot_kw)
            ax.set(xlim=(ticks[0]-left_pad,ticks[-1]),ylim=(-.02,1.03),
                   xticks=ticks,yticks=(0.,.5,1.))
            if row==len(levels)-1:
                ax.set_xlabel(r'Relative $L_1$ error (%)',fontsize=13,labelpad=5)
    fig.subplots_adjust(left=.10,right=.985,bottom=.058,top=.92,wspace=.09,hspace=.16)
    if legend_options is not None:
        handles,labels=axes[0,-1].get_legend_handles_labels()
        legend_kw=dict(loc='upper center',bbox_to_anchor=(.54,.99),
                       ncol=min(4,max(1,len(handles))),frameon=False,
                       handlelength=3.4,columnspacing=2.2,fontsize=12.5)
        legend_kw.update(legend_options)
        fig.legend(handles,labels,**legend_kw)
    save_figure(fig,output/'noise_ecdf',configuration)
    plt.close(fig)


def _plot_sample_fields(directory, frame, metadata, methods, styles, options, configuration,
                        *, sample_ids, filename_suffix=''):
    """Plot separate prediction and relative-error grids with shared colorbars."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator, StrMethodFormatter

    if not sample_ids:
        return
    stored_methods=metadata['methods']
    columns=[stored_methods.index(method) for method in methods]
    levels=sorted(metadata['settings']['noise_levels'])
    indexed=frame.set_index(['sample_id','noise_percent','method']).relative_l1_percent
    error_cap=float(getattr(configuration,'NETWORK_ERROR_FIELD_MAX_PERCENT',
                            NETWORK_ERROR_FIELD_MAX_PERCENT))
    plotted_samples=set()
    truth_cases={}
    for path in sorted(directory.glob('grid_*/predictions.npz')):
        with np.load(path,allow_pickle=False) as archive:
            ids=archive['sample_id']
            samples=sample_ids.intersection(ids)
            if not samples:
                continue
            noise_values=archive['noise_percent']
            conditions=archive['conditions']
            references=archive['reference']
            predictions=archive['predictions']
            families=archive['family']
            for sid in sorted(samples):
                plotted_samples.add(sid)
                rows={noise_values[i]:i for i in np.flatnonzero(ids==sid)}
                indices=[rows[noise] for noise in levels]
                truth=references[indices,0]
                predicted=predictions[indices][:,columns,0]
                relative=100*np.abs(predicted-truth[:,None])/truth[:,None]
                length,height,_=conditions[indices[0]]
                family=str(families[indices[0]]).upper()
                extent=(0,length,0,height)
                if metadata['settings']['split']=='test' and metadata['settings'].get('sample_ids'):
                    truth_cases[family]=(sid,truth[0],extent)
                for kind,values,label,colormap in (
                    ('prediction',predicted,'Modulus (MPa)','value'),
                    ('relative_error',relative,'Relative error (%)','absolute_error')
                ):
                    finite=values[np.isfinite(values)]
                    if kind=='prediction':
                        low,high=float(truth.min()),float(truth.max())
                        below=bool(finite.size and np.any(finite<low))
                        above=bool(finite.size and np.any(finite>high))
                        extend='both' if (below and above) else ('min' if below else ('max' if above else 'neither'))
                    else:
                        low=0.
                        raw_max=float(finite.max()) if finite.size else 1.
                        if error_cap>0 and raw_max>error_cap:
                            high,extend=error_cap,'max'
                        else:
                            high,extend=max(raw_max,1e-12),'neither'
                    if high<=low:
                        high=low+max(1e-12,abs(low)*1e-12)
                    if kind=='prediction' and metadata['settings']['split']=='test' and not filename_suffix:
                        fig,ax=plt.subplots(figsize=(4.2,1.9),layout='constrained')
                        image=ax.imshow(truth[0],origin='lower',extent=extent,aspect='equal',
                                        interpolation='nearest',cmap=options['colormaps'][colormap],
                                        vmin=low,vmax=high)
                        ax.set(title=f'{family} Prescribed Modulus',xlabel=r'$x$ (mm)',ylabel=r'$y$ (mm)')
                        _apply_axis_style(ax)
                        field_colorbar(fig,image,axis=ax,label=label,configuration=configuration,round_ticks=True)
                        save_figure(fig,directory/'figures'/f'sample_{sid}_truth',configuration)
                        plt.close(fig)
                    n_rows,n_cols=len(levels),len(methods)
                    fig_w=10.6
                    left,right,wspace=.112,.892,.042
                    panel_w=fig_w*(right-left)/(n_cols+(n_cols-1)*wspace)
                    panel_h=panel_w*(height/length)
                    row_gap=max(.19,.24*panel_h)
                    top_margin,bot_margin=.38,.10
                    fig_h=n_rows*panel_h+(n_rows-1)*row_gap+top_margin+bot_margin
                    fig,axes=plt.subplots(n_rows,n_cols,squeeze=False,figsize=(fig_w,fig_h))
                    fig.subplots_adjust(left=left,right=right,
                                        bottom=bot_margin/fig_h,top=1.-top_margin/fig_h,
                                        wspace=wspace,hspace=row_gap/panel_h)
                    badge_size=7.4 if (height/length)<.15 else 8.0
                    for row,noise in enumerate(levels):
                        for col,method in enumerate(methods):
                            ax=axes[row,col]
                            im=ax.imshow(values[row,col],origin='lower',extent=extent,
                                         aspect='equal',interpolation='nearest',
                                         cmap=options['colormaps'][colormap],vmin=low,vmax=high)
                            ax.set_xticks([])
                            ax.set_yticks([])
                            for spine in ax.spines.values():
                                spine.set_visible(True)
                                spine.set_linewidth(.65)
                                spine.set_edgecolor('black')
                            if row==0:
                                label_text=styles[method]['label']
                                if metadata['settings']['split']=='test' and len(methods)==1:
                                    label_text=f'{family}: {label_text}'
                                ax.set_title(label_text,fontsize=11.5,fontweight='normal',pad=6)
                            if not np.isfinite(values[row,col]).any():
                                ax.text(.5,.5,'Prediction failed',ha='center',va='center',
                                        transform=ax.transAxes,fontsize=9)
                            elif kind=='relative_error':
                                error=indexed.loc[(sid,noise,method)]
                                ax.annotate(rf'$L_1={error:.2f}\%$',xy=(0.,1.),xycoords='axes fraction',
                                            xytext=(1.6,-1.6),textcoords='offset points',
                                            ha='left',va='top',fontsize=badge_size,color='white',
                                            bbox=dict(facecolor='black',alpha=.45,edgecolor='none',
                                                      boxstyle='square,pad=0.22'),
                                            clip_on=True)
                        axes[row,0].text(-.05,.50,rf'$\delta={noise:g}\%$',transform=axes[row,0].transAxes,
                                         ha='right',va='center',fontsize=10.8)
                        axes[row,0].annotate(f'({chr(97+row)})',xy=(0.,1.),xycoords='axes fraction',
                                             xytext=(-62.,2.),textcoords='offset points',
                                             ha='left',va='bottom',fontsize=11.5)
                    fig.canvas.draw()
                    top_pos=axes[0,-1].get_position()
                    bot_pos=axes[-1,-1].get_position()
                    cax=fig.add_axes([right+.016,bot_pos.y0,.016,top_pos.y1-bot_pos.y0])
                    bar=field_colorbar(fig,im,color_axis=cax,label=label,configuration=configuration,
                                       round_ticks=True,extend=extend)
                    if kind=='relative_error' and error_cap>0 and high==error_cap:
                        bar.set_ticks(np.linspace(0.,error_cap,5))
                        bar.formatter=FormatStrFormatter('%g')
                        bar.update_ticks()
                    else:
                        bar.locator=MaxNLocator(nbins=6,min_n_ticks=4,integer=True,steps=[1,2,2.5,4,5,10])
                        bar.formatter=(StrMethodFormatter('{x:,g}') if kind=='prediction'
                                       else FormatStrFormatter('%g'))
                        bar.update_ticks()
                    bar.set_label(label,fontsize=11.5,labelpad=5)
                    bar.ax.tick_params(labelsize=10.5,length=3.5,width=.75,pad=3)
                    bar.outline.set_linewidth(.75)
                    save_figure(fig,directory/'figures'/f'sample_{sid}_{kind}{filename_suffix}',configuration)
                    plt.close(fig)

    if missing := sample_ids - plotted_samples:
        raise ValueError(f'No archived fields for samples: {sorted(missing)}')
    if not filename_suffix and len(sample_ids)==3 and truth_cases.keys()=={'BIL','EXP','GRF'}:
        _plot_test_truth_fields(directory/'figures',truth_cases,configuration)


def _plot_test_truth_fields(output, cases, configuration):
    """Display the three prescribed test modulus fields with per-specimen colorbars."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    with publication_style(configuration) as options:
        families=('BIL','EXP','GRF')
        ratios=[cases[family][2][1]/cases[family][2][3] for family in families]
        fig,axes=plt.subplots(1,3,figsize=(9.4,2.15),gridspec_kw={'width_ratios':ratios})
        fig.subplots_adjust(left=.068,right=.985,bottom=.44,top=.84,wspace=.28)
        images=[]
        for idx,(ax,family) in enumerate(zip(axes,families)):
            _,field,extent=cases[family]
            low,high=float(field.min()),float(field.max())
            image=ax.imshow(field,origin='lower',extent=extent,aspect='equal',interpolation='nearest',
                            cmap=options['colormaps']['value'],vmin=low,vmax=high)
            ax.set(xlabel=r'$x$ (mm)',ylabel=r'$y$ (mm)')
            ax.set_title(family,fontsize=11,pad=5)
            style_axis(ax,x_ticks=4,y_ticks=3)
            ax.annotate(f'({chr(97+idx)})',xy=(0.,1.),xycoords='axes fraction',
                        xytext=(-34.,5.),textcoords='offset points',
                        fontsize=10.5,va='bottom',ha='left')
            images.append(image)
        fig.canvas.draw()
        bar_gap,bar_height=.21,.065
        for ax,image in zip(axes,images):
            pos=ax.get_position()
            cax=fig.add_axes([pos.x0,pos.y0-bar_gap-bar_height,pos.width,bar_height])
            bar=fig.colorbar(image,cax=cax,orientation='horizontal')
            bar.locator=MaxNLocator(nbins=5,min_n_ticks=3,integer=True,steps=[1,2,2.5,4,5,10])
            bar.formatter=StrMethodFormatter('{x:,g}')
            bar.update_ticks()
            bar.set_label('Modulus (MPa)',fontsize=9.5,labelpad=3)
            bar.ax.tick_params(which='both',direction='in',labelsize=8.5,length=3.,width=.75,pad=3)
            bar.outline.set_linewidth(.75)
        save_figure(fig,output/'test_truth_fields',configuration)
        plt.close(fig)


def plot_evaluation(directory, configuration=None, *, sample_ids=None):
    """Render ECDF and spatial field comparison figures from saved evaluation records."""
    directory = Path(directory).resolve()
    metadata = json.loads((directory / 'evaluation.json').read_text(encoding='utf-8'))
    if metadata['status'] not in ('evaluated', 'completed', 'plot_failed'):
        raise ValueError('Require completed numerical evaluation before plotting')
    for name, digest in metadata['files'].items():
        path = directory / name
        if path.name == 'predictions.npz' and not path.exists() and not metadata['settings']['field_sample_ids']:
            continue
        if file_sha256(path) != digest:
            raise ValueError(f'Evaluation file changed: {name}')
    frame = pd.read_csv(directory / 'per_sample.csv')
    if sample_ids is None:
        sample_ids = metadata['settings']['field_sample_ids']
    sample_ids = set(sample_ids)
    if missing := sample_ids - set(frame.sample_id):
        raise ValueError(f'Samples absent from the evaluation: {sorted(missing)}')
    levels = sorted(metadata['settings']['noise_levels'])
    output = directory / 'figures'
    models = metadata.get('models', {})
    identities = {method: models.get(method, {}).get('model_name', method) for method in metadata['methods']}
    order = ('MSE', 'A', 'Apparent Modulus')
    methods = sorted(identities, key=lambda m: order.index(identities[m]) if identities[m] in order else len(order))
    with publication_style(configuration, network=True) as options:
        configured = options['network_comparison_styles']
        styles = {method: dict(configured.get(identities[method], dict(label=method, color='#377EB8'))) for method in methods}
        compare_variants = metadata['settings'].get('compare_mse_variants', False)
        scaling_noise_styles = getattr(configuration, 'NETWORK_SCALING_NOISE_PLOT_STYLES', NETWORK_SCALING_NOISE_PLOT_STYLES)
        for method in styles.keys() & scaling_noise_styles.keys():
            styles[method].update(scaling_noise_styles[method])
        scaling_noise_methods = getattr(configuration, 'NETWORK_SCALING_NOISE_METHODS', NETWORK_SCALING_NOISE_METHODS)
        case_only_test = metadata['settings']['split'] == 'test' and metadata['settings'].get('sample_ids')
        if not case_only_test and (metadata['settings']['split'] != 'test' or len(methods) > 1):
            errors = {}
            finite = frame[np.isfinite(frame.relative_l1_percent)]
            for (method, noise), group in finite.groupby(['method', 'noise_percent']):
                errors[method, noise, 'all'] = np.sort(group.relative_l1_percent.to_numpy())
                for family, subset in group.groupby('family'):
                    errors[method, noise, family] = np.sort(subset.relative_l1_percent.to_numpy())
            plot_methods = list(scaling_noise_methods) if set(scaling_noise_methods) <= set(methods) else methods
            ticks = (
                getattr(configuration, 'NETWORK_SCALING_NOISE_ECDF_TICKS_PERCENT', NETWORK_SCALING_NOISE_ECDF_TICKS_PERCENT)
                if set(scaling_noise_methods) <= set(methods)
                else getattr(configuration, 'NETWORK_ECDF_TICKS_PERCENT', NETWORK_ECDF_TICKS_PERCENT)
            )
            legend_options = dict(handlelength=3.0, fontsize=12.5) if set(scaling_noise_methods) <= set(methods) else ({} if compare_variants else None)
            _plot_noise_ecdf(output, errors, levels, plot_methods, styles, configuration,
                             ticks=ticks, legend_options=legend_options)
        if 'A' in methods and set(scaling_noise_methods) <= set(methods):
            field_methods = ['A', *scaling_noise_methods]
        elif set(methods) == {'A', 'equiv_noisy'}:
            field_methods = ['A', 'equiv_noisy']
        else:
            field_methods = methods
        _plot_sample_fields(directory, frame, metadata, field_methods, styles, options, configuration,
                            sample_ids=sample_ids)
