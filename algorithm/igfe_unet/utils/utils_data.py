"""CPU-only generation, physics preparation and grid-grouped NumPy pairing."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import scipy

from fgm_asm.fem_forward import fem_assemble, forward_solver, peak_principal_strain, assemble_element_forces
from fgm_asm.load_case import displacement_to_dofs, prepare_physics_inputs
from fgm_asm.material import generate_fgm_modulus
from fgm_asm.mesh import MeshInfo, setup_boundary_conditions
from lib.run_layout import active_source_files, json_value
from lib.experiment_data import file_sha256

FAMILIES = ('exp', 'bil', 'grf')
SPLITS = ('train', 'val', 'test')
INTEGER_FIELDS = ('sample_id', 'parent_id', 'family_id', 'group_id', 'split_id',
                  'material_seed', 'attempts')
REAL_FIELDS = ('a', 'b', 'E0_MPa', 'ell_mm', 'ell_over_H', 'sigma_g',
               'force_quantile', 'modulus_quantile', 'F_upper_N',
               'peak_strain_reference', 'peak_strain', 'equilibrium_residual',
               'prepared_equilibrium_residual')
ARRAY_NAMES = ('input', 'output', 'dof', 'force', 'force_ele')
FORCE_SOURCE = 'assembled_clean_label_internal_force_all_dofs'
SHARED_FIELDS = ('fixed_dofs', 'free_dofs', 'element_nodes', 'element_dofs')
SAMPLE_FIELDS = ('conditions',) + INTEGER_FIELDS + REAL_FIELDS


class _RejectedCase(ValueError):
    """A sampled material/load violates the declared admissibility conditions."""


def make_prediction_protocol(manifest: dict) -> dict:
    """Freeze the training definitions needed for prediction without its dataset."""
    if manifest['loading_mode']!='two_end_traction' or manifest['conditions_columns']!=['L_mm','H_mm','F_N']:
        raise ValueError('Prediction requires two-end traction and conditions L_mm/H_mm/F_N')
    for key,value in dict(length='mm',displacement='mm',force='N',modulus='MPa').items():
        if manifest['units'][key]!=value:
            raise ValueError(f'Unsupported training unit for {key}')
    cfg=manifest['configuration'];groups=cfg['groups']
    materials=[m for g in groups for m in g['materials'].values()]
    return dict(schema_version=1,mesh_settings=deepcopy(manifest['mesh_settings']),
        thickness_mm=cfg['thickness_mm'],nu=cfg['nu'],loading_mode=manifest['loading_mode'],
        units=deepcopy(manifest['units']),conditions_columns=list(manifest['conditions_columns']),
        displacement_channels=['ux','uy'],array_order='sample,channel,y,x',
        coordinate_frame='x in [0,L], y in [0,H], origin at lower-left',
        displacement_gauge='ux(0,0)=uy(0,0)=uy(L,0)=0',
        dic_interpolation='local bilinear interpolation on measured affine lattice; no extrapolation or hole filling',
        training_ranges=dict(width_mm=[min(g['width_mm'][0] for g in groups),max(g['width_mm'][1] for g in groups)],
            aspect_ratio=list(cfg['aspect_ratio']),force_N=[min(m['force_N'][0] for m in materials),max(m['force_N'][1] for m in materials)],
            modulus_MPa=[min(m['modulus_MPa'][0] for m in materials),max(m['modulus_MPa'][1] for m in materials)]))


def prepare_dic_input(coordinates, displacement, grid_ids, conditions, thickness_mm, nu,
                      normalization: dict, protocol: dict, *,
                      affine_tolerance_mm: float = 1e-5) -> tuple[dict,dict]:
    """Prepare one experimental [1,2,Ny,Nx] input and [1,3] conditions."""
    from lib.dic_preprocessing import interpolate_dic_to_points
    conditions=np.asarray(conditions,dtype=float)
    if conditions.shape!=(3,) or not np.isfinite(conditions).all() or np.any(conditions<=0):
        raise ValueError('Expected positive finite L_mm/H_mm/F_N conditions')
    if protocol['schema_version']!=1 or protocol['displacement_gauge']!='ux(0,0)=uy(0,0)=uy(L,0)=0':
        raise ValueError('Unsupported checkpoint displacement reference convention')
    if (protocol['conditions_columns']!=['L_mm','H_mm','F_N'] or protocol['displacement_channels']!=['ux','uy']
            or protocol['array_order']!='sample,channel,y,x' or protocol['loading_mode']!='two_end_traction'):
        raise ValueError('Checkpoint input or loading conventions do not match experimental prediction')
    for key,value in dict(length='mm',displacement='mm',force='N',modulus='MPa').items():
        if protocol['units'][key]!=value: raise ValueError(f'Unsupported checkpoint unit: {key}')
    if not np.isclose(thickness_mm,protocol['thickness_mm'],rtol=1e-10,atol=1e-12) or not np.isclose(nu,protocol['nu'],rtol=0,atol=1e-12):
        raise ValueError('Experimental thickness/Poisson ratio differs from fixed training physics')
    scale=np.array([normalization[k] for k in ('length_mm','force_N','displacement_mm','modulus_MPa')])
    if not np.isfinite(scale).all() or np.any(scale<=0): raise ValueError('Checkpoint normalization must be positive and finite')
    length,height,force=conditions
    mesh=MeshInfo.from_density(length,height,**protocol['mesh_settings'])
    observed,supported=interpolate_dic_to_points(coordinates,displacement,mesh.coord,grid_ids,
                                                 affine_tolerance_mm=affine_tolerance_mm)
    measured=observed.reshape(mesh.nods_y,mesh.nods_x,2)
    tx,ty=measured[0,0]
    omega=(measured[0,-1,1]-ty)/length
    rigid=np.column_stack([tx-omega*mesh.coord[:,1],ty+omega*mesh.coord[:,0]])
    gauged=observed-rigid
    conditions_scale=np.array([scale[0],scale[0],scale[1]])
    arrays=dict(coordinates=mesh.coord.copy(),displacement_observed=observed,
        displacement_gauged=gauged,valid_mask=supported.reshape(mesh.nods_y,mesh.nods_x),
        input=(gauged.reshape(mesh.nods_y,mesh.nods_x,2).transpose(2,0,1)[None]/scale[2]),
        conditions=conditions[None]/conditions_scale,conditions_physical=conditions[None])
    warnings=[];ranges=protocol['training_ranges']
    for name,value in [('width_mm',height),('aspect_ratio',length/height),('force_N',force)]:
        if not ranges[name][0]<=value<=ranges[name][1]: warnings.append(f'{name} is outside the declared training range')
    return arrays,dict(shape=[mesh.nods_y,mesh.nods_x],gauge_parameters=dict(tx_mm=float(tx),ty_mm=float(ty),rotation_rad=float(omega)),
        warnings=warnings,interpolation=protocol['dic_interpolation'],
        reference_coordinate_tolerance_mm=float(affine_tolerance_mm),
        physical_geometry_unchanged=True,reference_conversion='Experimental displacement only; synthetic training displacement is unchanged')


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _interval(value, name, *, positive=False):
    bounds = np.asarray(value, dtype=float)
    if (bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[1] <= bounds[0]
            or (positive and bounds[0] <= 0)):
        raise ValueError(f'{name} requires finite increasing bounds' + (' > 0' if positive else ''))
    return bounds


def integer_allocation(total: int, weights) -> np.ndarray:
    """Largest-remainder allocation with stable ties and exact total count."""
    weights = np.asarray(weights, dtype=float)
    if isinstance(total, (bool, np.bool_)) or not isinstance(total, (int, np.integer)) or total < 0:
        raise ValueError('Allocation total must be a nonnegative integer')
    if (weights.ndim != 1 or not len(weights) or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0)):
        raise ValueError('Allocation weights must be nonnegative and sum to one')
    raw = int(total) * weights
    counts = np.floor(raw).astype(int)
    order = np.argsort(-(raw - counts), kind='stable')
    counts[order[:int(total) - int(counts.sum())]] += 1
    return counts


def _allocation_table(rows, columns):
    """Integer group/split table preserving both requested margins."""
    rows, columns = np.asarray(rows, dtype=int), np.asarray(columns, dtype=int)
    if rows.sum() != columns.sum():
        raise ValueError('Group and split totals disagree')
    if not rows.sum():
        return np.zeros((len(rows), len(columns)), dtype=int)
    raw = np.outer(rows, columns) / rows.sum()
    table = np.floor(raw).astype(int)
    while np.any(rows - table.sum(axis=1)):
        eligible = ((rows - table.sum(axis=1))[:, None] > 0) & ((columns - table.sum(axis=0))[None, :] > 0)
        score = np.where(eligible, raw - table, -np.inf)
        i, j = np.unravel_index(np.argmax(score), score.shape)
        if not eligible[i, j]:
            raise ValueError('Unable to satisfy integer allocation margins')
        table[i, j] += 1
    return table


def _uniform_quantiles(count, rng):
    """Uniform interval midpoints, independently shuffled for each variable."""
    return rng.permutation((np.arange(count, dtype=float) + .5) / count) if count else np.empty(0)


def _rng(spec, sample_id, stream, attempt=0) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([spec['seed'], sample_id, stream, attempt]))


def _set_material(row, material, spec, quantiles, attempt):
    family = FAMILIES[row['family_id'] - 1]
    rng = _rng(spec, row['sample_id'], 3, attempt)
    row['material_seed'] = int((spec['seed'] + (row['sample_id'] - 1) * spec['max_attempts'] + attempt) % 2**32)
    row.update(a=np.nan, b=np.nan, E0_MPa=np.nan, ell_mm=np.nan,
               ell_over_H=np.nan, sigma_g=np.nan, modulus_quantile=float(quantiles[2]))
    lo, hi = material['modulus_MPa']
    if family == 'grf':
        rlo, rhi = spec['grf_relative_length']
        row['ell_over_H'] = float(rlo + quantiles[3] * (rhi - rlo))
        row['ell_mm'] = row['ell_over_H'] * row['H_mm']
        row['sigma_g'] = spec['grf_sigma_g']
        return
    low, high = material['gradient']
    a, b = low + np.asarray(quantiles[:2]) * (high - low)
    if a == 0:
        a = rng.uniform(low, high)
    if b == 0:
        b = rng.uniform(low, high)
    corners = a * np.array([0., 1., 0., 1.]) + b * np.array([0., 0., 1., 1.])
    factors = 1. + corners if family == 'bil' else np.exp(corners)
    if not np.isfinite(factors).all() or factors.min() <= 0:
        raise _RejectedCase('Nonpositive or nonfinite material factor')
    lower, upper = lo / factors.min(), hi / factors.max()
    if upper < lower:
        raise _RejectedCase('Empty E0 interval within whole-field modulus bounds')
    row.update(a=float(a), b=float(b), E0_MPa=float(lower + quantiles[2] * (upper - lower)))


def plan_dataset(configuration, *, source_count: int | None = None,
                 mixed_count: int | None = None) -> dict:
    """Plan identities, uniform parameters, exact quotas and shape buckets; no IO/FE."""
    spec = deepcopy(configuration.DATASET_GENERATION)
    for key, override in (('source_count', source_count), ('mixed_count', mixed_count)):
        if override is not None:
            spec[key] = override
        spec[key] = _positive_integer(spec[key], key)
    for key in ('max_attempts', 'batch_size'):
        spec[key] = _positive_integer(spec[key], key)
    if (isinstance(spec['seed'], (bool, np.bool_)) or not isinstance(spec['seed'], (int, np.integer))
            or spec['seed'] < 0):
        raise ValueError('seed must be a nonnegative integer')
    spec['seed'] = int(spec['seed'])
    if 3 * spec['source_count'] * spec['max_attempts'] > 2**32:
        raise ValueError('source_count/max_attempts exceed the distinct 32-bit material-seed capacity')
    for key in ('thickness_mm', 'reference_force_N', 'max_principal_strain',
                'normalization_length_mm', 'normalization_force_N', 'physics_cache_rtol'):
        if not np.isfinite(spec[key]) or spec[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    if not np.isfinite(spec['nu']) or not -1 < spec['nu'] < .5:
        raise ValueError('nu must lie strictly between -1 and 0.5')
    if not np.isfinite(spec['grf_sigma_g']) or spec['grf_sigma_g'] <= 0:
        raise ValueError('grf_sigma_g must be positive and finite')
    if spec['storage_dtype'] not in ('float32', 'float64'):
        raise ValueError('storage_dtype must be float32 or float64')
    _interval(spec['aspect_ratio'], 'aspect_ratio', positive=True)
    _interval(spec['grf_relative_length'], 'grf_relative_length', positive=True)
    mesh_settings = deepcopy(configuration.NETWORK_MESH)
    MeshInfo.element_counts_from_density(1., 1., **mesh_settings)
    groups = spec['groups']
    weights = [group['fraction'] for group in groups]
    source_groups = integer_allocation(spec['source_count'], weights)
    family_totals = integer_allocation(spec['mixed_count'], [spec['family_ratios'][f] for f in FAMILIES])
    split_weights = [spec['split_ratios'][s] for s in SPLITS]
    source_table = _allocation_table(source_groups, integer_allocation(spec['source_count'], split_weights))
    family_splits = _allocation_table(family_totals, integer_allocation(spec['mixed_count'], split_weights))
    rows, rejection_counts = [], Counter()
    for fi, family in enumerate(FAMILIES):
        mixed_groups = integer_allocation(family_totals[fi], weights)
        mixed_table = _allocation_table(mixed_groups, family_splits[fi])
        if np.any(mixed_table > source_table):
            raise ValueError(f'Insufficient {family} source cases for requested group/split quotas')
        for gi, (group, count) in enumerate(zip(groups, source_groups)):
            hlow, hhigh = _interval(group['width_mm'], 'width_mm', positive=True)
            material = group['materials'][family]
            _interval(material['modulus_MPa'], 'modulus_MPa', positive=True)
            _interval(material['force_N'], 'force_N', positive=True)
            if family != 'grf':
                _interval(material['gradient'], 'gradient')
            rng = _rng(spec, fi + 1, 1, gi)
            columns = [_uniform_quantiles(count, rng) for _ in range(7)]
            splits = rng.permutation(np.repeat(np.arange(3), source_table[gi]))
            selected = np.zeros(count, dtype=bool)
            for si in range(3):
                chosen = rng.choice(np.flatnonzero(splits == si), int(mixed_table[gi, si]), replace=False)
                selected[chosen] = True
            for index in range(count):
                sid = len(rows) + 1
                height = float(hlow + columns[0][index] * (hhigh - hlow))
                rlo, rhi = spec['aspect_ratio']
                length = height * float(rlo + columns[1][index] * (rhi - rlo))
                nx, ny = MeshInfo.element_counts_from_density(length, height, **mesh_settings)
                row = dict(sample_id=sid, parent_id=sid, family_id=fi + 1, group_id=gi + 1,
                    split_id=int(splits[index]), selected=bool(selected[index]),
                    H_mm=height, L_mm=length, Ny=ny + 1, Nx=nx + 1,
                    force_quantile=float(columns[6][index]), attempts=0)
                initial = np.array([column[index] for column in columns[2:6]])
                for attempt in range(spec['max_attempts']):
                    try:
                        quantiles = initial if attempt == 0 else _rng(spec, sid, 2, attempt).random(4)
                        _set_material(row, material, spec, quantiles, attempt)
                        row['attempts'] = attempt + 1
                        break
                    except _RejectedCase as exc:
                        rejection_counts[str(exc)] += 1
                else:
                    raise ValueError(f'Material sampling exhausted for sample {sid}')
                rows.append(row)
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row['Ny'], row['Nx'])].append(row)
    grids = {}
    for shape, items in sorted(buckets.items()):
        training = sum(r['selected'] and r['split_id'] == 0 for r in items)
        grids[f'grid_{shape[0]}x{shape[1]}'] = dict(
            source_counts={f:sum(r['family_id'] == i + 1 for r in items) for i, f in enumerate(FAMILIES)},
            mixed_counts={s:sum(r['selected'] and r['split_id'] == i for r in items) for i, s in enumerate(SPLITS)},
            train_batches=(training + spec['batch_size'] - 1) // spec['batch_size'],
            train_tail=training % spec['batch_size'])
    summary = dict(source_counts={f:spec['source_count'] for f in FAMILIES},
        mixed_counts={f:int(n) for f, n in zip(FAMILIES, family_totals)},
        mixed_splits={s:sum(r['selected'] and r['split_id'] == i for r in rows) for i, s in enumerate(SPLITS)},
        grid_count=len(grids), grids=grids, parameter_rejections=dict(rejection_counts))
    return dict(spec=spec, mesh_settings=mesh_settings, rows=rows, summary=summary)


def _solve_record(row, plan, rejection_counts):
    spec = plan['spec']
    family = FAMILIES[row['family_id'] - 1]
    material_spec = spec['groups'][row['group_id'] - 1]['materials'][family]
    lo, hi = material_spec['modulus_MPa']
    flow, fhigh = material_spec['force_N']
    mesh = MeshInfo(row['L_mm'], row['H_mm'], row['Nx'] - 1, row['Ny'] - 1)
    bc = setup_boundary_conditions(mesh, mesh.geo_l, mesh.geo_h,
                                   spec['reference_force_N'], spec['thickness_mm'])
    for attempt in range(row['attempts'] - 1, spec['max_attempts']):
        try:
            if attempt >= row['attempts']:
                _set_material(row, material_spec, spec, _rng(spec, row['sample_id'], 2, attempt).random(4), attempt)
            if family == 'grf':
                field, material = generate_fgm_modulus(mesh, 'grf', grf_E_min=lo, grf_E_max=hi,
                    grf_sigma_g=row['sigma_g'], grf_ell=row['ell_mm'], grf_seed=row['material_seed'], nu=spec['nu'])
            else:
                ex, ey = (1 + row['a'], 1 + row['b']) if family == 'bil' else (np.exp(row['a']), np.exp(row['b']))
                field, material = generate_fgm_modulus(mesh, family, Ex=ex, Ey=ey,
                    modulus_scale=row['E0_MPa'], nu=spec['nu'])
            if (not np.isfinite(field).all() or field.min() < lo * (1 - 1e-12)
                    or field.max() > hi * (1 + 1e-12)):
                raise _RejectedCase('Whole-field modulus bounds violated')
            material.update(field.ravel())
            fem = fem_assemble(mesh, material, bc)
            reference = forward_solver(fem)
            strain = peak_principal_strain(mesh, reference)
            if not np.isfinite(strain) or strain <= 0:
                raise _RejectedCase('Nonpositive or nonfinite reference strain')
            upper = min(fhigh, spec['reference_force_N'] * spec['max_principal_strain'] / strain)
            if upper <= flow:
                raise _RejectedCase('Strain-limited force interval is empty')
            force = flow + row['force_quantile'] * (upper - flow)
            displacement = reference * (force / spec['reference_force_N'])
            peak = peak_principal_strain(mesh, displacement)
            if peak > spec['max_principal_strain'] * (1 + 1e-10):
                raise RuntimeError('Linear force scaling failed the strain check')
            residual = fem.K @ reference - bc['force']
            relative = np.linalg.norm(residual[fem.free_dof]) / np.linalg.norm(bc['force'][fem.free_dof])
            if not np.isfinite(relative) or relative > 1e-7:
                raise RuntimeError('Reference FE solve failed equilibrium verification')
            label = field.astype(spec['storage_dtype'])
            log_gauss = np.log(label.astype(float).ravel())[mesh.ele_nods_id - 1] @ mesh.gauss_N.T
            mean_log = float(np.sum(log_gauss.T * mesh.gauss_abs_det_j * mesh.gauss_w[:, None])
                             / (mesh.geo_l * mesh.geo_h))
            row.update(F_N=float(force), F_upper_N=float(upper), peak_strain_reference=float(strain),
                peak_strain=float(peak), equilibrium_residual=float(relative), attempts=attempt + 1)
            return displacement.reshape(row['Ny'], row['Nx'], 2).transpose(2, 0, 1), label[None], mean_log, mesh
        except _RejectedCase as exc:
            rejection_counts[str(exc)] += 1
    raise RuntimeError(f"Sample {row['sample_id']} exceeded max_attempts={spec['max_attempts']}")


def _parameters(rows: list[dict]) -> dict[str, np.ndarray]:
    result = dict(conditions=np.asarray([[r['L_mm'], r['H_mm'], r['F_N']] for r in rows], dtype=np.float64))
    result.update({key:np.asarray([r[key] for r in rows], dtype=np.int64)[:, None] for key in INTEGER_FIELDS})
    result.update({key:np.asarray([r[key] for r in rows], dtype=np.float64)[:, None] for key in REAL_FIELDS})
    return result


def process_single_case(displacement: np.ndarray, modulus: np.ndarray,
                        conditions: np.ndarray, settings: dict, *, meshes=None) -> dict:
    """Pack one shape/family batch and verify FE equilibrium residuals on CPU."""
    displacement, modulus = np.asarray(displacement), np.asarray(modulus)
    conditions = np.asarray(conditions, dtype=float)
    displacement_to_dofs(displacement)
    count, _, ny, nx = displacement.shape
    if (modulus.shape != (count, 1, ny, nx) or not np.isfinite(modulus).all()
            or np.any(modulus <= 0) or conditions.shape != (count, 3) or not np.isfinite(conditions).all()):
        raise ValueError('Expected aligned U[N,2,Ny,Nx], E[N,1,Ny,Nx] and conditions[N,3]')
    if meshes is not None and len(meshes) != count:
        raise ValueError('Prepared mesh count must equal sample count')
    dtype = settings['storage_dtype']
    result = dict(input=displacement.astype(dtype), output=modulus.astype(dtype),
        dof=np.empty((count, 2*ny*nx), dtype=dtype), force=np.empty((count, 2*ny*nx), dtype=dtype),
        force_ele=np.empty((count, (ny-1)*(nx-1), 8, 1), dtype=dtype),
        prepared_equilibrium_residual=np.empty((count, 1)),
        element_operator=np.empty((count, (ny-1)*(nx-1), 8, 4)))
    shared = None
    for i, (length, height, force) in enumerate(conditions):
        mesh = meshes[i] if meshes is not None else MeshInfo(length, height, nx-1, ny-1)
        if ((mesh.nods_y, mesh.nods_x) != (ny, nx) or not np.isclose(mesh.geo_l, length)
                or not np.isclose(mesh.geo_h, height)):
            raise ValueError('Mesh and physical sample geometry disagree')
        result['dof'][i] = displacement_to_dofs(result['input'][i:i+1])[0]
        physics = prepare_physics_inputs(mesh, result['dof'][i], force,
                                         settings['thickness_mm'], settings['nu'])
        result['element_operator'][i] = physics['element_operator']
        e_ele = result['output'][i, 0].ravel()[physics['element_nodes']]
        result['force_ele'][i, ..., 0] = np.einsum('eia,ea->ei', physics['element_operator'], e_ele)
        assembled = assemble_element_forces(mesh, result['force_ele'][i])
        free = physics['free_dofs']
        applied = physics['force']
        residual = np.linalg.norm((assembled-applied)[free]) / np.linalg.norm(applied[free])
        if not np.isfinite(residual) or residual > settings['physics_cache_rtol']:
            raise RuntimeError(f'Prepared internal/external force mismatch: {residual:.6g}')
        result['prepared_equilibrium_residual'][i, 0] = residual
        result['force'][i] = assembled
        indices = {key:physics[key] for key in SHARED_FIELDS}
        if shared is not None and any(not np.array_equal(indices[k], shared[k]) for k in SHARED_FIELDS):
            raise ValueError('One shape batch must share topology and boundary indices')
        shared = indices
    result['shared'] = shared
    return result


def create_mix_dataset(parts: list[dict], rng: np.random.Generator) -> dict:
    """Merge prepared cases using ONE permutation for all per-sample fields."""
    if not parts:
        raise ValueError('No prepared samples to mix')
    common = {key:parts[0]['parameters'][key] for key in SHARED_FIELDS}
    for part in parts:
        count = len(part['input'])
        if count < 1 or any(len(part[key]) != count for key in ARRAY_NAMES) or any(
                len(part['parameters'][key]) != count for key in SAMPLE_FIELDS):
            raise ValueError('All mixed arrays and sample parameters must share one sample axis')
        if any(not np.array_equal(common[k], part['parameters'][k]) for k in SHARED_FIELDS):
            raise ValueError('Cannot mix incompatible topology/boundary indices')
    arrays = {key:np.concatenate([p[key] for p in parts], axis=0) for key in ARRAY_NAMES}
    params = {key:np.concatenate([p['parameters'][key] for p in parts], axis=0) for key in SAMPLE_FIELDS}
    perm = rng.permutation(len(arrays['input']))
    return {**{key:value[perm] for key, value in arrays.items()},
            'parameters':{**{key:value[perm] for key, value in params.items()}, **common}}


def _write_pair(directory, arrays: dict, parameters: dict):
    directory.mkdir(parents=True, exist_ok=False)
    entries = {}
    for key in ARRAY_NAMES:
        filename = f'{key}.npy'
        path = directory / filename
        with path.open('xb') as stream:
            np.save(stream, arrays[key], allow_pickle=False)
        entries[filename] = dict(bytes=path.stat().st_size, sha256=file_sha256(path))
    path = directory / 'parameters.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, **parameters)
    entries[path.name] = dict(bytes=path.stat().st_size, sha256=file_sha256(path))
    return entries


def _write_manifest(path, record):
    temporary = path.with_suffix('.json.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(json_value(record), stream, indent=2, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def generate_dataset(plan: dict, output: str | Path, *, progress=print) -> dict:
    """Generate into a new/empty directory, retaining explicit failure checkpoints."""
    output = Path(output).resolve()
    if not output.name.isascii():
        raise ValueError('Dataset directory names must use English ASCII characters')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f'Refusing to overwrite existing dataset: {output}')
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'dataset_manifest.json'
    with manifest_path.open('x', encoding='utf-8') as stream:
        stream.write('{}\n')
    spec = plan['spec']
    source_root = Path(__file__).resolve().parents[2]
    started = time.perf_counter()
    record = dict(schema_version=3, status='generating', created_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv, configuration=json_value(spec), mesh_settings=plan['mesh_settings'],
        summary=plan['summary'], units=dict(length='mm', displacement='mm', force='N', modulus='MPa',
                                          force_cache='N/mm'),
        conditions_columns=['L_mm', 'H_mm', 'F_N'], family_ids={f:i + 1 for i, f in enumerate(FAMILIES)},
        split_ids={s:i for i, s in enumerate(SPLITS)}, array_order='sample,channel,y,x; interleaved ux/uy FE DOFs',
        loading_mode='two_end_traction', force_convention='unit-thickness K; left/right resultants -F/t,+F/t; cached forces in N/mm',
        reference_frame='Original FE coordinates x in [0,L], y in [0,H]; origin at lower-left; forward solver displacement gauge retained without additional rigid projection.',
        sample_parameter_fields=list(SAMPLE_FIELDS), shared_parameter_fields=list(SHARED_FIELDS), index_base=0,
        force_source=FORCE_SOURCE,
        force_ele_source='Element internal forces K_e(E) u_e per unit thickness (N/mm).',
        precomputation='Geometry/nu templates cached on each mesh; C_e(current_u) prepared in memory. No operator tensors duplicated on disk.',
        noise='Clean displacements stored; displacement-noise variants are deferred and keep the parent split.',
        sampling='Uniform equal-interval midpoints independently shuffled; conditional E0 and force; bounded material rejection within original geometry/stratum.',
        missing_material_parameters='NaN in NumPy columns for parameters not applicable to the family.',
        source_sha256={p.relative_to(source_root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in active_source_files(source_root)},
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        completed_grids=[], files={}, rejections={})
    for key, command in (('git_revision', ['rev-parse', 'HEAD']), ('git_dirty', ['status', '--porcelain'])):
        try:
            value = subprocess.check_output(['git', *command], cwd=source_root, stderr=subprocess.DEVNULL, text=True).strip()
            record[key] = bool(value) if key == 'git_dirty' else value
        except (OSError, subprocess.CalledProcessError):
            record[key] = None
    _write_manifest(manifest_path, record)
    buckets = defaultdict(list)
    for row in plan['rows']:
        buckets[(row['Ny'], row['Nx'])].append(row)
    rejections = Counter(plan['summary']['parameter_rejections'])
    train_logs, train_ids = [], []
    try:
        for shape, rows in sorted(buckets.items()):
            grid = f'grid_{shape[0]}x{shape[1]}'
            mixed = {s:[] for s in SPLITS}
            for fi, family in enumerate(FAMILIES, start=1):
                items = [r for r in rows if r['family_id'] == fi]
                if not items:
                    continue
                ndof, nelem = 2 * shape[0] * shape[1], (shape[0]-1) * (shape[1]-1)
                arrays = dict(input=np.empty((len(items), 2, *shape), dtype=spec['storage_dtype']),
                    output=np.empty((len(items), 1, *shape), dtype=spec['storage_dtype']),
                    dof=np.empty((len(items), ndof), dtype=spec['storage_dtype']),
                    force=np.empty((len(items), ndof), dtype=spec['storage_dtype']),
                    force_ele=np.empty((len(items), nelem, 8, 1), dtype=spec['storage_dtype']))
                shared = None
                for i, row in enumerate(items):
                    raw_u, e, mean_log, mesh = _solve_record(row, plan, rejections)
                    conditions = np.array([[row['L_mm'], row['H_mm'], row['F_N']]])
                    prepared = process_single_case(raw_u[None], e[None], conditions, spec, meshes=[mesh])
                    for key in ARRAY_NAMES:
                        arrays[key][i] = prepared[key][0]
                    shared = prepared['shared']
                    row['prepared_equilibrium_residual'] = float(prepared['prepared_equilibrium_residual'][0, 0])
                    if row['selected'] and row['split_id'] == 0:
                        train_logs.append(mean_log)
                        train_ids.append(row['parent_id'])
                params = {**_parameters(items), **shared}
                directory = output / grid / f'data_{family}'
                record['files'][directory.relative_to(output).as_posix()] = _write_pair(directory, arrays, params)
                for si, split in enumerate(SPLITS):
                    indices = np.array([i for i, r in enumerate(items) if r['selected'] and r['split_id'] == si], dtype=int)
                    if indices.size:
                        mixed[split].append({**{key:arrays[key][indices] for key in ARRAY_NAMES},
                            'parameters':{**{key:params[key][indices] for key in SAMPLE_FIELDS},
                                          **{key:params[key] for key in SHARED_FIELDS}}})
            for si, split in enumerate(SPLITS):
                parts = mixed[split]
                if not parts:
                    continue
                prepared_mix = create_mix_dataset(parts, _rng(spec, shape[0], 4 + si, shape[1]))
                directory = output / grid / 'data_mix' / split
                record['files'][directory.relative_to(output).as_posix()] = _write_pair(directory, prepared_mix,
                                                                                     prepared_mix['parameters'])
            record['completed_grids'].append(grid)
            record.update(rejections=dict(rejections), elapsed_seconds=time.perf_counter() - started)
            _write_manifest(manifest_path, record)
            if progress:
                progress(f'Generated {grid}: {len(rows)} source cases ({len(record["completed_grids"])}/{len(buckets)} grids)')
        if not train_logs:
            raise ValueError('No selected training parents for normalization')
        estar = float(np.exp(np.mean(train_logs)))
        record['normalization'] = dict(length_mm=spec['normalization_length_mm'],
            force_N=spec['normalization_force_N'], modulus_MPa=estar,
            force_per_thickness_N_per_mm=spec['normalization_force_N'] / spec['thickness_mm'],
            displacement_mm=spec['normalization_force_N'] / (spec['thickness_mm'] * estar),
            method='Equal parent contributions; area-weighted geometric mean of stored nodal labels.',
            training_parent_count=len(train_ids), training_parent_ids_sha256=hashlib.sha256(
                np.asarray(sorted(train_ids), dtype='<i8').tobytes()).hexdigest())
        record.update(status='completed', elapsed_seconds=time.perf_counter() - started)
        _write_manifest(manifest_path, record)
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}', rejections=dict(rejections),
                      elapsed_seconds=time.perf_counter() - started)
        _write_manifest(manifest_path, record)
        raise
    return record


def verify_dataset(output: str | Path) -> dict:
    """Verify NumPy caches, mixed identities, physical bounds and normalization."""
    output = Path(output).resolve()
    record = json.loads((output / 'dataset_manifest.json').read_text(encoding='utf-8'))
    if (record.get('schema_version') != 3 or record.get('loading_mode') != 'two_end_traction'
            or record.get('force_source') != FORCE_SOURCE):
        raise ValueError('Generate a schema-3 dataset with full clean force targets; older force caches are separate snapshots')
    if record['status'] != 'completed':
        raise ValueError('Dataset is not marked completed')
    spec = record['configuration']
    source, mixed_ids = {}, set()
    totals, mixes, splits = Counter(), Counter(), Counter()
    training_logs, training_ids = [], []
    maximum_prepared_residual = 0.
    paths = sorted(record['files'], key=lambda p: ('data_mix' in Path(p).parts, p))
    expected_files = {f'{key}.npy' for key in ARRAY_NAMES} | {'parameters.npz'}
    for relative in paths:
        directory = output / relative
        if not directory.resolve().is_relative_to(output):
            raise ValueError('Manifest path escapes dataset directory')
        if set(record['files'][relative]) != expected_files or {p.name for p in directory.iterdir()} != expected_files:
            raise ValueError(f'Unexpected files in paired dataset directory: {relative}')
        for name, entry in record['files'][relative].items():
            if file_sha256(directory / name) != entry['sha256']:
                raise ValueError(f'File hash mismatch: {relative}/{name}')
        arrays = {key:np.load(directory / f'{key}.npy', mmap_mode='r', allow_pickle=False) for key in ARRAY_NAMES}
        with np.load(directory / 'parameters.npz', allow_pickle=False) as archive:
            params = {key:archive[key] for key in archive.files}
        shape = tuple(map(int, Path(relative).parts[0].removeprefix('grid_').split('x')))
        ny, nx = shape
        count = len(arrays['input'])
        ndof, nelem = 2*ny*nx, (ny-1)*(nx-1)
        expected_shapes = dict(input=(count,2,ny,nx), output=(count,1,ny,nx),
            dof=(count,ndof), force=(count,ndof), force_ele=(count,nelem,8,1))
        if (count < 1 or set(params) != set(SAMPLE_FIELDS + SHARED_FIELDS)
                or any(arrays[k].shape != expected_shapes[k] or not np.isfinite(arrays[k]).all()
                       or arrays[k].dtype != np.dtype(spec['storage_dtype']) for k in ARRAY_NAMES)
                or np.any(arrays['output'] <= 0) or params['conditions'].shape != (count,3)
                or any(params[k].shape != (count,1) for k in INTEGER_FIELDS + REAL_FIELDS)):
            raise ValueError(f'Invalid paired array shapes: {relative}')
        if not np.array_equal(arrays['dof'], displacement_to_dofs(arrays['input'])):
            raise ValueError('Cached dof does not correspond to the stored displacement')
        first_length, first_height, _ = params['conditions'][0]
        reference_mesh = MeshInfo(first_length, first_height, nx-1, ny-1)
        reference_bc = setup_boundary_conditions(reference_mesh, first_length, first_height, 1., spec['thickness_mm'])
        shared = dict(fixed_dofs=reference_bc['fixdof'],
            free_dofs=np.setdiff1d(np.arange(ndof), reference_bc['fixdof'], assume_unique=True),
            element_nodes=reference_mesh.ele_nods_id-1, element_dofs=reference_mesh.ele_dof_id)
        if any(not np.array_equal(params[k], shared[k]) for k in SHARED_FIELDS):
            raise ValueError('Stored zero-based mesh/boundary indices disagree with the common FE kernel')
        wx = np.r_[.5, np.ones(nx-2), .5] / (nx-1)
        wy = np.r_[.5, np.ones(ny-2), .5] / (ny-1)
        area_weights = np.outer(wy,wx)
        is_mix = 'data_mix' in Path(relative).parts
        for i in range(count):
            sid, parent = (int(params[k][i,0]) for k in ('sample_id','parent_id'))
            fi, gi, si = (int(params[k][i,0]) for k in ('family_id','group_id','split_id'))
            if sid < 1 or not (1 <= fi <= 3 and 1 <= gi <= len(spec['groups']) and 0 <= si <= 2):
                raise ValueError('Invalid sample, family, group or split identity')
            family, split = FAMILIES[fi-1], SPLITS[si]
            length, height, force = params['conditions'][i]
            group, bounds = spec['groups'][gi-1], spec['groups'][gi-1]['materials'][family]
            ratio = length/height
            strain0, peak, upper, q, equilibrium, prepared = (params[k][i,0] for k in
                ('peak_strain_reference','peak_strain','F_upper_N','force_quantile',
                 'equilibrium_residual','prepared_equilibrium_residual'))
            if (not np.isfinite([length,height,force,strain0,peak,upper,q,equilibrium,prepared]).all()
                    or strain0 <= 0 or peak <= 0 or equilibrium > 1e-7 or not 0 <= q <= 1
                    or not group['width_mm'][0] <= height <= group['width_mm'][1]
                    or not spec['aspect_ratio'][0] <= ratio <= spec['aspect_ratio'][1]
                    or not bounds['force_N'][0] <= force <= bounds['force_N'][1]
                    or peak > spec['max_principal_strain']*(1+1e-10)
                    or arrays['output'][i].min() < bounds['modulus_MPa'][0]*(1-1e-6)
                    or arrays['output'][i].max() > bounds['modulus_MPa'][1]*(1+1e-6)):
                raise ValueError(f'Physical metadata/bounds mismatch for sample {sid}')
            expected_upper = min(bounds['force_N'][1], spec['reference_force_N']*spec['max_principal_strain']/strain0)
            if (not np.isclose(upper,expected_upper,rtol=1e-12)
                    or not np.isclose(force,bounds['force_N'][0]+q*(upper-bounds['force_N'][0]),rtol=1e-12)
                    or not np.isclose(peak,strain0*force/spec['reference_force_N'],rtol=1e-10)):
                raise ValueError('Conditional force or strain scaling is inconsistent')
            if family == 'grf':
                relative_length = params['ell_over_H'][i,0]
                if (not spec['grf_relative_length'][0] <= relative_length <= spec['grf_relative_length'][1]
                        or not np.isclose(params['ell_mm'][i,0],relative_length*height)
                        or params['sigma_g'][i,0] != spec['grf_sigma_g']):
                    raise ValueError('GRF correlation parameters disagree')
            counts = MeshInfo.element_counts_from_density(length,height,**record['mesh_settings'])
            if (counts[1]+1,counts[0]+1) != shape:
                raise ValueError('Physical geometry and grid shape disagree')
            assembled = np.bincount(params['element_dofs'].ravel(),
                weights=arrays['force_ele'][i].astype(float).ravel(),minlength=ndof)
            cache_error = np.linalg.norm(assembled-arrays['force'][i])/np.linalg.norm(assembled)
            if not np.isfinite(cache_error) or cache_error > 1e-6:
                raise ValueError('force.npy must assemble clean force_ele on ALL DOFs, including reactions')
            free = params['free_dofs']
            applied = reference_bc['force']*force
            relative_residual = np.linalg.norm((assembled-applied)[free])/np.linalg.norm(applied[free])
            if (relative_residual > spec['physics_cache_rtol'] or not np.isclose(relative_residual,prepared,rtol=1e-6,atol=1e-12)):
                raise ValueError('Clean force target violates prescribed loading on free DOFs within storage tolerance')
            maximum_prepared_residual = max(maximum_prepared_residual,float(relative_residual))
            digest = hashlib.sha256(b''.join(arrays[k][i].tobytes() for k in ARRAY_NAMES)
                + b''.join(params[k][i].tobytes() for k in SAMPLE_FIELDS)).hexdigest()
            if is_mix:
                if sid in mixed_ids or Path(relative).name != split:
                    raise ValueError('Duplicated mixed sample or inconsistent split')
                mixed_ids.add(sid)
                mixes[family] += 1
                splits[split] += 1
                if source.get(sid) != (parent,si,digest):
                    raise ValueError('Mixed sample differs from its source arrays/parameters')
                if si == 0:
                    training_ids.append(parent)
                    training_logs.append(float(np.sum(np.log(arrays['output'][i,0].astype(float))*area_weights)))
            else:
                if sid in source or parent != sid or Path(relative).name != f'data_{family}':
                    raise ValueError('Source identity is duplicated or inconsistent')
                source[sid] = (parent,si,digest)
                totals[family] += 1
    if dict(totals) != record['summary']['source_counts'] or any(
            mixes[f] != record['summary']['mixed_counts'][f] for f in FAMILIES) or any(
            splits[s] != record['summary']['mixed_splits'][s] for s in SPLITS):
        raise ValueError('Persisted counts do not match planned quotas')
    normalization = record['normalization']
    identity_hash = hashlib.sha256(np.asarray(sorted(training_ids),dtype='<i8').tobytes()).hexdigest()
    if (normalization['training_parent_count'] != len(training_ids)
            or normalization['training_parent_ids_sha256'] != identity_hash
            or not np.isclose(normalization['modulus_MPa'],np.exp(np.mean(training_logs)),rtol=1e-10)
            or not np.isclose(normalization['displacement_mm'],normalization['force_N']/(spec['thickness_mm']*normalization['modulus_MPa']))):
        raise ValueError('Normalization is not consistent with selected training labels/identities')
    return dict(source_counts=dict(totals),mixed_counts=dict(mixes),mixed_splits=dict(splits),
                grid_count=record['summary']['grid_count'],max_prepared_equilibrium_residual=maximum_prepared_residual,
                status='verified')
