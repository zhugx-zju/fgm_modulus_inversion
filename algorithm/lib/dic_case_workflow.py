"""Independent preparation, forward, inverse and comparison workflow stages."""

import json
from dataclasses import replace
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import diags

from fgm_asm import MeshInfo, lbfgs_inverse_solver_scipy
from fgm_asm.load_case import evaluate_observation
from fgm_asm.l_curve import select_l_curve_corner
from fgm_asm.research import make_observation_case, partition_modulus, solve_forward
from .dic_preprocessing import (grid_fields_from_points, plot_displacement_clouds,
                                plot_grid_fields, save_dic_comparison)
from .experiment_data import (check_platform_reference, dic_roi_mask, file_sha256,
                              load_calibration, load_dic_platform)
from .results_io import (figure_options, plot_l_curve, plot_plane2d_reconstruction,
                         save_run, save_x_profile)


MECHANICS_SOURCE_FILES = (
    'mesh.py', 'material.py', 'grf.py', 'fem_forward.py', 'observation.py',
    'load_case.py', 'regularization.py', 'inverse_solver.py', 'research.py', 'l_curve.py',
)


def _roi_end_loading(cfg, force_record):
    """Map the net specimen force to a uniform traction on the ROI ends."""
    section_width = force_record.get('load_section_width_mm', getattr(cfg, 'LOAD_SECTION_WIDTH', cfg.GEO_H))
    width, thickness = cfg.GEO_H, cfg.THICKNESS
    measured_force = force_record['mean_corrected_force_N']
    if (not np.isfinite([section_width, width, thickness, measured_force]).all()
            or min(section_width, width, thickness) <= 0 or width > section_width + 1e-7):
        raise ValueError('ROI loading requires finite net force and positive widths and thickness, with ROI within the load section')
    return dict(model_end_force_N=measured_force*width/section_width,
                uniform_traction_MPa=measured_force/(section_width*thickness),
                load_section_width_mm=section_width)


def _solver_summary(result):
    summary = {key: result[key] for key in ('converged', 'message', 'n_iterations',
                                          'n_evaluations', 'final_cost', 'regularization_mode',
                                          'residual_norm', 'regularization_norm')}
    summary['final_gradient_inf'] = float(np.max(np.abs(result['final_gradient'])))
    summary['line_search_restarts'] = result.get('line_search_restarts', [])
    return summary


def _regularization_cost(cfg, gamma, eta):
    return .5*gamma*eta**2


def _regional_comparison(mesh, field, calibration, boundaries):
    values = (field[mesh.ele_nods_id - 1] @ mesh.gauss_N.T).T
    x = np.einsum('en,gn->ge', mesh.x_ele, mesh.gauss_N)
    weights = mesh.gauss_abs_det_j * mesh.gauss_w[:, None]
    groups = np.searchsorted(boundaries, x, side='right')
    rows = []
    for index, record in enumerate(calibration.to_dict(orient='records')):
        mask = groups == index
        if not mask.any():
            raise ValueError('Inversion mesh does not resolve every selected calibration region')
        average = float(np.average(values[mask], weights=weights[mask]))
        spread = float(np.sqrt(np.average((values[mask] - average)**2, weights=weights[mask])))
        rows.append(dict(record, inverse_mean_E_MPa=average, inverse_spatial_sd_MPa=spread,
                         difference_percent=100 * (average / record['mean_E_MPa'] - 1)))
    return pd.DataFrame(rows)


def registration_transform(reference_xy, specification):
    """Return one unit-scale rigid/reflection transform and auditable status."""
    mode = specification['mode']
    note = specification.get('note', '').strip()
    if mode == 'pending':
        return None, None, False
    if not note:
        raise ValueError('Registration requires a provenance/assumption note')
    if mode == 'landmarks':
        raw = np.asarray(specification['dic_points_mm'], dtype=float)
        target = np.asarray(specification['fem_points_mm'], dtype=float)
        if (raw.shape != target.shape or raw.ndim != 2 or raw.shape[1] != 2 or len(raw) < 3 or
                not np.isfinite(raw).all() or not np.isfinite(target).all() or
                np.linalg.matrix_rank(raw-raw.mean(axis=0)) < 2 or
                np.linalg.matrix_rank(target-target.mean(axis=0)) < 2):
            raise ValueError('At least three finite noncollinear paired landmarks are required')
        u, _, vt = np.linalg.svd((raw-raw.mean(axis=0)).T @ (target-target.mean(axis=0)))
        matrix = (u @ vt).T
        offset = target.mean(axis=0)-matrix @ raw.mean(axis=0)
        error = np.max(np.linalg.norm(raw @ matrix.T+offset-target, axis=1))
        tolerance = float(specification['tolerance_mm'])
        if not np.isfinite(tolerance) or tolerance <= 0 or error > tolerance:
            raise ValueError(f'Landmarks disagree under unit-scale registration: max error {error:.6g} mm')
        verified = True
    else:
        matrix = np.asarray(specification['matrix'], dtype=float)
        if mode in ('explicit_verified', 'specimen_marks', 'material_coordinates'):
            offset = np.asarray(specification['offset_mm'], dtype=float)
            verified = mode == 'explicit_verified'
        elif mode == 'assumed_center':
            xy = np.asarray(reference_xy, dtype=float)
            offset = np.asarray(specification['cloud_center_fem_mm'])-matrix @ (
                xy.min(axis=0)+xy.max(axis=0))/2
            verified = False
        else:
            raise ValueError('Unknown registration mode; supply explicit physical coordinate information')
    if (matrix.shape != (2, 2) or offset.shape != (2,) or not np.isfinite(matrix).all() or
            not np.isfinite(offset).all() or
            not np.allclose(matrix @ matrix.T, np.eye(2), atol=1e-10, rtol=1e-9)):
        raise ValueError('Coordinates are mm: matrix must preserve lengths; no span normalization')
    return matrix, offset, verified


def measured_grid_spacing(platform, matrix):
    """Spacing measured from adjacent grid IDs, independent of ROI dimensions."""
    xy = platform.coordinates @ matrix.T
    result = []
    for axis in (0, 1):
        order = np.lexsort((platform.grid_ids[:, 1-axis], platform.grid_ids[:, axis]))
        ids, points = platform.grid_ids[order], xy[order]
        delta = np.diff(ids, axis=0)
        adjacent = (delta[:, axis] == 0) & (np.abs(delta[:, 1-axis]) == 1)
        distances = np.linalg.norm(np.diff(points, axis=0)[adjacent], axis=1)
        if not len(distances) or np.min(distances) <= 0:
            raise ValueError('Need adjacent grid IDs to determine DIC sampling')
        spacing = float(np.median(distances))
        if np.max(np.abs(distances/spacing-1)) > 1e-3:
            design = np.column_stack((np.ones(len(ids)), ids))
            fit, _, rank, _ = np.linalg.lstsq(design, points, rcond=None)
            steps = np.linalg.norm(fit[1:], axis=1)
            tol = platform.metadata.get('reference_coordinate_tolerance_mm', 1e-5)
            if (rank == 3 and np.all(steps > 0) and 0 < tol < .01 * steps.min()
                    and np.max(np.abs(design @ fit - points)) <= tol
                    and abs(fit[1] @ fit[2]) <= 1e-3 * steps.prod()):
                return steps[::-1].tolist()
            raise ValueError('Nonuniform DIC sampling needs explicit point-area weights')
        result.append(spacing)
    return result


def _force_record(cfg, name, item):
    if 'force_N' in item:
        if not item.get('force_note', '').strip():
            raise ValueError(f'{name}: explicit actual force requires a force_note')
        record = {'mean_corrected_force_N': float(item['force_N']),
                  'provenance': item['force_note'], 'reference': cfg.FORCE_REFERENCE}
        if 'frame_force_pairing' in item:
            record.update(reference_force_N=item['reference_force_N'],
                          frame_force_pairing=item['frame_force_pairing'])
    else:
        table = pd.read_csv(cfg.FORCE_PAIRING_CSV)
        selected = table[(table['run'] == item['run']) & (table['setting_N'] == item['setting_N'])]
        if len(selected) != 1:
            raise ValueError(f'{name}: force pairing must match exactly one run/setting row')
        record = selected.iloc[0].to_dict()
        if record['full_force_coverage'] != True:
            raise ValueError(f'{name}: force record does not cover the full DIC window')
        if tuple(item['stages']) != (record['stage_first'], record['stage_last']):
            raise ValueError(f'{name}: DIC and force windows differ')
    force = record['mean_corrected_force_N']
    if not np.isfinite(force) or force <= 0:
        raise ValueError(f'{name}: actual force must be finite and positive')
    return record


def displacement_component_weights(cfg):
    """Quadratic coefficients for FEM (axial ux, transverse uy), not amplitudes."""
    weights = np.asarray(getattr(cfg, 'DISPLACEMENT_COMPONENT_WEIGHTS', (1., 1.)), dtype=float)
    if weights.shape != (2,) or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError('DISPLACEMENT_COMPONENT_WEIGHTS must contain two positive finite coefficients (ux, uy)')
    return weights


def _validate(cfg):
    displacement_component_weights(cfg)
    if cfg.DIC_UNIT != 'mm':
        raise ValueError('Convert positions AND displacements to mm before this pipeline')
    reference_pair = (cfg.DISPLACEMENT_REFERENCE, cfg.FORCE_REFERENCE)
    if reference_pair not in {
            ('initial_unloaded_image', 'corrected_force_from_unloaded_state'),
            ('initial_reference_image', 'force_increment_from_record_start')}:
        raise ValueError('Use matched unloaded references or an explicitly documented record-start force increment')
    if reference_pair[1] == 'force_increment_from_record_start' and not cfg.FORCE_REFERENCE_NOTE.strip():
        raise ValueError('Record-start increments require a note about the DIC/force reference alignment')
    for key in ('GEO_L', 'GEO_H', 'THICKNESS'):
        if not np.isfinite(getattr(cfg, key)) or getattr(cfg, key) <= 0:
            raise ValueError(f'{key} must be positive and finite')
    width = getattr(cfg, 'LOAD_SECTION_WIDTH', cfg.GEO_H)
    if not np.isfinite(width) or width < cfg.GEO_H-1e-7:
        raise ValueError('LOAD_SECTION_WIDTH must be finite and cover the model width')
    if width > cfg.GEO_H+1e-7 and getattr(cfg, 'INTERNAL_SIDE_BOUNDARY', None) != 'traction_free_approximation':
        raise ValueError('An internal-width ROI requires explicit INTERNAL_SIDE_BOUNDARY=traction_free_approximation; exact cut tractions are not implemented')
    for key in ('NEL_X', 'NEL_Y', 'MAX_ITER', 'MAX_FUN'):
        if int(getattr(cfg, key)) != getattr(cfg, key) or getattr(cfg, key) <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if not cfg.NU_VALUES or any(not 0 < nu < .5 for nu in cfg.NU_VALUES):
        raise ValueError('Supply a nonempty list of physical Poisson ratios')
    if cfg.PRIMARY_NU not in cfg.NU_VALUES:
        raise ValueError('PRIMARY_NU must be fixed in NU_VALUES before comparison')
    if set(cfg.FIT_CASES) & set(cfg.PREDICT_CASES) or not cfg.FIT_CASES:
        raise ValueError('Need nonempty fit cases and a disjoint (possibly empty) held-out list')
    if set(cfg.FIT_CASES) | set(cfg.PREDICT_CASES) != set(cfg.PLATFORMS):
        raise ValueError('Every platform must be assigned to fit or prediction')
    if cfg.OUTSIDE_POINT_POLICY not in ('reject', 'crop_to_physical_roi'):
        raise ValueError('Choose reject or crop_to_physical_roi for points outside the model')
    if (len(cfg.GAMMA_CANDIDATES) < 5 or len(set(cfg.GAMMA_CANDIDATES)) != len(cfg.GAMMA_CANDIDATES) or
            any(g <= 0 or not np.isfinite(g) for g in cfg.GAMMA_CANDIDATES)):
        raise ValueError('L-curve requires at least five distinct positive finite gamma candidates')
    if cfg.REGULARIZATION_MODE != 'gradient':
        raise ValueError('Only H1 gradient regularization is supported')
    if any(not np.isfinite(getattr(cfg, key)) or getattr(cfg, key) < 0 for key in ('FTOL', 'GTOL')):
        raise ValueError('FTOL and GTOL must be finite and nonnegative')
    edges = np.r_[0., cfg.REGION_BOUNDARIES_X, cfg.GEO_L]
    if not getattr(cfg,'CALIBRATION_COMPARISON_ENABLED',True):
        if cfg.REGION_INFILL_PERCENT or cfg.REGION_BOUNDARIES_X:
            raise ValueError('Unregistered calibration comparison must not invent material regions')
    elif (len(edges) != len(cfg.REGION_INFILL_PERCENT)+1 or
            not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0)):
        raise ValueError('Material regions must partition the physical model length')


def _optimize(cfg, mesh, cases, gamma, nu, initial=None):
    result = lbfgs_inverse_solver_scipy(
        mesh, observation_cases=cases, E_init=initial,
        gamma=gamma, max_iter=cfg.MAX_ITER, max_fun=cfg.MAX_FUN,
        ftol=cfg.FTOL, gtol=cfg.GTOL, nu=nu,
        regularization_mode=cfg.REGULARIZATION_MODE)
    restarts = []
    while (not result['converged'] and 'ABNORMAL' in result['message'].upper() and
           np.max(np.abs(result['final_gradient'])) <= 10*cfg.GTOL and
           len(restarts) < 2):
        remaining_iterations = cfg.MAX_ITER-result['n_iterations']
        remaining_evaluations = cfg.MAX_FUN-result['n_evaluations']
        if min(remaining_iterations, remaining_evaluations) <= 0:
            break
        previous = result
        retried = lbfgs_inverse_solver_scipy(
            mesh, observation_cases=cases, E_init=previous['E_final'], gamma=gamma,
            max_iter=remaining_iterations, max_fun=remaining_evaluations,
            ftol=cfg.FTOL, gtol=cfg.GTOL, nu=nu, regularization_mode=cfg.REGULARIZATION_MODE,
            )
        restarts.append({'previous_message': previous['message'],
                         'previous_gradient_inf': float(np.max(np.abs(previous['final_gradient']))),
                         'restart_message': retried['message'],
                         'restart_iterations': retried['n_iterations'],
                         'restart_evaluations': retried['n_evaluations']})
        for key in ('cost_history', 'cost_tar_history', 'cost_reg_history',
                    'gradient_norms', 'grad_norm_history'):
            retried[key] = np.r_[previous[key], retried[key][1:]]
        retried['n_iterations'] += previous['n_iterations']
        retried['n_evaluations'] += previous['n_evaluations']
        result = retried
    result['line_search_restarts'] = restarts
    return result


def homogeneous_dic_initial(mesh, cases, thickness, nu):
    """Fit one uniform starting E from fit observations, with separate rigid modes."""
    numerator, denominator = 0., 0.
    if not cases:
        raise ValueError('Homogeneous initialization needs fit observations')
    for case in cases:
        unit_u, _ = solve_forward(mesh, case.bc_info['tensile_end_force'], thickness,
                                  nu, np.ones(mesh.n_nod))
        measured = evaluate_observation(case, np.zeros(mesh.n_dof))['residual']
        predicted = measured-evaluate_observation(case, unit_u)['residual']
        weights = case.observation.weight_vector
        numerator += float(predicted @ (weights*measured))
        denominator += float(predicted @ (weights*predicted))
    if not np.isfinite([numerator, denominator]).all() or min(numerator, denominator) <= 0:
        raise ValueError('Fit DIC does not support a positive finite homogeneous initial modulus')
    initial_E = denominator/numerator
    return np.full(mesh.n_nod, initial_E), {
        'source': 'homogeneous_dic_fit', 'uniform_E_MPa': initial_E,
        'fit_cases': [case.name for case in cases], 'nu': nu,
        'uses_calibration': False, 'uses_prediction_cases': False,
    }


def _metrics(state):
    residual = state['residual'].reshape(-1, 2)
    return {'rms_mm': state['weighted_rms'],
            'rmse_ux_mm': np.sqrt(np.mean(residual[:, 0]**2)),
            'rmse_uy_mm': np.sqrt(np.mean(residual[:, 1]**2)),
            'p95_ux_mm': np.quantile(np.abs(residual[:, 0]), .95),
            'p95_uy_mm': np.quantile(np.abs(residual[:, 1]), .95)}


def dic_mesh_coordinates(reference, matrix, offset):
    """Complete measured lattice in FE order, retaining exported millimetres."""
    xy = reference.coordinates @ np.asarray(matrix).T + np.asarray(offset)
    x, y, _ = grid_fields_from_points(xy, {}, reference.grid_ids)
    if x.size != len(xy):
        raise ValueError('DIC mesh requires a complete rectangular point grid; no missing nodes are filled')
    iy, ix = np.argsort(y.mean(axis=1)), np.argsort(x.mean(axis=0))
    x, y = x[np.ix_(iy, ix)], y[np.ix_(iy, ix)]
    if np.any(np.diff(x, axis=1) <= 0) or np.any(np.diff(y, axis=0) <= 0):
        raise ValueError('DIC mesh axes must be strictly ordered')
    coordinates = np.column_stack([x.ravel(), y.ravel()])
    trial = MeshInfo(np.ptp(x), np.ptp(y), x.shape[1]-1, x.shape[0]-1,
                     nodal_coordinates=coordinates)
    return trial.coord, (trial.nel_x, trial.nel_y)


def extract_material_window(platforms, cfg):
    """Clip one continuous coordinate window without resampling DIC points."""
    if not hasattr(cfg, 'MATERIAL_WINDOW_MM'):
        return platforms
    spec = cfg.REGISTRATION
    if spec['mode'] != 'material_coordinates' or not spec.get('shared_reference_confirmed'):
        raise ValueError('Material-window extraction requires a confirmed shared reference and material map')
    lower, upper = np.asarray(cfg.MATERIAL_WINDOW_MM, dtype=float)
    if not np.isfinite([lower, upper]).all() or lower >= upper:
        raise ValueError('MATERIAL_WINDOW_MM must contain two increasing finite coordinates')
    matrix = np.asarray(spec['matrix'], dtype=float)
    sign = spec['material_x_sign']
    if sign not in (-1, 1):
        raise ValueError('material_x_sign must be +1 or -1')
    selected = {}
    for name, platform in platforms.items():
        axial = (platform.coordinates @ matrix.T)[:, 0]
        material = spec['manufacturing_anchor_mm'] + sign*(axial-spec['raw_axial_anchor_mm'])
        inside = (material >= lower-1e-7) & (material <= upper+1e-7)
        if inside.sum() < 4:
            raise ValueError(f'{name}: requested material window has insufficient DIC coverage')
        ids = platform.grid_ids[inside]
        if len(ids) != np.prod(np.ptp(ids, axis=0)+1):
            raise ValueError(f'{name}: coordinate crop must retain a complete rectangular DIC grid')
        bounds = [float(material[inside].min()), float(material[inside].max())]
        extraction = {
            'method': 'continuous_material_coordinate_window_no_resampling',
            'requested_manufacturing_bounds_mm': [float(lower), float(upper)],
            'available_manufacturing_bounds_mm': [float(material.min()), float(material.max())],
            'selected_manufacturing_bounds_mm': bounds,
            'unavailable_requested_end_mm': [max(0., float(material.min()-lower)),
                                             max(0., float(upper-material.max()))],
            'boundary_sampling_remainder_mm': [bounds[0]-max(lower, float(material.min())),
                                               min(upper, float(material.max()))-bounds[1]],
            'input_points': len(axial), 'selected_points': int(inside.sum()),
            'selected_grid_shape': (np.ptp(ids, axis=0)+1).tolist(),
        }
        selected[name] = replace(platform, coordinates=platform.coordinates[inside],
                                 displacement=platform.displacement[inside],
                                 temporal_std=platform.temporal_std[inside], grid_ids=ids,
                                 metadata=dict(platform.metadata, extraction=extraction))
    return selected


def resolve_dic_geometry(cfg, reference):
    """Resolve ROI from fit data only, without scaling coordinates or material zones."""
    resolved = SimpleNamespace(**vars(cfg))
    source = getattr(cfg, 'DOMAIN_SOURCE', 'configured_geometry')
    if source not in ('configured_geometry', 'dic_reference_bounds'):
        raise ValueError('DOMAIN_SOURCE must be configured_geometry or dic_reference_bounds')
    if source == 'dic_reference_bounds':
        mode = cfg.REGISTRATION['mode']
        if mode not in ('assumed_center', 'specimen_marks', 'material_coordinates'):
            raise ValueError('DIC-bound ROI requires explicit material positioning or an assumed center')
        matrix = np.asarray(cfg.REGISTRATION['matrix'], dtype=float)
        if (matrix.shape != (2, 2) or not np.isfinite(matrix).all() or
                not np.allclose(matrix @ matrix.T, np.eye(2), atol=1e-10, rtol=1e-9)):
            raise ValueError('ROI direction transform must preserve lengths')
        xy = reference.coordinates @ matrix.T
        span = np.ptp(xy, axis=0)
        if not np.isfinite(span).all() or np.any(span <= 0):
            raise ValueError('DIC reference must define a finite 2D ROI')
        resolved.GEO_L, resolved.GEO_H = map(float, span)
        if getattr(cfg,'LOAD_SECTION_WIDTH_SOURCE',None)=='dic_reference_bounds':
            resolved.LOAD_SECTION_WIDTH=resolved.GEO_H
        if mode == 'assumed_center':
            resolved.REGISTRATION = dict(cfg.REGISTRATION, cloud_center_fem_mm=(span/2).tolist())
            resolved.REGION_BOUNDARIES_X = (np.asarray(cfg.REGION_BOUNDARIES_CENTERED_X, dtype=float)+span[0]/2).tolist()
            if getattr(cfg, 'CALIBRATION_COMPARISON_ENABLED', False):
                sign = cfg.MATERIAL_X_SIGN
                if sign not in (-1, 1):
                    raise ValueError('MATERIAL_X_SIGN must be +1 or -1')
                resolved.MANUFACTURING_X_SIGN = sign
                resolved.MANUFACTURING_X_OFFSET_MM = float(-sign*span[0]/2)
                resolved.MATERIAL_REGISTRATION = dict(method='assumed_roi_manufacturing_center_unit_scale',
                    manufacturing_x_fem_coefficient=sign,
                    manufacturing_x_offset_mm=resolved.MANUFACTURING_X_OFFSET_MM,
                    infill_order_along_fem_x=list(cfg.REGION_INFILL_PERCENT), length_scale_factor=1.,
                    direction_note=cfg.REGISTRATION['note'])
        elif mode == 'material_coordinates':
            spec = cfg.REGISTRATION
            sign = spec['material_x_sign']
            if sign not in (-1, 1) or not spec.get('shared_reference_confirmed'):
                raise ValueError('Explicit material coordinates require sign and shared-reference confirmation')
            material_offset = float(spec['manufacturing_anchor_mm'] +
                                    sign*(xy[:, 0].min()-spec['raw_axial_anchor_mm']))
            boundaries = np.asarray(cfg.REGION_BOUNDARIES_MANUFACTURING_X, dtype=float)
            if (not np.isfinite(boundaries).all() or np.any(np.diff(boundaries) <= 0) or
                    np.any(sign*np.diff(cfg.REGION_INFILL_PERCENT) <= 0)):
                raise ValueError('Material interfaces and group order must follow the configured direction')
            resolved.MANUFACTURING_X_SIGN = sign
            resolved.MANUFACTURING_X_OFFSET_MM = material_offset
            resolved.REGION_BOUNDARIES_X = np.sort((boundaries-material_offset)/sign).tolist()
            resolved.REGISTRATION = dict(spec, offset_mm=(-xy.min(axis=0)).tolist())
            resolved.MATERIAL_REGISTRATION = {
                'method': 'shared_reference_material_coordinates_unit_scale',
                'manufacturing_x_offset_mm': material_offset,
                'manufacturing_x_fem_coefficient': sign,
                'manufacturing_x_relation': f'manufacturing_x = {sign} * FEM_x + {material_offset:.12g} mm',
                'infill_order_along_fem_x': list(cfg.REGION_INFILL_PERCENT),
                'manufacturing_roi_x_mm': [material_offset, float(material_offset+sign*span[0])],
                'manufacturing_mark_x_mm': [-spec['specimen_length_mm']/2+spec['low_infill_mark_end_distance_mm'],
                                           spec['specimen_length_mm']/2-spec['high_infill_mark_end_distance_mm']],
                'raw_axial_anchor_mm': spec['raw_axial_anchor_mm'],
                'manufacturing_anchor_mm': spec['manufacturing_anchor_mm'],
                'anchor_prepared_metadata_sha256': spec['anchor_prepared_metadata_sha256'],
                'length_scale_factor': 1., 'direction_note': spec['note'],
                'transverse_location': 'internal DIC ROI bounds; no measured specimen edge registration',
            }
        else:
            spec = cfg.REGISTRATION
            if spec.get('mark_reference') != 'roi_axial_extrema':
                raise ValueError('specimen_marks requires the confirmed region ends at the two marks')
            if spec.get('length_scale_source') != 'independent_dic_calibration':
                raise ValueError('Resolve DIC length calibration first; mark alignment never rescales data')
            lengths = np.asarray([spec['specimen_length_mm'], spec['low_infill_mark_end_distance_mm'],
                                  spec['high_infill_mark_end_distance_mm']], dtype=float)
            if not np.isfinite(lengths).all() or np.any(lengths <= 0) or lengths[1:].sum() >= lengths[0]:
                raise ValueError('Mark end distances must be positive and leave a positive gap')
            low_mark = -lengths[0]/2+lengths[1]
            high_mark = lengths[0]/2-lengths[2]
            mark_center = (low_mark+high_mark)/2
            material_sign = spec.get('material_x_sign', 1)
            if material_sign not in (-1, 1):
                raise ValueError('material_x_sign must be +1 or -1')
            material_offset = float(mark_center-material_sign*span[0]/2)
            boundaries = np.asarray(cfg.REGION_BOUNDARIES_MANUFACTURING_X, dtype=float)
            if (not np.isfinite(boundaries).all() or np.any(np.diff(boundaries) <= 0) or
                    np.any(material_sign*np.diff(cfg.REGION_INFILL_PERCENT) <= 0)):
                raise ValueError('Manufacturing interfaces must increase; infill order must match material_x_sign')
            resolved.MANUFACTURING_X_SIGN = material_sign
            resolved.MANUFACTURING_X_OFFSET_MM = material_offset
            resolved.REGION_BOUNDARIES_X = np.sort((boundaries-material_offset)/material_sign).tolist()
            resolved.REGISTRATION = dict(spec, offset_mm=(-xy.min(axis=0)).tolist())
            mapped_bounds = [material_offset, float(material_offset+material_sign*span[0])]
            mark_order = [float(low_mark), float(high_mark)] if material_sign == 1 else [float(high_mark), float(low_mark)]
            resolved.MATERIAL_REGISTRATION = {
                'method': 'confirmed_marks_midpoint_unit_scale',
                'manufacturing_x_offset_mm': material_offset,
                'manufacturing_x_fem_coefficient': material_sign,
                'manufacturing_x_relation': f'manufacturing_x = {material_sign} * FEM_x + {material_offset:.12g} mm',
                'infill_order_along_fem_x': list(cfg.REGION_INFILL_PERCENT),
                'manufacturing_mark_x_mm': mark_order,
                'manufacturing_roi_x_mm': mapped_bounds,
                'nominal_mark_gap_mm': float(high_mark-low_mark),
                'dic_span_mm': float(span[0]),
                'dic_minus_nominal_mark_gap_mm': float(span[0]-(high_mark-low_mark)),
                'endpoint_discrepancy_mm': [value-mark for value, mark in zip(mapped_bounds, mark_order)],
                'length_scale_factor': 1.,
                'direction_note': spec['note'],
                'transverse_location': 'internal DIC ROI bounds; no measured specimen edge registration',
            }
    mesh_source = getattr(cfg, 'MESH_SOURCE', 'configured_grid')
    if mesh_source == 'dic_grid':
        matrix, offset, _ = registration_transform(reference.coordinates, resolved.REGISTRATION)
        if matrix is None:
            raise ValueError('DIC mesh requires an explicit coordinate transform')
        _, counts = dic_mesh_coordinates(reference, matrix, offset)
        resolved.NEL_X, resolved.NEL_Y = counts
    elif mesh_source == 'network_density':
        resolved.NEL_X, resolved.NEL_Y = MeshInfo.element_counts_from_density(
            resolved.GEO_L, resolved.GEO_H, **cfg.NETWORK_MESH)
    elif mesh_source != 'configured_grid':
        raise ValueError('MESH_SOURCE must be configured_grid, dic_grid or network_density')
    return resolved


def prepare_dic(cfg, output):
    """Stage 1: prepare experimental DIC displacement observations and metadata."""
    if not getattr(cfg, 'INPUTS_CONFIGURED', True):
        raise ValueError('DIC inputs are not configured; check config.py before running.')
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Choose a new preparation output: {output}')
    from .config_utils import configuration_fingerprint
    requested_fingerprint = configuration_fingerprint(cfg)
    if getattr(cfg, 'DATA_MODE', 'dic') != 'dic':
        raise ValueError('Only DATA_MODE="dic" is supported')
    platforms, records = {}, {}
    for name, item in cfg.PLATFORMS.items():
        platforms[name] = load_dic_platform(Path(item['folder']), *item['stages'],
                                            coordinate_state=cfg.DIC_COORDINATE_STATE,
                                            stage_files=item.get('stage_files'),
                                            reference_tolerance_mm=item.get('reference_tolerance_mm', 1e-5))
        records[name] = _force_record(cfg, name, item)
        if 'frame_force_pairing' in records[name]:
            pairs = records[name]['frame_force_pairing']
            sources = platforms[name].metadata['sources']
            expected = [(pair['original_stage'], pair['fullfield_sha256']) for pair in pairs]
            observed = [(source['stage'], source['sha256']) for source in sources]
            if expected != observed:
                raise ValueError(f'{name}: paired full-field files changed or do not match the original frame IDs')
    platforms = extract_material_window(platforms, cfg)
    shared = check_platform_reference(platforms)
    reference = platforms[cfg.FIT_CASES[0]]
    cfg = resolve_dic_geometry(cfg, reference)
    _validate(cfg)
    calibration_enabled=getattr(cfg,'CALIBRATION_COMPARISON_ENABLED',True)
    calibration = pd.DataFrame()
    if calibration_enabled:
        infill = list(cfg.REGION_INFILL_PERCENT)
        calibration = load_calibration(Path(cfg.CALIBRATION_CSV), cfg.CALIBRATION_METHOD,
                                       tuple(dict.fromkeys(infill)))
        calibration = calibration.set_index('infill_percent').loc[infill].reset_index()
    section_width = getattr(cfg, 'LOAD_SECTION_WIDTH', cfg.GEO_H)
    section_width_source = getattr(cfg, 'LOAD_SECTION_WIDTH_SOURCE', 'configured')
    for record in records.values():
        record.update(_roi_end_loading(cfg, record))
        record['load_section_width_source'] = section_width_source
        record['force_reference_note'] = getattr(cfg, 'FORCE_REFERENCE_NOTE', '')
    matrix, offset, verified = registration_transform(reference.coordinates, cfg.REGISTRATION)
    summary = {'workflow': 'dic_case_preparation', 'status': 'prepared', 'case_id': cfg.CASE_ID,
               'requested_configuration_sha256': requested_fingerprint,
               'coordinates_verified': verified, 'registration': cfg.REGISTRATION,
               'matrix': matrix, 'offset_mm': offset,
               'physical_model_mm': [cfg.GEO_L, cfg.GEO_H, cfg.THICKNESS],
               'domain_geometry': {'source': getattr(cfg, 'DOMAIN_SOURCE', 'configured_geometry'),
                                   'source_platform': cfg.FIT_CASES[0],
                                   'load_section_width_mm': section_width,
                                   'load_section_width_source': section_width_source,
                                   'lateral_boundary': getattr(cfg, 'INTERNAL_SIDE_BOUNDARY', 'physical_free_edges'),
                                   'material_position': (cfg.MATERIAL_REGISTRATION['method']
                                                         if hasattr(cfg, 'MATERIAL_REGISTRATION') else
                                                         'centered assumption' if not verified else 'registered')},
               'shared_mesh': {'nel_x': cfg.NEL_X, 'nel_y': cfg.NEL_Y,
                               'hx_mm': cfg.GEO_L/cfg.NEL_X, 'hy_mm': cfg.GEO_H/cfg.NEL_Y,
                                'source': getattr(cfg, 'MESH_SOURCE', 'configured_grid'),
                                'nodes': (cfg.NEL_X+1)*(cfg.NEL_Y+1),
                               'same_for_forward_and_inverse': True},
               'force_pairing': records, 'shared_reference': shared,
               'platforms': {name: p.metadata for name, p in platforms.items()},
               'calibration': calibration.to_dict(orient='records'),
               'calibration_source_sha256': file_sha256(Path(cfg.CALIBRATION_CSV)) if calibration_enabled else None,
               'calibration_comparison_enabled':calibration_enabled,
               'rigid_policy': 'FE has three gauge constraints; observed residual fits the same two translations and infinitesimal rotation',
               'primary_nu_prespecified': cfg.PRIMARY_NU,
               'objective_definition': '0.5*r.T@W_area@r + 0.5*gamma*integral(|grad(E)|^2); no modulus or noise normalization',
               'scope': 'registered comparison' if verified else 'center-aligned ROI registration'}
    summary['evaluation_scope'] = ('fit_and_held_out' if cfg.PREDICT_CASES else 'fit_only_no_independent_validation')
    if getattr(cfg, 'DATA_PROVENANCE', None) == 'synthetic_demo':
        summary['scope'] = 'synthetic example CSV; pipeline demonstration only'
        summary['physical_validation_status'] = 'synthetic; no physical experiment validation'
        summary['synthetic_observations'] = dict(representation='synthetic_example_csv',
            known_nu=cfg.PRIMARY_NU, noise_added=True, experimental_displacements_used=False)
    summary['force_reference'] = cfg.FORCE_REFERENCE
    summary['force_reference_note'] = cfg.FORCE_REFERENCE_NOTE
    for platform_metadata in summary['platforms'].values():
        platform_metadata['displacement_reference'] = cfg.DISPLACEMENT_REFERENCE
    component_weights = displacement_component_weights(cfg)
    summary['displacement_component_weights'] = dict(zip(('ux', 'uy'), component_weights.tolist()))
    if not np.array_equal(component_weights, [1., 1.]):
        summary['objective_definition'] = (
            f'0.5*sum(area_i*({component_weights[0]:g}*r_ux_i^2 + '
            f'{component_weights[1]:g}*r_uy_i^2)) + 0.5*gamma*integral(|grad(E)|^2); '
            'quadratic component coefficients; no modulus or noise normalization')
    if hasattr(cfg, 'MATERIAL_REGISTRATION'):
        summary['material_registration'] = cfg.MATERIAL_REGISTRATION
    if hasattr(cfg, 'FORCE_PAIRING_CSV') and any('force_N' not in i for i in cfg.PLATFORMS.values()):
        summary['force_source_sha256'] = file_sha256(Path(cfg.FORCE_PAIRING_CSV))
    arrays, rows = {}, []
    if getattr(cfg, 'MESH_SOURCE', 'configured_grid') == 'dic_grid':
        arrays['dic_mesh_coordinates'], _ = dic_mesh_coordinates(reference, matrix, offset)
    for name, platform in platforms.items():
        spacing = measured_grid_spacing(platform, matrix if matrix is not None else np.eye(2))
        row = {'case': name, 'dic_row_step_mm': spacing[0], 'dic_col_step_mm': spacing[1],
               'points': len(platform.coordinates), 'frame_count': platform.metadata['frame_count']}
        arrays[f'{name}_raw_reference_coordinates'] = platform.coordinates
        arrays[f'{name}_raw_mean_displacement'] = platform.displacement
        arrays[f'{name}_raw_grid_ids'] = platform.grid_ids
        if matrix is not None:
            xy, uv = platform.coordinates @ matrix.T+offset, platform.displacement @ matrix.T
            inside = dic_roi_mask(xy, cfg.GEO_L, cfg.GEO_H)
            if not inside.all() and cfg.OUTSIDE_POINT_POLICY == 'reject':
                raise ValueError(f'{name}: {(~inside).sum()} points outside physical ROI; check registration or explicitly configure cropping')
            if inside.sum() < 4 or np.any(np.ptp(xy[inside], axis=0) == 0):
                raise ValueError(f'{name}: insufficient 2D observation coverage')
            row.update(points_inside=int(inside.sum()), points_outside=int((~inside).sum()),
                       x_min_mm=float(xy[inside, 0].min()), x_max_mm=float(xy[inside, 0].max()),
                       y_min_mm=float(xy[inside, 1].min()), y_max_mm=float(xy[inside, 1].max()))
            arrays[f'{name}_coordinates'] = xy[inside]
            arrays[f'{name}_observed'] = uv[inside]
            arrays[f'{name}_point_area_mm2'] = np.full(inside.sum(), np.prod(spacing))
            arrays[f'{name}_grid_ids'] = platform.grid_ids[inside]
        rows.append(row)
    summary['coverage'] = rows
    if matrix is None:
        summary['status'] = 'needs_registration'
    save_run(output, cfg, summary, arrays)
    pd.DataFrame(rows).to_csv(output / 'input_audit.csv', index=False)
    plot_saved_stage(output)
    return summary


def load_prepared_observations(source):
    """Read frozen measurements without constructing a historical solver mesh."""
    source = Path(source)
    metadata = json.loads((source / 'run_metadata.json').read_text(encoding='utf-8'))
    if metadata['workflow'] != 'dic_case_preparation':
        raise ValueError('Expected stage 1 preparation directory')
    if metadata['status'] == 'needs_registration':
        raise ValueError('Preparation records pending registration; supply physical landmarks or an explicit conditional placement')
    if metadata['status']!='prepared':
        raise ValueError('Require a completed frozen DIC preparation')
    root = Path(__file__).resolve().parents[1]
    recorded = {path.replace('\\', '/'): digest for path, digest in metadata['source_sha256'].items()}
    changed=[]
    for name in MECHANICS_SOURCE_FILES:
        path=f'fgm_asm/{name}'
        if path not in recorded or file_sha256(root/path)!=recorded[path]: changed.append(path)
    cfg = SimpleNamespace(**metadata['configuration'], __file__=str(source/'configuration_snapshot.py')
                          if (source/'configuration_snapshot.py').exists() else None)
    arrays = {}
    with np.load(source/'fields.npz',allow_pickle=False) as fields:
        arrays = {key: fields[key].copy() for key in fields.files}
    provenance={'prepared_metadata_sha256':file_sha256(source/'run_metadata.json'),
        'prepared_fields_sha256':file_sha256(source/'fields.npz'),
        'changed_mechanics_sources':changed}
    return cfg,arrays,metadata,provenance


def load_prepared(source, *, component_weights_override=None):
    """Downstream solvers retain strict compatibility with frozen preparation."""
    cfg,arrays,metadata,provenance=load_prepared_observations(source)
    if provenance['changed_mechanics_sources']:
        raise ValueError('FE kernel changed since preparation; prepare a new case')
    cases=[]
    mesh = MeshInfo(cfg.GEO_L, cfg.GEO_H, cfg.NEL_X, cfg.NEL_Y,
                    nodal_coordinates=arrays.get('dic_mesh_coordinates'))
    if component_weights_override is not None:
        cfg.DISPLACEMENT_COMPONENT_WEIGHTS = component_weights_override
    component_weights = displacement_component_weights(cfg)
    for name in cfg.PLATFORMS:
        force_record = metadata['force_pairing'][name]
        measured_force = force_record['mean_corrected_force_N']
        model_force = _roi_end_loading(cfg, force_record)['model_end_force_N']
        case = make_observation_case(
            mesh, name, model_force, cfg.THICKNESS,
            arrays[f'{name}_coordinates'], arrays[f'{name}_observed'],
            point_weights=arrays[f'{name}_point_area_mm2'],
            metadata={'coordinates_verified': metadata['coordinates_verified'],
                      'registration': cfg.REGISTRATION, 'displacement_reference': cfg.DISPLACEMENT_REFERENCE,
                      'measured_force_N': measured_force, 'model_end_force_N': model_force,
                      'synthetic_observations': metadata.get('synthetic_observations'),
                      'displacement_component_weights': component_weights.tolist()})
        if not np.array_equal(component_weights, [1., 1.]):
            weights = case.observation.weight_vector * np.tile(component_weights, len(case.observation.x_meas))
            observation = replace(case.observation, weight_vector=weights, W=diags(weights, format='csr'))
            case = replace(case, observation=observation)
        cases.append(case)
    return cfg, mesh, cases, metadata, provenance


def _stage_summary(prepared, provenance, stage):
    summary = {key: prepared[key] for key in ('case_id', 'coordinates_verified', 'registration',
                                              'matrix', 'offset_mm', 'physical_model_mm', 'shared_mesh',
                                              'coverage', 'force_pairing', 'scope', 'primary_nu_prespecified',
                                              'objective_definition')}
    summary.update(provenance, workflow=stage, status='running')
    for key in ('evaluation_scope', 'force_reference', 'force_reference_note'):
        if key in prepared:
            summary[key] = prepared[key]
    if 'domain_geometry' in prepared:
        summary['domain_geometry'] = prepared['domain_geometry']
    if 'material_registration' in prepared:
        summary['material_registration'] = prepared['material_registration']
    if 'displacement_component_weights' in prepared:
        summary['displacement_component_weights'] = prepared['displacement_component_weights']
    if 'synthetic_observations' in prepared:
        summary['synthetic_observations'] = prepared['synthetic_observations']
    return summary


def forward_calibrated(prepared, output):
    """Stage 2: independent calibrated forward predictions on the shared mesh."""
    if Path(output).exists():
        raise FileExistsError('Choose a new forward output')
    cfg, mesh, cases, metadata, provenance = load_prepared(prepared)
    calibration = pd.DataFrame(metadata['calibration'])
    if calibration.empty:
        raise ValueError('Independent calibrated forward comparison requires confirmed material regions and calibration')
    field = partition_modulus(calibration.mean_E_MPa, cfg.REGION_BOUNDARIES_X)
    summary = _stage_summary(metadata, provenance, 'dic_calibrated_forward')
    save_run(output, cfg, summary)
    output = Path(output)
    metrics = []
    for nu in cfg.NU_VALUES:
        arrays = {'coordinates': mesh.coord, 'E_calibrated': field(mesh.X, mesh.Y)}
        for case in cases:
            u, _ = solve_forward(mesh, case.bc_info['tensile_end_force'], cfg.THICKNESS, nu, field)
            state = evaluate_observation(case, u)
            arrays[f'{case.name}_prediction'] = state['prediction']
            arrays[f'{case.name}_U'] = u
            metrics.append({'nu': nu, 'case': case.name, 'model': 'forward',
                            'role': 'fit' if case.name in cfg.FIT_CASES else 'prediction', **_metrics(state)})
        save_run(output/f'nu_{nu:.2f}', cfg, dict(summary, nu=nu, status='computed'), arrays)
    pd.DataFrame(metrics).to_csv(output/'comparison.csv', index=False)
    summary['status'] = 'computed'
    _update_summary(output, summary)
    plot_saved_stage(output, prepared)
    return summary


def resume_l_curve(prepared, output):
    """Retry abnormal line searches using only each point's remaining budget."""
    output = Path(output)
    summary = json.loads((output/'run_metadata.json').read_text(encoding='utf-8'))
    saved_weights = summary['configuration'].get('DISPLACEMENT_COMPONENT_WEIGHTS')
    cfg, mesh, cases, metadata, provenance = load_prepared(prepared, component_weights_override=saved_weights)
    expected_configuration = dict(metadata['configuration'])
    if saved_weights is not None:
        expected_configuration['DISPLACEMENT_COMPONENT_WEIGHTS'] = saved_weights
    for key in ('GAMMA_CANDIDATES', 'MAX_ITER', 'MAX_FUN', 'FTOL', 'GTOL'):
        expected_configuration[key] = summary['configuration'][key]
        setattr(cfg, key, summary['configuration'][key])
    if (summary['workflow'] != 'dic_case_inverse' or
            not summary['status'].startswith('l_curve_') or
            any(summary[key] != value for key, value in provenance.items()) or
            summary['configuration'] != expected_configuration):
        raise ValueError('Resume requires an unresolved scan with the same frozen preparation and settings')
    scan_path = output/'selection.csv'
    archive = output/'selection_before_recovery.csv'
    if archive.exists():
        if archive.read_bytes() != scan_path.read_bytes():
            raise FileExistsError('A recovery has already changed the scan; inspect it before another attempt')
    else:
        archive.write_bytes(scan_path.read_bytes())
    selection = pd.read_csv(scan_path).to_dict(orient='records')
    fit = [c for c in cases if c.name in cfg.FIT_CASES]
    for index, previous in enumerate(selection):
        previous = {key: value for key, value in previous.items()
                    if key not in ('curvature', 'eligible', 'selected', 'solution_directory')}
        if previous['converged'] or 'ABNORMAL' not in previous['stop_message'].upper():
            continue
        remaining_iter = cfg.MAX_ITER-int(previous['iterations'])
        remaining_fun = cfg.MAX_FUN-int(previous['evaluations'])
        if min(remaining_iter, remaining_fun) <= 0:
            continue
        gamma = previous['gamma']
        trial = output/'l_curve'/f'gamma_{gamma:g}'
        attempt = 1
        while (trial/f'recovery_{attempt}').exists():
            attempt += 1
        recovered = trial/f'recovery_{attempt}'
        with np.load(trial/'fields.npz') as saved:
            old_fields = {key: saved[key].copy() for key in saved.files}
        limited = SimpleNamespace(**vars(cfg))
        limited.MAX_ITER, limited.MAX_FUN = remaining_iter, remaining_fun
        print(f'Recover gamma={gamma:.12g}: remaining iterations={remaining_iter}, evaluations={remaining_fun}', flush=True)
        result = _optimize(limited, mesh, fit, gamma, cfg.PRIMARY_NU, old_fields['E_inverse'])
        result['n_iterations'] += int(previous['iterations'])
        result['n_evaluations'] += int(previous['evaluations'])
        for key in ('cost_history', 'cost_tar_history', 'cost_reg_history', 'gradient_norms'):
            result[key] = np.r_[old_fields[key], result[key][1:]]
        result['line_search_restarts'].insert(0, {
            'previous_message': previous['stop_message'], 'previous_iterations': previous['iterations'],
            'previous_evaluations': previous['evaluations'], 'remaining_iterations': remaining_iter,
            'remaining_evaluations': remaining_fun, 'restart_message': result['message']})
        solver = _solver_summary(result)
        record = dict(previous, converged=result['converged'], residual_norm=result['residual_norm'],
                      regularization_norm=result['regularization_norm'],
                      data_cost=.5*result['residual_norm']**2,
                      regularization_cost=.5*gamma*result['regularization_norm']**2,
                      iterations=result['n_iterations'], evaluations=result['n_evaluations'],
                      final_gradient_inf=solver['final_gradient_inf'],
                      gradient_tolerance_satisfied=solver['final_gradient_inf'] <= cfg.GTOL,
                      stop_message=result['message'], solution_directory=str(recovered.relative_to(output)))
        save_run(recovered, cfg, {'solver': solver, 'selection': record,
                 'previous_selection': previous, 'fit_cases': cfg.FIT_CASES, 'uses_prediction_cases': False},
                 {'E_inverse': result['E_final'], 'cost_history': result['cost_history'],
                  'cost_tar_history': result['cost_tar_history'], 'cost_reg_history': result['cost_reg_history'],
                  'gradient_norms': result['gradient_norms'], 'final_gradient': result['final_gradient']})
        selection[index] = record
    summary['scan_recovery'] = {
        'method': 'reset L-BFGS history only for abnormal line-search failures, within original total budget',
        'original_selection': str(archive.resolve()),
        'source_sha256': {str(path.relative_to(Path(__file__).resolve().parents[1])): file_sha256(path)
                          for path in (Path(__file__), Path(__file__).resolve().parents[1]/'script/dic2d_03_inverse.py')}}
    summary['status'] = 'running'
    _update_summary(output, summary)
    return _finish_dic_inverse(cfg, mesh, cases, metadata, summary, selection, prepared, output)


def inverse_dic(prepared, output, solver_configuration=None):
    """Stage 3: configured objective, fit-only L-curve, held-out prediction."""
    if Path(output).exists():
        raise FileExistsError('Choose a new inverse output')
    solver_weights = (displacement_component_weights(solver_configuration)
                      if solver_configuration is not None else None)
    cfg, mesh, cases, metadata, provenance = load_prepared(prepared, component_weights_override=solver_weights)
    if solver_configuration is not None:
        for key in ('GAMMA_CANDIDATES', 'MAX_ITER', 'MAX_FUN', 'FTOL', 'GTOL'):
            setattr(cfg, key, getattr(solver_configuration, key))
    gamma_values = np.asarray(cfg.GAMMA_CANDIDATES, dtype=float)
    if (gamma_values.ndim != 1 or len(gamma_values) < 5 or
            len(set(gamma_values)) != len(gamma_values) or not np.all(np.isfinite(gamma_values) & (gamma_values > 0))):
        raise ValueError('Require at least five distinct positive finite gamma candidates')
    calibration = pd.DataFrame(metadata['calibration'])
    fit = [c for c in cases if c.name in cfg.FIT_CASES]
    initial, initialization = homogeneous_dic_initial(mesh, fit, cfg.THICKNESS, cfg.PRIMARY_NU)
    summary = _stage_summary(metadata, provenance, 'dic_case_inverse')
    weights = displacement_component_weights(cfg)
    summary['displacement_component_weights'] = dict(zip(('ux', 'uy'), weights.tolist()))
    summary['objective_definition'] = (
        f'0.5*sum(area_i*({weights[0]:g}*r_ux_i^2 + {weights[1]:g}*r_uy_i^2)) + '
        '0.5*gamma*integral(|grad(E)|^2); no modulus or noise normalization')
    summary.update(gamma_selection_method='l_curve', l_curve_enabled=True, selected_gamma=None,
                   gamma_at_scan_boundary=None,
                   scan_initialization='fit-DIC homogeneous initialization, then decreasing-gamma converged continuation',
                   initialization=initialization,
                   final_initialization='selected L-curve field, identical for all nu')
    summary.update(scan_point_count=len(gamma_values), inverse_parameter_count=mesh.n_nod,
        frozen_input_configuration=metadata['configuration'],
        solver_settings_source='Current explicit solver configuration' if solver_configuration is not None else 'Frozen preparation',
        physical_settings_source='Frozen preparation; solver settings never replace data, geometry, force or nu')
    save_run(output, cfg, summary, {'scan_initial_E': initial})
    output = Path(output)
    selection = []
    initial_source = 'homogeneous_dic_fit'
    started = time.perf_counter()
    for scan_index, gamma in enumerate(sorted(cfg.GAMMA_CANDIDATES, reverse=True), start=1):
        print(f'L-curve {scan_index}/{len(cfg.GAMMA_CANDIDATES)}: gamma={gamma:.12g}', flush=True)
        point_started = time.perf_counter()
        result = _optimize(cfg, mesh, fit, gamma, cfg.PRIMARY_NU, initial)
        solver = _solver_summary(result)
        record = {'gamma': gamma, 'nu': cfg.PRIMARY_NU, 'converged': result['converged'],
                  'residual_norm': result['residual_norm'],
                  'regularization_norm': result['regularization_norm'],
                  'data_cost': .5*result['residual_norm']**2,
                  'regularization_cost': _regularization_cost(cfg, gamma, result['regularization_norm']),
                  'regularization_resolved': result.get('regularization_resolved', True),
                  'iterations': result['n_iterations'], 'evaluations': result['n_evaluations'],
                  'final_gradient_inf': solver['final_gradient_inf'],
                  'gradient_tolerance_satisfied': solver['final_gradient_inf'] <= cfg.GTOL,
                  'stop_message': result['message'], 'initial_source': initial_source,
                  'elapsed_seconds': time.perf_counter()-point_started}
        selection.append(record)
        save_run(output/'l_curve'/f'gamma_{gamma:g}', cfg,
                 {'solver': solver, 'selection': record, 'fit_cases': cfg.FIT_CASES,
                  'uses_prediction_cases': False, 'objective_definition': summary['objective_definition']},
                 {'E_inverse': result['E_final'], 'cost_history': result['cost_history'],
                  'cost_tar_history': result['cost_tar_history'], 'cost_reg_history': result['cost_reg_history'],
                  'gradient_norms': result['gradient_norms'], 'final_gradient': result['final_gradient']})
        pd.DataFrame(selection).to_csv(output / 'selection.csv', index=False)
        summary.update(scan_completed=scan_index, scan_elapsed_seconds=time.perf_counter()-started)
        _update_summary(output, summary)
        if result['converged']:
            initial, initial_source = result['E_final'].copy(), f'gamma_{gamma:g}'
        print(f"  stop={result['message']}; evaluations={result['n_evaluations']}; "
              f"rho={result['residual_norm']:.7g}; eta={result['regularization_norm']:.7g}", flush=True)
    return _finish_dic_inverse(cfg, mesh, cases, metadata, summary, selection, prepared, output)


def _finish_dic_inverse(cfg, mesh, cases, metadata, summary, selection, prepared, output):
    calibration = pd.DataFrame(metadata['calibration'])
    fit = [c for c in cases if c.name in cfg.FIT_CASES]
    scan = pd.DataFrame(selection)
    qualified = scan.converged & scan.get('regularization_resolved', True)
    corner = select_l_curve_corner(scan.gamma, scan.residual_norm, scan.regularization_norm, qualified)
    scan['curvature'] = corner['curvature']
    scan['eligible'] = corner['eligible']
    scan['selected'] = False
    if corner['optimal_index'] is not None:
        scan.loc[corner['optimal_index'], 'selected'] = True
    scan.to_csv(output/'selection.csv', index=False)
    summary.update(l_curve_status=corner['status'], l_curve_message=corner['message'])
    if corner['selected_gamma'] is None:
        summary['status'] = f'l_curve_{corner["status"]}'
        _update_summary(output, summary)
        plot_saved_stage(output, prepared)
        return summary
    gamma = corner['selected_gamma']
    summary['selected_gamma'] = gamma
    summary['gamma_at_scan_boundary'] = False
    directory = scan.loc[corner['optimal_index']].get('solution_directory')
    selected_directory = output/directory if isinstance(directory, str) else output/'l_curve'/f'gamma_{gamma:g}'
    with np.load(selected_directory/'fields.npz') as selected:
        initial = selected['E_inverse'].copy()
    all_metrics, all_regions, solvers = [], [], []
    for nu in cfg.NU_VALUES:
        destination = output / f'nu_{nu:.2f}'
        result = _optimize(cfg, mesh, fit, gamma, nu, initial.copy())
        fields = {'coordinates': mesh.coord, 'E_inverse': result['E_final'],
                  'cost_history': result['cost_history'], 'gradient_norms': result['gradient_norms'],
                  'cost_tar_history': result['cost_tar_history'], 'cost_reg_history': result['cost_reg_history'],
                  'final_gradient': result['final_gradient']}
        for case in cases:
            u, _ = solve_forward(mesh, case.bc_info['tensile_end_force'], cfg.THICKNESS, nu, result['E_final'])
            state = evaluate_observation(case, u)
            fields[f'{case.name}_prediction'] = state['prediction']
            fields[f'{case.name}_residual'] = state['residual']
            fields[f'{case.name}_U'] = u
            all_metrics.append({'nu': nu, 'case': case.name, 'model': 'inverse',
                                'role': 'fit' if case.name in cfg.FIT_CASES else 'prediction',
                                'converged': result['converged'], **_metrics(state)})
            fields[f'{case.name}_coordinates'] = np.column_stack([case.observation.x_meas, case.observation.y_meas])
            fields[f'{case.name}_observed'] = case.observation.u_measured
        regions = (_regional_comparison(mesh, result['E_final'], calibration, cfg.REGION_BOUNDARIES_X)
                   if not calibration.empty else pd.DataFrame(columns=[
                       'infill_percent','inverse_mean_E_MPa','inverse_spatial_sd_MPa','difference_percent']))
        regions.insert(0, 'nu', nu)
        all_regions.extend(regions.to_dict(orient='records'))
        solvers.append({'nu': nu, **_solver_summary(result),
                        'gradient_tolerance_satisfied': np.max(np.abs(result['final_gradient'])) <= cfg.GTOL})
        run_config = SimpleNamespace(**{k: v for k, v in vars(cfg).items() if k.isupper()},
                                     __file__=getattr(cfg, '__file__', None))
        run_config.NU, run_config.GAMMA = nu, gamma
        save_run(destination, run_config, dict(summary, solver=_solver_summary(result), nu=nu,
                                               inverse_parameter_count=mesh.n_nod), fields)
        regions.to_csv(destination / 'regional_modulus_comparison.csv', index=False)
        pd.DataFrame(all_metrics).to_csv(output / 'comparison.csv', index=False)
        (pd.DataFrame(all_regions) if all_regions else regions.iloc[:0]).to_csv(output / 'regional_comparison.csv', index=False)
    summary['solvers'] = solvers
    summary['status'] = ('computed' if all(r['converged'] for r in solvers) else 'inverse_not_converged')
    _update_summary(output, summary)
    plot_saved_stage(output, prepared)
    return summary


def plot_saved_stage(output, prepared=None):
    """Draw stage 1/2/3 from saved arrays without FE solves or optimization."""

    output = Path(output)
    summary = json.loads((output/'run_metadata.json').read_text(encoding='utf-8'))
    workflow = summary['workflow']
    if workflow == 'dic_case_preparation':
        with np.load(output/'fields.npz') as fields:
            for name in summary['configuration']['PLATFORMS']:
                if f'{name}_coordinates' not in fields:
                    continue
                measured = fields[f'{name}_observed']
                plot_displacement_clouds(
                    output/name, f'{name}_dic', fields[f'{name}_coordinates'], measured,
                    fields[f'{name}_grid_ids'] if f'{name}_grid_ids' in fields else None,
                    measured.mean(axis=0), f'{name}: Synthetic FE' if summary.get('synthetic_observations') else f'{name}: DIC',
                    figure_config=None,
                    affine_tolerance_mm=summary['platforms'][name].get('reference_coordinate_tolerance_mm', 1e-5))
        return summary
    if workflow not in ('dic_calibrated_forward', 'dic_case_inverse'):
        raise ValueError('Expected saved stage 1, 2 or 3 results')
    prepared = Path(prepared) if prepared is not None else output.parent/'prepared'
    saved_weights = summary['configuration'].get('DISPLACEMENT_COMPONENT_WEIGHTS') if workflow == 'dic_case_inverse' else None
    cfg, mesh, cases, metadata, provenance = load_prepared(prepared, component_weights_override=saved_weights)
    if any(summary.get(key) != value for key, value in provenance.items()):
        raise ValueError('Saved stage must refer to the SAME frozen preparation')
    if workflow == 'dic_case_inverse':
        plot_l_curve(output, pd.read_csv(output/'selection.csv'), cfg.REGULARIZATION_MODE)
        if summary['status'].startswith(('l_curve_', 'interrupted_')):
            return summary
    if summary['status'] not in ('computed', 'inverse_not_converged'):
        raise ValueError('Complete the numerical stage before requesting its plots')
    with np.load(prepared/'fields.npz') as fields:
        grid_ids = {case.name: fields[f'{case.name}_grid_ids'].copy() for case in cases
                    if f'{case.name}_grid_ids' in fields}
    calibration=pd.DataFrame(metadata['calibration'])
    reference = partition_modulus(calibration.mean_E_MPa, cfg.REGION_BOUNDARIES_X) if not calibration.empty else None
    bounds = (0., cfg.GEO_L, 0., cfg.GEO_H)
    model = 'forward' if workflow == 'dic_calibrated_forward' else 'inverse'
    reference_curves = None
    if model == 'inverse' and reference is not None and not calibration.infill_percent.is_unique:
        from .calibration_reference import calibration_overlay_settings, spatial_calibration_overlay
        _, _, reference_curves, audit = spatial_calibration_overlay(
            mesh.plot_x[0], calibration_overlay_settings(cfg), calibration=calibration,
            source_sha256=metadata['calibration_source_sha256'])
        pd.DataFrame(reference_curves).to_csv(output/'calibration_reference_curves.csv', index=False)
        (output/'calibration_reference_metadata.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    if model == 'forward':
        x, y = np.meshgrid((mesh.plot_x[0, :-1]+mesh.plot_x[0, 1:])/2,
                            (mesh.plot_y[:-1, 0]+mesh.plot_y[1:, 0])/2)
        options = figure_options()
        plot_grid_fields(output, 'calibrated_modulus', x, y,
                         [('E', reference(x, y), options['comparison_labels']['calibration'])],
                         options['colormaps']['value'],
                         title_prefix='', unit='MPa', bounds=bounds)
        if (hasattr(cfg, 'SPECIMEN_GEOMETRY') and
                set(calibration.infill_percent) == set(cfg.SPECIMEN_INFILL_PERCENT)):
            from .calibration_reference import calibration_overlay_settings, spatial_calibration_overlay
            settings = calibration_overlay_settings(cfg)
            groups, regions, curves, audit = spatial_calibration_overlay(mesh.plot_x[0], settings,
                calibration=calibration, source_sha256=metadata['calibration_source_sha256'])
            groups.to_csv(output/'calibration_groups.csv', index=False)
            regions.to_csv(output/'calibration_regions.csv', index=False)
            pd.DataFrame(curves).to_csv(output/'calibration_reference_curves.csv', index=False)
            (output/'calibration_reference_metadata.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    metrics = pd.read_csv(output/'comparison.csv')
    for nu in cfg.NU_VALUES:
        destination = output/f'nu_{nu:.2f}'
        with np.load(destination/'fields.npz') as fields:
            np.testing.assert_allclose(fields['coordinates'], mesh.coord, rtol=0, atol=0)
            if model == 'inverse':
                field = fields['E_inverse']
                if field.shape != (mesh.n_nod,) or not np.isfinite(field).all() or np.any(field <= 0):
                    raise ValueError('Saved inverse must contain one finite positive modulus per node')
            else:
                np.testing.assert_allclose(fields['E_calibrated'], reference(mesh.X, mesh.Y), rtol=0, atol=0)
            states = []
            for case in cases:
                prediction = fields[f'{case.name}_prediction']
                residual = case.observation.u_measured-prediction
                rms = np.sqrt(np.sum(case.observation.weight_vector*residual**2)/case.observation.weight_vector.sum())
                row = metrics[(metrics.nu == nu) & (metrics['case'] == case.name) & (metrics.model == model)]
                if len(row) != 1:
                    raise ValueError('Missing/duplicate saved stage metric')
                np.testing.assert_allclose(rms, row.rms_mm.iloc[0], atol=1e-12, rtol=1e-9)
                states.append({'prediction': prediction.copy(), 'weighted_rms': rms})
        tolerance = max(metadata['platforms'][case.name].get('reference_coordinate_tolerance_mm', 1e-5) for case in cases)
        save_dic_comparison(destination, cases, {model: states}, cfg.FIT_CASES, grid_ids, nu=nu,
                            plots=model == 'forward', affine_tolerance_mm=tolerance)
        if model == 'inverse':
            save_x_profile(destination, mesh, field, reference, plots=reference is not None,
                           reference_curves=reference_curves)
            if reference is not None:
                edges = np.r_[0., cfg.REGION_BOUNDARIES_X, mesh.geo_l]
                for case, state in zip(cases, states):
                    suffix = '' if len(cases) == 1 else '_'+case.name
                    plot_plane2d_reconstruction(
                        destination/('plane2d_reconstruction_fields'+suffix), mesh, case, field,
                        edges, calibration.mean_E_MPa.to_numpy(), state['prediction'],
                        grid_ids.get(case.name),
                        affine_tolerance_mm=metadata['platforms'][case.name].get(
                            'reference_coordinate_tolerance_mm', 1e-5))
    return summary


def compare_dic_results(prepared, forward, inverse, output, plots=True, plot_only=False, bar1d=None):
    """Stage 4: plot and compare saved results; no FE solve or optimization."""
    if Path(output).exists() and not plot_only:
        raise FileExistsError('Choose a new comparison output')
    if plot_only and not (Path(output)/'run_metadata.json').exists():
        raise ValueError('--plot-only requires existing stage 4 results')
    cfg, mesh, cases, metadata, provenance = load_prepared(prepared)
    forward, inverse, output = Path(forward), Path(inverse), Path(output)
    sources = []
    for directory, workflow in ((forward, 'dic_calibrated_forward'), (inverse, 'dic_case_inverse')):
        record = json.loads((directory/'run_metadata.json').read_text(encoding='utf-8'))
        if record['workflow'] != workflow or any(record[key] != value for key, value in provenance.items()):
            raise ValueError('Forward/inverse results must refer to the SAME frozen preparation')
        if record['status'] not in ('computed', 'inverse_not_converged'):
            raise ValueError(f'Incomplete upstream stage: {directory}')
        sources.append(record)
    if bar1d is None:
        raise ValueError('Specify the frozen 1D result directory explicitly with --bar1d')
    bar1d = Path(bar1d)
    bar_record = json.loads((bar1d/'run_metadata.json').read_text(encoding='utf-8'))
    if bar_record['workflow'] != 'bar1d_inverse' or any(bar_record[key] != value for key, value in provenance.items()):
        raise ValueError('The 1D comparison must use the same frozen DIC preparation')
    mode = bar_record.get('observation_sampling', {}).get('mode', 'fullpoint')
    if mode not in ('fullpoint', 'centerline'):
        raise ValueError('Unknown frozen 1D observation protocol')
    summary = _stage_summary(metadata, provenance, 'dic_case_comparison')
    summary.update(status=sources[1]['status'], selected_gamma=sources[1]['selected_gamma'],
                   common_axial_sampling=mode, displacement_curve_sampling='centerline',
                   modulus_profile_sampling='width_mean' if mode == 'fullpoint' else 'centerline',
                   native_plane2d_metrics='Full-cloud two-component protocol; separate from the centerline comparison.',
                   bar1d_directory=str(bar1d.resolve()),
                   prepared_directory=str(Path(prepared).resolve()),
                   gamma_at_scan_boundary=sources[1]['gamma_at_scan_boundary'], solvers=sources[1]['solvers'],
                   upstream_sources={str(p): file_sha256(p/'run_metadata.json') for p in (forward, inverse, bar1d)},
                   inverse_settings={key: sources[1]['configuration'][key]
                                     for key in ('FTOL', 'GTOL', 'MAX_ITER', 'MAX_FUN', 'GAMMA_CANDIDATES',
                                                 'REGULARIZATION_MODE')
                                     if key in sources[1]['configuration']},
                   gamma_selection_method=sources[1]['gamma_selection_method'],
                   l_curve_enabled=sources[1]['l_curve_enabled'],
                   scan_initialization=sources[1].get('scan_initialization', 'See saved inverse metadata'),
                   initialization=sources[1].get('initialization'),
                   inverse_directory=str(inverse.resolve()),
                   l_curve_status=sources[1]['l_curve_status'], l_curve_message=sources[1]['l_curve_message'])
    for key in ('scan_recovery', 'scan_completion', 'inverse_reuse'):
        if key in sources[1]:
            summary[key] = sources[1][key]
    metrics = pd.concat([pd.read_csv(forward/'comparison.csv'), pd.read_csv(inverse/'comparison.csv')], ignore_index=True)
    regions = pd.read_csv(inverse/'regional_comparison.csv')
    selection = pd.read_csv(inverse/'selection.csv')
    if plot_only:
        previous = json.loads((output/'run_metadata.json').read_text(encoding='utf-8'))
        if (previous['workflow'] != summary['workflow'] or
                any(previous.get(key) != value for key, value in provenance.items()) or
                sorted(previous['upstream_sources'].values()) != sorted(summary['upstream_sources'].values())):
            raise ValueError('Saved comparison must refer to the SAME frozen upstream results')
        for filename, frame in (('comparison.csv', metrics), ('regional_comparison.csv', regions),
                                ('selection.csv', selection)):
            pd.testing.assert_frame_equal(pd.read_csv(output/filename), frame, check_dtype=False)
    else:
        save_run(output, cfg, summary)
    reference = partition_modulus(pd.DataFrame(metadata['calibration']).mean_E_MPa, cfg.REGION_BOUNDARIES_X)
    with np.load(Path(prepared)/'fields.npz') as fields:
        grid_ids = {case.name: fields[f'{case.name}_grid_ids'].copy() for case in cases
                    if f'{case.name}_grid_ids' in fields}
    for nu in cfg.NU_VALUES:
        destination = output/f'nu_{nu:.2f}'
        with np.load(forward/f'nu_{nu:.2f}'/'fields.npz') as base, np.load(inverse/f'nu_{nu:.2f}'/'fields.npz') as reconstructed:
            np.testing.assert_allclose(base['coordinates'], reconstructed['coordinates'], atol=0, rtol=0)
            states = [[], []]
            for case in cases:
                for values, collection, label in ((base, states[0], 'forward'), (reconstructed, states[1], 'inverse')):
                    prediction = values[f'{case.name}_prediction'].copy()
                    residual = case.observation.u_measured-prediction
                    rms = np.sqrt(np.sum(case.observation.weight_vector*residual**2)/case.observation.weight_vector.sum())
                    recorded = metrics[(metrics.nu == nu) & (metrics['case'] == case.name) & (metrics.model == label)]
                    if len(recorded) != 1:
                        raise ValueError('Missing/duplicate upstream displacement metric')
                    np.testing.assert_allclose(rms, recorded.rms_mm.iloc[0], atol=1e-12)
                    collection.append({'name': case.name, 'prediction': prediction, 'weighted_rms': rms})
            field = reconstructed['E_inverse'].copy()
            nodal_displacements = {case.name: reconstructed[f'{case.name}_U'].copy() for case in cases}
        if not plot_only:
            save_run(destination, cfg, dict(summary, nu=nu), {'coordinates': mesh.coord, 'E_inverse': field})
        if plots:
            from .calibration_reference import calibration_overlay_settings, spatial_calibration_overlay
            from .results_io import plot_experimental_publication
            _, material_regions, curves, reference_audit = spatial_calibration_overlay(mesh.plot_x[0], calibration_overlay_settings(cfg),
                calibration=pd.DataFrame(metadata['calibration']), source_sha256=metadata['calibration_source_sha256'])
            plot_experimental_publication(output, mesh, cases, field,
                dict(regions=material_regions, curves=pd.DataFrame(curves), metadata=reference_audit), bar1d,
                {state['name']: state['prediction'] for state in states[1]}, grid_ids,
                source_files=[Path(prepared)/'run_metadata.json', Path(prepared)/'fields.npz',
                              forward/'run_metadata.json', inverse/'run_metadata.json',
                              inverse/f'nu_{nu:.2f}'/'fields.npz'], nodal_displacements=nodal_displacements,
                dic_affine_tolerances={name: platform.get('reference_coordinate_tolerance_mm', 1e-5)
                                       for name, platform in metadata['platforms'].items()})
    if not plot_only:
        metrics.to_csv(output/'comparison.csv', index=False)
        regions.to_csv(output/'regional_comparison.csv', index=False)
        selection.to_csv(output/'selection.csv', index=False)
        pd.DataFrame(summary['coverage']).to_csv(output/'input_audit.csv', index=False)
    return summary


def _update_summary(output, summary):
    from .run_layout import json_value

    path = output / 'run_metadata.json'
    metadata = json.loads(path.read_text(encoding='utf-8'))
    metadata.update(json_value(summary))
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def predict_dic_network(cfg, prepared, checkpoint, output, *, plots=True):
    """Predict experimental modulus from frozen measurements; never refit calibration."""
    import sys
    import torch
    from igfe_unet.model.test import load_prediction_model, _network_predictions, _adjoint
    from igfe_unet.utils.utils_data import prepare_dic_input
    from igfe_unet.utils.utils_training import apparent_modulus_MPa
    from igfe_unet.architectures.losses import nodal_weights
    from fgm_asm.observation import build_observation_operator
    from .dic_preprocessing import dic_relative_error_scale, relative_displacement_errors, plot_network_dic_prediction
    from .run_layout import json_value

    settings=dict(cfg.NETWORK_EXPERIMENT)
    if settings['adjoint'] and settings['matched_adjoint']:
        raise ValueError('Choose saved adjoint or matched-grid adjoint, not both')
    if settings['matched_adjoint']:
        gamma=settings['adjoint_gamma']
        if gamma is None or not np.isfinite(gamma) or gamma<0 or not settings['adjoint_gamma_source'].strip():
            raise ValueError('Matched adjoint requires explicit gamma and validation/source note')
        if not settings['forward_check']: raise ValueError('Matched adjoint comparison requires forward_check')
    if not isinstance(settings['warmup'],int) or settings['warmup']<0:
        raise ValueError('warmup must be a nonnegative integer')
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise FileExistsError(f'Refusing to overwrite prediction: {output}')
    output.mkdir(parents=True,exist_ok=True)
    record=dict(workflow='dic_network_prediction',status='running',prepared=str(Path(prepared).resolve()),
        checkpoint=str(Path(checkpoint).resolve()),settings=settings,command=sys.argv,
        environment=dict(torch=str(torch.__version__)),files={})
    record=save_run(output,cfg,record,allow_empty=True)
    record['run_id']=output.name
    def save_record():
        (output/'run_metadata.json').write_text(json.dumps(json_value(record),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    save_record();start=time.perf_counter()
    try:
        frozen,fields,metadata,provenance=load_prepared_observations(prepared)
        observation=settings['observation']
        if observation not in frozen.PLATFORMS: raise ValueError('Requested observation does not exist in frozen preparation')
        force_record=dict(metadata['force_pairing'][observation])
        force_record.update(_roi_end_loading(frozen, force_record))
        force=force_record['model_end_force_N']
        conditions=np.array([frozen.GEO_L,frozen.GEO_H,force])
        nu=metadata['primary_nu_prespecified']
        model,saved=load_prediction_model(checkpoint,device=cfg.NETWORK_TRAIN['device'],
            dtype=cfg.NETWORK_DATA['tensor_dtype'],training_manifest=settings['training_manifest'],require_protocol=True)
        model_name=saved['model_name']
        model_label=cfg.NETWORK_COMPARISON_STYLES[model_name]['label']
        if model_name == 'MSE':
            styles=getattr(cfg,'NETWORK_SCALING_NOISE_PLOT_STYLES',{})
            model_label=styles.get(Path(checkpoint).resolve().parent.name,{}).get('label',model_label)
        protocol=saved['prediction_protocol'];normalization=saved['normalization']
        record.update(model_name=model_name,model_label=model_label,checkpoint_sha256=file_sha256(checkpoint),
            case_id=metadata['case_id'],dataset_id=metadata.get('dataset_id',metadata['case_id']),run_id=output.name,
            checkpoint_epoch=saved['epoch'],
            dataset_manifest_sha256=saved['dataset_manifest_sha256'],normalization=normalization,
            prediction_protocol=protocol,protocol_source=saved['protocol_source'],device=str(next(model.parameters()).device),
            **provenance,force_record=force_record,registration=metadata['registration'],
            displacement_reference=getattr(frozen,'DISPLACEMENT_REFERENCE',None),
            calibration_source_sha256=metadata.get('calibration_source_sha256'),
            domain_geometry=metadata.get('domain_geometry'),material_registration=metadata.get('material_registration'),
            coordinates_verified=metadata['coordinates_verified'],physical_model_mm=metadata['physical_model_mm'],
            scope='Experimental fit and independent material-reference comparison; no pointwise modulus truth',
            displacement_observation_field='displacement_gauged',
            residual_definition='Fixed corner-aligned DIC minus forward displacement, in mm; relative displacement errors use the RMS of the fixed DIC observations',
            material_difference_definition='Differences from calibrated group means are independent reference differences, not pointwise truth errors',
            timing_scope='Separate setup, interpolation/gauge/normalization, synchronized network forward and FE checks. online_seconds excludes initial loading, warmup, independent-reference summaries, adjoint comparison, disk writes and plots; it is not complete experimental throughput.')
        if settings['training_manifest'] is not None:
            record['training_manifest']=str(Path(settings['training_manifest']).resolve())
        record['setup_seconds']=time.perf_counter()-start
        prep_start=time.perf_counter()
        inputs,preparation=prepare_dic_input(fields[f'{observation}_coordinates'],fields[f'{observation}_observed'],
            fields.get(f'{observation}_grid_ids'),conditions,frozen.THICKNESS,nu,normalization,protocol,
            affine_tolerance_mm=metadata['platforms'][observation].get('reference_coordinate_tolerance_mm', 1e-5))
        record['preparation']=preparation;record['preparation_seconds']=time.perf_counter()-prep_start
        ny,nx=preparation['shape'];mesh=MeshInfo(conditions[0],conditions[1],nx-1,ny-1)
        observed=inputs['displacement_gauged']
        observed_components=observed.reshape(ny,nx,2).transpose(2,0,1)
        transfer_start=time.perf_counter();device=next(model.parameters()).device;dtype=next(model.parameters()).dtype
        tensor = torch.as_tensor(inputs['input'], device=device, dtype=dtype)
        scale_mode = saved['settings'].get('modulus_scale', 'global')
        scale = normalization['modulus_MPa']
        if scale_mode == 'apparent':
            scale = apparent_modulus_MPa(torch.as_tensor(observed_components[None]), torch.as_tensor(conditions[None]),
                                         frozen.THICKNESS, saved['settings']['min_axial_strain']).item()
            if not np.isfinite(scale):
                raise ValueError('DIC axial strain is invalid or below the checkpoint min_axial_strain')
        record.update(modulus_scale=scale_mode, modulus_scale_MPa=scale)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        record['input_transfer_seconds'] = time.perf_counter() - transfer_start
        with torch.inference_mode():
            prediction, times, states = _network_predictions(model, tensor, settings['warmup'])
            if states[0]['status']!='completed': raise FloatingPointError(states[0]['optimizer_message'])
            prediction=prediction.double()*scale
            if not torch.isfinite(prediction).all() or not (prediction>0).all(): raise FloatingPointError('Invalid predicted modulus')
            transfer_start=time.perf_counter();E=prediction[0,0].cpu().numpy()
            record['result_transfer_seconds']=time.perf_counter()-transfer_start
        record['prediction_seconds']=times[0]/1000
        values=dict(E_pred=E);methods={model_name:E};metrics=[]
        calibration=pd.DataFrame(metadata['calibration'])
        if not calibration.empty:
            reference=partition_modulus(calibration.mean_E_MPa,frozen.REGION_BOUNDARIES_X)
            values['E_reference']=reference(mesh.X,mesh.Y).reshape(ny,nx)
        adjoint_start=time.perf_counter()
        if settings['adjoint']:
            adjoint=Path(settings['adjoint']).resolve()
            adj_meta=json.loads((adjoint/'run_metadata.json').read_text(encoding='utf-8'))
            for key in ('prepared_metadata_sha256','prepared_fields_sha256'):
                if adj_meta[key]!=provenance[key]: raise ValueError('Saved adjoint belongs to different frozen DIC inputs')
            if not np.isclose(adj_meta['primary_nu_prespecified'],nu): raise ValueError('Saved adjoint Poisson ratio differs')
            adj_fields=adjoint/f'nu_{nu:.2f}'/'fields.npz'
            with np.load(adj_fields,allow_pickle=False) as z:
                old=adj_meta['shared_mesh']
                old_mesh=MeshInfo(conditions[0],conditions[1],old['nel_x'],old['nel_y'])
                if not np.allclose(z['coordinates'],old_mesh.coord,rtol=0,atol=1e-7):
                    raise ValueError('Saved adjoint projection requires its recorded uniform physical mesh')
                operator=build_observation_operator(old_mesh,mesh.X,mesh.Y)
                packed=np.repeat(z['E_inverse'][:,None],2,axis=1).ravel()
                methods['A']=(operator@packed).reshape(-1,2)[:,0].reshape(ny,nx)
            record['adjoint']=dict(source=str(adjoint),metadata_sha256=file_sha256(adjoint/'run_metadata.json'),
                fields_sha256=file_sha256(adj_fields),protocol='Saved full-cloud reconstruction, resampled to the common network grid; not a matched-observation method comparison',
                new_forward_evaluation='Current FE kernel and common grid; historical forward fields are not reused',
                historical_status=adj_meta['status'],
                historical_solver=[s for s in adj_meta.get('solvers',[]) if np.isclose(s['nu'],nu)])
        elif settings['matched_adjoint']:
            field,ms,state=_adjoint(observed_components,conditions,frozen.THICKNESS,nu,
                                   normalization['modulus_MPa'],settings,name=observation,
                                   remove_rigid_body=False)
            methods['A']=field
            record['adjoint']=dict(protocol='Direct nodal residual against fixed corner-aligned DIC observations',
                                   observation_field='displacement_gauged',
                                   prediction_seconds=ms/1000,**state)
        record['adjoint_preparation_or_solve_seconds']=time.perf_counter()-adjoint_start
        if 'A' in methods: values['E_adjoint']=methods['A']
        check_start=time.perf_counter();check_setup=0.;forward_times={}
        if settings['forward_check']:
            weights=nodal_weights((ny,nx),device='cpu',dtype=torch.float64).numpy().ravel()*conditions[0]*conditions[1]
            case=make_observation_case(mesh,observation,force,frozen.THICKNESS,mesh.coord,
                observed,point_weights=weights,remove_rigid_body=False)
            scale=dic_relative_error_scale(case);values['displacement_error_scale_mm']=scale
            check_setup=time.perf_counter()-check_start
            for name,field in methods.items():
                method_start=time.perf_counter()
                U,_=solve_forward(mesh,force,frozen.THICKNESS,nu,field.ravel())
                state=evaluate_observation(case,U);suffix='pred' if name==model_name else 'adjoint'
                values[f'displacement_{suffix}']=U.reshape(-1,2)
                values[f'displacement_{suffix}_aligned']=state['prediction'].reshape(-1,2)
                values[f'displacement_{suffix}_residual']=state['residual'].reshape(-1,2)
                metrics.append(dict(method=name,**relative_displacement_errors(case,state['prediction'])))
                forward_times[name]=time.perf_counter()-method_start
        record['forward_check_seconds']=check_setup+forward_times.get(model_name,0.)
        record['comparison_forward_check_seconds']=forward_times.get('A',0.)
        if not calibration.empty:
            regional=[]
            for name,field in methods.items():
                table=_regional_comparison(mesh,field.ravel(),calibration,frozen.REGION_BOUNDARIES_X)
                table.insert(0,'method',name);regional.append(table)
            pd.concat(regional,ignore_index=True).to_csv(output/'regional_reference_comparison.csv',index=False)
        record['metrics']=[{k:float(v) if isinstance(v,(float,np.floating)) and np.isfinite(v) else None if isinstance(v,(float,np.floating)) else v for k,v in row.items()} for row in metrics]
        record['methods']=list(methods)
        record['warnings']=list(preparation['warnings'])
        if frozen.GEO_H < force_record['load_section_width_mm']-1e-7:
            record['warnings'].append('Internal ROI uses free sides and the specimen mean axial traction; actual cut tractions are unmeasured')
        if E.min()<protocol['training_ranges']['modulus_MPa'][0] or E.max()>protocol['training_ranges']['modulus_MPa'][1]:
            record['warnings'].append('Predicted modulus extends outside declared training material bounds; values are not clipped')
        np.savez_compressed(output/'input.npz',**inputs)
        np.savez_compressed(output/'prediction.npz',**values)
        for p in output.iterdir():
            if p.is_file() and p.name!='run_metadata.json': record['files'][p.name]=file_sha256(p)
        record['online_seconds']=sum(record[k] for k in ['preparation_seconds','input_transfer_seconds','prediction_seconds','result_transfer_seconds','forward_check_seconds'])
        record.update(status='predicted',elapsed_seconds=time.perf_counter()-start);save_record()
        if plots:
            try: plot_network_dic_prediction(output,cfg)
            except Exception:
                record['status']='plot_failed';raise
        record.update(status='completed',plots_completed=bool(plots),elapsed_seconds=time.perf_counter()-start);save_record()
    except Exception as exc:
        if record['status']!='plot_failed':record['status']='failed'
        record.update(error=f'{type(exc).__name__}: {exc}',elapsed_seconds=time.perf_counter()-start);save_record();raise
    return record
