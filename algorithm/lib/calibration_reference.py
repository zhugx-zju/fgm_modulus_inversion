"""Independent piecewise material references for post-processing."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .experiment_data import load_calibration, file_sha256
from .material_regions import spatial_calibration_regions


def configure_calibration_reference(configuration, source):
    """Attach one explicitly selected calibration run; never pick the newest run."""
    path = Path(source).resolve()
    if path.is_dir():
        path = path/'group_summary.csv'
    cfg = SimpleNamespace(**vars(configuration))
    groups = tuple(cfg.SPECIMEN_INFILL_PERCENT)
    load_calibration(path, cfg.CALIBRATION_METHOD, groups)
    sign = cfg.MATERIAL_X_SIGN
    if sign not in (-1, 1):
        raise ValueError('MATERIAL_X_SIGN must be +1 or -1')
    if cfg.REGISTRATION['mode'] != 'assumed_center':
        raise ValueError('Configure calibrated regions explicitly for measured material registration')
    cfg.CALIBRATION_CSV = path
    cfg.CALIBRATION_COMPARISON_ENABLED = True
    cfg.REGION_INFILL_PERCENT = groups if sign == 1 else groups[::-1]
    cfg.REGION_BOUNDARIES_CENTERED_X = sorted(sign*np.asarray(cfg.REGION_BOUNDARIES_MANUFACTURING_X, dtype=float))
    return cfg


def calibration_overlay_settings(configuration):
    """Spatial reference settings shared by forward plots and post-hoc inverses."""
    cfg = configuration
    half = cfg.SPECIMEN_GEOMETRY['parallel_length']/2
    settings = dict(csv=cfg.CALIBRATION_CSV, method=cfg.CALIBRATION_METHOD,
        infill_percent=cfg.SPECIMEN_INFILL_PERCENT, trend_method=cfg.CALIBRATION_TREND_METHOD,
        manufacturing_edges_mm=[-half, *cfg.REGION_BOUNDARIES_MANUFACTURING_X, half],
        registration=dict(mode='roi_center_assumed', material_x_sign=cfg.MATERIAL_X_SIGN,
                          note=cfg.REGISTRATION['note']))
    axial_infill = tuple(getattr(cfg, 'REGION_INFILL_PERCENT', ()))
    if len(set(axial_infill)) < len(axial_infill):
        settings.update(infill_percent=axial_infill,
                        manufacturing_edges_mm=[-half, *cfg.REGION_BOUNDARIES_CENTERED_X, half])
        settings['registration']['material_x_sign'] = 1
    return settings


def calibration_trend(calibration, infill, method='natural_cubic'):
    """Interpolate E against infill within measured support, without extrapolation."""
    from scipy.interpolate import CubicSpline
    groups = calibration.sort_values('infill_percent')
    density = groups.infill_percent.to_numpy(float)
    modulus = groups.mean_E_MPa.to_numpy(float)
    target = np.asarray(infill, dtype=float)
    if (len(density) < 2 or np.any(np.diff(density) <= 0) or
            not np.isfinite(density).all() or not np.isfinite(modulus).all() or np.any(modulus <= 0)):
        raise ValueError('Continuous reference requires at least two distinct finite calibration groups')
    if method != 'natural_cubic':
        raise ValueError('CALIBRATION_TREND_METHOD must be natural_cubic')
    if not np.isfinite(target).all() or np.any((target < density[0]) | (target > density[-1])):
        raise ValueError('Continuous reference requested outside measured infill support')
    values = CubicSpline(density, modulus, bc_type='natural', extrapolate=False)(target)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Continuous reference is nonpositive within the requested support')
    return values


def spatial_calibration_overlay(x, settings, *, calibration=None, source_sha256=None):
    from scipy.interpolate import CubicSpline

    x = np.asarray(x, dtype=float)
    path = Path(settings['csv'])
    infill_order = list(settings['infill_percent'])
    if calibration is None:
        calibration = load_calibration(path, settings['method'], tuple(dict.fromkeys(infill_order)))
        source_sha256 = file_sha256(path)
    else:
        if not source_sha256:
            raise ValueError('Frozen calibration requires its recorded source SHA256')
    by_infill = calibration.drop_duplicates().set_index('infill_percent')
    if not by_infill.index.is_unique:
        raise ValueError('A fill rate has inconsistent frozen calibration records')
    calibration = by_infill.loc[infill_order].reset_index()
    regions, registration = spatial_calibration_regions(x, calibration,
        settings['manufacturing_edges_mm'], settings['registration'])
    dense = np.linspace(x[0], x[-1], 1601)
    group = np.searchsorted(regions.x_right_mm.to_numpy(), dense, side='right').clip(0, len(regions)-1)
    step = regions.calibration_E_MPa.to_numpy()[group]
    material = registration['material_x_sign']*dense + registration['manufacturing_offset_mm']
    if settings.get('trend_method', 'natural_cubic') is None:
        return calibration, regions, dict(x_mm=dense, manufacturing_x_mm=material, calibration_step_E_MPa=step,
            reference_infill_percent=regions.infill_percent.to_numpy()[group]), dict(
                calibration_source=str(path.resolve()), calibration_source_sha256=source_sha256,
                registration=registration, calibration_used_in_inversion=False,
                reference_type='layered_calibration', spatial_infill_percent=infill_order)
    edges = np.asarray(settings['manufacturing_edges_mm'], dtype=float)
    knots = (edges[:-1]+edges[1:])/2
    knots[[0, -1]] = registration['manufacturing_roi_mm']
    infill = calibration.infill_percent.to_numpy(float)
    if np.any(np.diff(knots) <= 0):
        raise ValueError('Continuous reference requires all interior layer centers inside the DIC interval')
    mapping = CubicSpline(knots, infill, bc_type='clamped', extrapolate=False)
    critical = mapping.derivative(2).roots(extrapolate=False)
    tolerance = 64*np.finfo(float).eps*max(1., float(np.max(np.abs(infill))))
    min_slope, min_directed_slope = np.inf, np.inf
    for left, right, direction in zip(knots[:-1], knots[1:], np.sign(np.diff(infill))):
        probes = np.r_[left, critical[(critical > left) & (critical < right)], right]
        slopes = mapping(probes, 1)
        min_slope = min(min_slope, float(slopes.min()))
        directed_slopes = direction*slopes if direction else -np.abs(slopes)
        min_directed_slope = min(min_directed_slope, float(directed_slopes.min()))
    if min_directed_slope < -tolerance:
        raise ValueError('Clamped spatial infill reference overshoots or reverses between layer centers')
    lower, upper = float(infill.min()), float(infill.max())
    material_infill = mapping(material)
    if np.any((material_infill < lower-tolerance) | (material_infill > upper+tolerance)):
        raise ValueError('Clamped spatial reference exceeds measured infill support')
    material_infill = np.clip(material_infill, lower, upper)
    trend_method = settings.get('trend_method', 'natural_cubic')
    trend = calibration_trend(calibration.drop_duplicates('infill_percent'), material_infill, trend_method)
    metadata = dict(calibration_source=str(path.resolve()), calibration_source_sha256=source_sha256,
        registration=registration, calibration_used_in_inversion=False,
        trend_method=trend_method, trend_infill_support_percent=[lower, upper],
        trend_spatial_mapping='C2 clamped cubic infill interpolation: outer groups at DIC display endpoints; interior groups at manufacturing layer centers; zero endpoint slopes.',
        trend_position_assumption='The two outer layer states are assigned to the DIC display endpoints for the continuous reference only.',
        trend_knots_manufacturing_x_mm=knots.tolist(),
        trend_knots_dic_x_mm=((knots-registration['manufacturing_offset_mm'])/registration['material_x_sign']).tolist(),
        trend_knots_infill_percent=infill.tolist(),
        trend_knots_E_MPa=calibration.mean_E_MPa.to_numpy(float).tolist(),
        trend_endpoint_infill_slopes_per_mm=mapping(knots[[0, -1]], 1).tolist(),
        trend_minimum_infill_slope_per_mm=min_slope,
        trend_minimum_directional_infill_slope_per_mm=min_directed_slope,
        interpretation='Independent group reference; spatial placement follows the recorded registration assumptions.')
    return calibration, regions, dict(x_mm=dense, manufacturing_x_mm=material,
        calibration_step_E_MPa=step, reference_infill_percent=material_infill,
        calibration_trend_E_MPa=trend), metadata
