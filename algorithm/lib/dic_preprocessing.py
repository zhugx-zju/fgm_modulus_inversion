"""DIC lattice reconstruction and original post_DIC cloud plots."""

from __future__ import annotations
from pathlib import Path, PureWindowsPath

import matplotlib.pyplot as plt
import numpy as np
from .results_io import publication_style, save_figure, style_axis, figure_options, field_colorbar

RELATIVE_ERROR_DESCRIPTION = (
    'Absolute relative error |e_c| = 100 * |u_model,c - u_DIC,c| / s_c (%); '
    'signed residuals e_c are retained in the per-point CSV. '
    's_c = ||u_DIC,c||_W / sqrt(sum(w)) after removing rigid translation and infinitesimal rotation. '
    'Global relative displacement error eps_c = 100 * ||u_model,c - u_DIC,c||_W / ||u_DIC,c||_W. '
    'The denominator depends only on DIC measurements and is shared across all models.'
)


def _extensometer_case(folder, offset, settings, *, has_extensometer, span_export, dic_point_only=False):
    from .experiment_data import file_sha256
    from .io_utils import read_dic_csv
    from .tensile_calibration import read_blocks

    paths = [folder / name for name in ('force.xlsb', 'disp.csv', span_export)]
    fingerprints = {str(path): file_sha256(path) for path in paths}
    block, = read_blocks(paths[0], require_extension=has_extensometer)
    time, force, crosshead, extensometer = block.T
    trace = np.loadtxt(paths[1], delimiter=',', skiprows=1, encoding='latin-1', ndmin=2)
    if (trace.shape[1] != 3 or not np.isfinite(trace).all()
            or not np.array_equal(trace[:, 0], np.arange(len(trace)))):
        raise ValueError(f'{paths[1]}: expected consecutive stages and two finite DY columns')
    needed_channels = block if has_extensometer else block[:, :3]
    if not np.isfinite(needed_channels).all() or np.any(np.diff(time) <= 0):
        raise ValueError(f'{paths[0]}: machine channels must be finite with increasing times')
    frame = read_dic_csv(paths[2])
    reference_y = frame.Y - frame.DY
    row_means = reference_y.groupby(frame.grid_row).mean()
    dic_gauge = abs(float(row_means.iloc[0] - row_means.iloc[-1]))
    ext_gauge = settings['gauge_mm'] if has_extensometer else None
    if not np.isfinite(dic_gauge) or dic_gauge <= 0:
        raise ValueError(f'{paths[2]}: expected a positive DIC subspan')
    if ext_gauge is not None and dic_gauge >= ext_gauge:
        raise ValueError(f'{paths[2]}: expected a DIC subspan shorter than {ext_gauge:g} mm')

    dic_time = trace[:, 0] / settings['fps'] + offset
    origin, end = time[0], min(time[-1], dic_time[-1])
    if dic_time[0] > origin or end <= origin:
        raise ValueError(f'{folder}: incomplete machine/DIC overlap')

    channels = {}
    dic_signal = trace[:, 1] if dic_point_only else trace[:, 1] - trace[:, 2]
    signals = [('Crosshead', time, crosshead, None),
               ('DIC', dic_time, dic_signal, dic_gauge)]
    if has_extensometer:
        signals.append(('Extensometer', time, extensometer, ext_gauge))
    for name, sample_time, signal, gauge in signals:
        displacement_um = 1000 * (signal - np.interp(origin, sample_time, signal))
        interior = sample_time[(sample_time > origin) & (sample_time < end)]
        display_time = np.r_[origin, interior, end]
        display_um = np.interp(display_time, sample_time, displacement_um)
        channels[name] = dict(time=display_time - origin, displacement_um=display_um, gauge_mm=gauge)
    initial = (time - origin) <= 2.0
    startup = {'Crosshead': 1000 * (crosshead[initial] - crosshead[0]),
               'Force increment': force[initial] - force[0]}
    if has_extensometer:
        startup['Extensometer'] = 1000 * (extensometer[initial] - extensometer[0])
    if any(file_sha256(path) != digest for path, digest in fingerprints.items()):
        raise ValueError(f'{folder}: input changed while reading calibration data')
    return dict(time=time - origin, net_force=force - force[0], channels=channels,
                startup_time=time[initial] - origin, startup=startup,
                metadata=dict(inputs=fingerprints, reference_force_N=float(force[0]),
                              last_common_net_force_N=float(np.interp(end, time, force) - force[0]),
                              machine_minus_camera_s=offset, common_duration_s=end-origin,
                              dic_frame_count=len(trace), dic_time_s=[dic_time[0]-origin, dic_time[-1]-origin],
                              machine_time_s=[0., time[-1]-origin],
                              dic_reference_span_mm=dic_gauge, extensometer_gauge_mm=ext_gauge))


def _setup_curves(cfg, folder, traces):
    """Populate the five editable paths in the manuscript layout from the plotted arrays."""
    import base64
    import urllib.parse
    import xml.etree.ElementTree as ET
    import zlib

    template = cfg.PROJECT_ROOT / 'fig_creator' / 'drawio' / 'experimental_setup.drawio'
    if not template.is_file():
        return
    tree = ET.parse(template)
    for label, trace in traces.items():
        key = label.lower().replace(' ', '-')
        cell = tree.find(f".//mxCell[@id='trace-{key}']")
        if cell is None:
            raise ValueError(f'Missing trace-{key} in {template}')
        x0, x1, y0, y1, left, right, bottom, top = map(float, cell.get('plotBounds').split())
        x, y = trace.get_data()
        if not (np.all((x0 <= x) & (x <= x1)) and np.all((y0 <= y) & (y <= y1))):
            raise ValueError(f'{label} outside the template axes')
        px = left + (x - x0) * (right - left) / (x1 - x0)
        py = bottom + (y - y0) * (top - bottom) / (y1 - y0)
        width, height = right - left, bottom - top
        path = ''.join(f'<{tag} x="{u-left:.5f}" y="{v-top:.5f}"/>'
                       for tag, u, v in zip(['move'] + ['line'] * (len(x) - 1), px, py))
        shape = (f'<shape w="{width}" h="{height}" aspect="variable" strokewidth="inherit">'
                 f'<foreground><path>{path}</path><stroke/></foreground></shape>')
        raw = urllib.parse.quote(shape, safe='').encode()
        encoded = base64.b64encode(zlib.compress(raw)[2:-4]).decode()
        style = cell.get('style').split('fillColor=none;shape=stencil(')[0]
        cell.set('style', f'{style}fillColor=none;shape=stencil({encoded});')
        cell.attrib.pop('edge', None)
        cell.set('vertex', '1')
        geometry = cell.find('mxGeometry')
        geometry.clear()
        geometry.attrib.update({'as': 'geometry', 'x': str(left), 'y': str(top),
                                'width': str(width), 'height': str(height)})
    folder.mkdir(parents=True, exist_ok=True)
    tree.write(folder / template.name, encoding='utf-8', xml_declaration=True)


def plot_extensometer_comparisons(cfg, output, *, has_extensometer=True,
                                 span_export='stage_00000_comdata.csv', dic_point_only=False):
    """Render loading comparisons for the explicitly selected trials."""
    from .results_io import save_run

    settings = cfg.DIC_EXTENSOMETER
    if dic_point_only and has_extensometer:
        raise ValueError('Use the single-point diagnostic for trials without an extensometer')
    data_root = cfg.EXPERIMENT_ROOT / 'dic'
    cases = {name: _extensometer_case((data_root / relative).resolve(), offset, settings,
                                     has_extensometer=has_extensometer, span_export=span_export,
                                     dic_point_only=dic_point_only)
             for name, (relative, offset, _) in settings['cases'].items()}
    metadata = {name: dict(data['metadata'], cohort=settings['cases'][name][2],
                           figure=f'{name}/loading_comparison')
                for name, data in cases.items()}
    save_run(output, cfg, dict(workflow='dic_extensometer_comparison', status='prepared',
        roi_scope=('DIC subspan inside the 50 mm knife interval.' if has_extensometer
                   else 'DIC subspan measured in the exported ROI.'),
        dic_gauge_basis='Mean Y-DY separation between the first and last exported grid rows; actual point spacing not independently measured.',
        alignment='Estimated camera offsets; signals are zeroed at the first machine reading.',
        startup_scope='First 2 s of raw machine channels relative to their initial readings (um, N).',
        panel_b_scope=('DIC point 0 displacement' if dic_point_only else 'Mean strain') +
                      ' zeroed at machine start; plotted against force increments in the common time interval.',
        cases=metadata))
    styles = {'Crosshead': ('#303030', '-'), 'DIC': ('#0072B2', '--'),
              'Extensometer': ('#D55E00', '-'), 'Force increment': ('#187653', '--')}

    def limits(values):
        low, high = min(0., *(np.min(v) for v in values)), max(np.max(v) for v in values)
        pad = max(.04 * (high-low), 1e-6)
        return low-pad, high+pad

    for name, data in cases.items():
        channels = data['channels']
        cohort = settings['cases'][name][2]
        peers = [d for key, d in cases.items() if settings['cases'][key][2] == cohort]
        peer_channels = [c for d in peers for c in d['channels'].values()]
        peer_values = ([d['channels']['DIC']['displacement_um'] for d in peers] if dic_point_only else
                       [1000*c['displacement_um']/c['gauge_mm'] for c in peer_channels if c['gauge_mm'] is not None])
        with publication_style(cfg):
            fig, (motion, strain) = plt.subplots(1, 2, figsize=(7.7, 3.45),
                                                layout='constrained')
            try:
                force_axis = motion.twinx()
                traces = {}
                for label, values in data['startup'].items():
                    axis = force_axis if label == 'Force increment' else motion
                    color, style = styles[label]
                    traces[label], = axis.plot(data['startup_time'], values, color=color, ls=style, label=label)
                for label, channel in channels.items():
                    color, line = styles[label]
                    gauge = channel['gauge_mm']
                    if gauge is None:
                        continue
                    time, extension = channel['time'], channel['displacement_um']
                    gauge_label = f'DIC subspan (~{gauge:.2f} mm)' if label == 'DIC' else f'{label} ({gauge:g} mm)'
                    ordinate = extension if dic_point_only else 1000 * extension / gauge
                    curve_label = 'DIC point 0' if dic_point_only else gauge_label
                    paired_force = np.interp(time, data['time'], data['net_force'])
                    traces[label + ' strain'], = strain.plot(paired_force, ordinate, color=color,
                                                             ls=line, label=curve_label)
                for axis in (motion, strain):
                    style_axis(axis, x_ticks=5, y_ticks=4)
                motion.set(title='(a) Initial loading', xlabel='Machine time (s)',
                           ylabel='Displacement (\u00b5m)', xlim=(0, 2))
                force_axis.set_ylabel('Force increment (N)', color=motion.yaxis.label.get_color())
                force_axis.tick_params(axis='y', colors=motion.yaxis.label.get_color())
                strain.set(title='(b) DIC point displacement' if dic_point_only else '(b) Mean axial strain',
                           xlabel='Force increment, ΔF (N)',
                           ylabel='Axial displacement (µm)' if dic_point_only else 'Mean axial strain (µε)',
                           xlim=(0, 1.02*max(d['metadata']['last_common_net_force_N'] for d in peers)),
                           ylim=limits(peer_values))
                motion.legend(handles=[traces[k] for k in data['startup']], loc='upper left',
                              frameon=False, fontsize=8)
                if name == 'monotonic' and has_extensometer:
                    _setup_curves(cfg, Path(output) / name, traces)
                strain.legend(loc='upper left', frameon=False)
                save_figure(fig, Path(output) / name / 'loading_comparison', cfg)
            finally:
                plt.close(fig)
    from .dic_case_workflow import _update_summary
    _update_summary(Path(output), {'status': 'computed'})

def plot_grid_fields(
    output_dir: Path,
    case_name: str,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    fields: list[tuple[str, np.ndarray, str]],
    cmap: str,
    *,
    limits: dict[str, tuple[float, float]] | None = None,
    title_prefix: str = "Preprocessed ",
    unit: str | None = None,
    bounds: tuple[float, float, float, float] | None = None,
    figure_config=None,
) -> None:
    """Original post_DIC cloud style, shared by preprocessing and comparisons."""
    output_dir.mkdir(parents=True, exist_ok=True)
    x_grid = np.asarray(x_grid, dtype=float)
    y_grid = np.asarray(y_grid, dtype=float)
    with publication_style(figure_config):
        for suffix, field, title in fields:
            ratio = max(float(np.ptp(x_grid))/max(float(np.ptp(y_grid)), 1e-12), 1.)
            fig, ax = plt.subplots(figsize=(6.2, max(1.8, min(4.5, 5.2/ratio+.8))))
            low, high = (limits or {}).get(suffix, (None, None))
            if np.isfinite(field).any():
                mesh = ax.pcolormesh(x_grid, y_grid, np.ma.masked_invalid(field),
                                     shading="nearest", cmap=cmap, vmin=low, vmax=high,
                                     rasterized=True)
                from mpl_toolkits.axes_grid1 import make_axes_locatable

                colorbar_axis = make_axes_locatable(ax).append_axes("right", size="5%", pad=.12)
                field_colorbar(fig, mesh, color_axis=colorbar_axis, label=unit or "", configuration=figure_config,
                               tick_count=2 if ratio > 3 else None)
            else:
                ax.set_xlim(float(x_grid.min()), float(x_grid.max()))
                ax.set_ylim(float(y_grid.min()), float(y_grid.max()))
                ax.text(.5, .5, 'No resolved DIC deformation\nRelative error undefined',
                        ha='center', va='center', transform=ax.transAxes)
            ax.set_aspect("equal")
            ax.set_title(f"{title_prefix}{title}")
            ax.set_xlabel("x (mm)" if unit else "X")
            ax.set_ylabel("y (mm)" if unit else "Y")
            if bounds is not None:
                ax.set_xlim(bounds[:2])
                ax.set_ylim(bounds[2:])
            style_axis(ax)
            fig.tight_layout()
            field_names = {'ux': 'axial_displacement', 'uy': 'transverse_displacement', 'E': 'modulus_field'}
            prefix, variable = '', suffix
            for key, label in [('forward_error_', 'calibrated_forward_relative_residual_'), ('inverse_error_', 'inverse_forward_relative_residual_'),
                               ('forward_', 'calibrated_forward_'), ('inverse_', 'inverse_forward_'), ('dic_', 'dic_')]:
                if suffix.startswith(key):
                    prefix, variable = label, suffix[len(key):]
                    break
            case_label = {'calibrated_modulus': 'calibrated', 'inverse_modulus': 'inverse'}.get(case_name, case_name)
            save_figure(fig, output_dir/f'{case_label}_{prefix}{field_names.get(variable, variable)}', figure_config)
            plt.close(fig)


def plot_displacement_clouds(output, name, xy, displacement, grid_ids=None,
                             display_origin=(0., 0.), title='', figure_config=None, *, affine_tolerance_mm=1e-5):
    """Plot saved point values; reference changes affect display only."""
    values = np.asarray(displacement, dtype=float).reshape(-1, 2)
    origin = np.asarray(display_origin, dtype=float)
    if values.shape != np.asarray(xy).shape or origin.shape != (2,):
        raise ValueError('Displacements and coordinates must be (points, 2); display origin must be (2,)')
    x, y, fields = grid_fields_from_points(
        xy, {label: values[:, component]-origin[component]
             for component, label in enumerate(('ux', 'uy'))}, grid_ids,
        affine_tolerance_mm=affine_tolerance_mm)
    plot_grid_fields(Path(output), name, x, y,
                     [(label, field, f'{title}: {label}') for label, field in fields.items()],
                     cmap=figure_options(figure_config)['colormaps']['value'], unit='mm', title_prefix='', figure_config=figure_config)
    limits = {f'dic_{key}': (float(np.nanmin(value)), float(np.nanmax(value)))
              for key, value in fields.items()}
    plot_dic_fe_components(output, name, x, y, {f'dic_{k}': v for k, v in fields.items()},
                           limits, [], title, figure_config=figure_config)

def grid_fields_from_points(coordinates, fields, grid_ids=None, *, allow_nan=False, affine_tolerance_mm=1e-5):
    """Restore lattice ordering without resampling any displacement values."""
    xy = np.asarray(coordinates, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite DIC coordinates of shape (points, 2)")
    if grid_ids is None:
        recovered = []
        for values in xy.T:
            order = np.argsort(values)
            starts = np.r_[True, np.diff(values[order]) > 1e-6]
            labels = np.empty(len(values), dtype=int)
            labels[order] = np.cumsum(starts)-1
            recovered.append(labels)
        grid_ids = np.column_stack([recovered[1], recovered[0]])
    ids = np.asarray(grid_ids)
    if (ids.shape != xy.shape or not np.isfinite(ids).all() or
            not np.array_equal(ids, np.round(ids)) or len(np.unique(ids, axis=0)) != len(ids)):
        raise ValueError("DIC grid IDs must be unique integer pairs, aligned with the saved points")
    ids = ids.astype(int)
    size = np.ptp(ids, axis=0)+1
    if min(size) < 2 or np.prod(size) > max(16*len(ids), 100):
        raise ValueError("Cannot reconstruct a supported DIC lattice; prepare again with grid IDs")
    design = np.column_stack([np.ones(len(ids)), ids])
    transform = np.linalg.lstsq(design, xy, rcond=None)[0]
    if np.linalg.matrix_rank(design) < 3 or np.max(np.abs(design @ transform-xy)) > affine_tolerance_mm:
        raise ValueError("Reference points do not follow an affine DIC lattice; no interpolation is applied")
    row, col = np.indices(tuple(size))
    cells = np.column_stack([np.ones(row.size), row.ravel()+ids[:, 0].min(),
                             col.ravel()+ids[:, 1].min()]) @ transform
    cells = cells.reshape(*size, 2)
    index = tuple((ids-ids.min(axis=0)).T)
    cells[index] = xy
    grids = {}
    for name, values in fields.items():
        values = np.asarray(values, dtype=float)
        valid = not np.isinf(values).any() if allow_nan else np.isfinite(values).all()
        if values.shape != (len(xy),) or not valid:
            raise ValueError(f"{name}: expected one finite value per saved DIC point")
        grids[name] = np.full(tuple(size), np.nan)
        grids[name][index] = values
    if abs(transform[1, 0]) > abs(transform[2, 0]):
        cells = cells.transpose(1, 0, 2)
        grids = {name: values.T for name, values in grids.items()}
    return cells[..., 0], cells[..., 1], grids

def interpolate_dic_to_points(coordinates, displacement, targets, grid_ids=None, *, affine_tolerance_mm=1e-5):
    """Bilinear sampling on the measured affine lattice, without filling holes."""
    if not np.isfinite(affine_tolerance_mm) or affine_tolerance_mm <= 0:
        raise ValueError('DIC affine tolerance must be positive and finite (mm)')
    displacement=np.asarray(displacement,dtype=float)
    if displacement.shape != np.asarray(coordinates).shape:
        raise ValueError('DIC displacement must have the same (points,2) shape as coordinates')
    x,y,fields=grid_fields_from_points(coordinates,
        {'ux':displacement[:,0],'uy':displacement[:,1]},grid_ids,
        affine_tolerance_mm=affine_tolerance_mm)
    targets=np.asarray(targets,dtype=float)
    if targets.ndim!=2 or targets.shape[1]!=2 or not np.isfinite(targets).all():
        raise ValueError('Interpolation targets must be finite (points,2) coordinates')
    row,col=np.indices(x.shape)
    design=np.column_stack([np.ones(x.size),col.ravel(),row.ravel()])
    affine=np.linalg.lstsq(design,np.column_stack([x.ravel(),y.ravel()]),rcond=None)[0]
    origin=affine[0];basis=affine[1:].T
    indices=np.linalg.solve(basis,(targets-origin).T).T
    limits=np.array([x.shape[1]-1,x.shape[0]-1])
    clipped=np.clip(indices,0,limits)
    if np.any(np.abs((indices-clipped) @ basis.T) > affine_tolerance_mm):
        raise ValueError('Network grid extends outside measured DIC support; extrapolation is disabled')
    indices=clipped
    lower=np.minimum(np.floor(indices).astype(int),limits-1)
    fraction=indices-lower
    values=np.zeros((len(targets),2));supported=np.ones(len(targets),dtype=bool)
    for dx,dy in ((0,0),(1,0),(1,1),(0,1)):
        weight=(fraction[:,0] if dx else 1-fraction[:,0])*(fraction[:,1] if dy else 1-fraction[:,1])
        corner=np.column_stack([fields[k][lower[:,1]+dy,lower[:,0]+dx] for k in ('ux','uy')])
        needed=weight>1e-12
        supported &= ~needed | np.isfinite(corner).all(axis=1)
        values += weight[:,None]*np.where(np.isfinite(corner),corner,0.)
    if not supported.all():
        raise ValueError(f'{int((~supported).sum())} network nodes lack local DIC support; filling holes is disabled')
    return values,supported


def sample_centerline(coordinates, fields, grid_ids=None, *, y_mm=None, affine_tolerance_mm=1e-5):
    """Sample the physical width midpoint, never a cross-width average."""
    x, y, grids = grid_fields_from_points(coordinates, fields, grid_ids, affine_tolerance_mm=affine_tolerance_mm)
    target = float((y.min()+y.max())/2 if y_mm is None else y_mm)
    if not np.isfinite(target) or target < y.min()-1e-7 or target > y.max()+1e-7:
        raise ValueError('Centerline must lie within the measured physical width')
    positions, samples, exact_count, interpolated_count = [], {key: [] for key in grids}, 0, 0
    for column in range(x.shape[1]):
        order = np.argsort(y[:, column])
        transverse = y[order, column]
        if np.any(np.diff(transverse) <= 0):
            raise ValueError('Centerline sampling requires distinct transverse rows')
        exact = np.flatnonzero(np.abs(transverse-target) <= 1e-7)
        if len(exact):
            rows, factors = order[exact[:1]], np.ones(1)
        else:
            upper = np.searchsorted(transverse, target)
            if upper == 0 or upper == len(transverse):
                continue
            fraction = (target-transverse[upper-1])/(transverse[upper]-transverse[upper-1])
            rows, factors = order[[upper-1, upper]], np.array([1-fraction, fraction])
        if any(not np.isfinite(values[rows, column]).all() for values in grids.values()):
            continue
        positions.append(float(factors @ x[rows, column]))
        for key, values in grids.items():
            samples[key].append(float(factors @ values[rows, column]))
        exact_count += len(rows) == 1
        interpolated_count += len(rows) == 2
    order = np.argsort(positions)
    positions = np.asarray(positions)[order]
    if len(positions) < 2 or np.any(np.diff(positions) <= 0):
        raise ValueError('Need at least two supported, distinct axial centerline samples')
    xy = np.column_stack((positions, np.full(len(positions), target)))
    audit = dict(mode='centerline', y_mm=target, point_count=len(positions),
        measured_row_points=int(exact_count), interpolated_points=int(interpolated_count),
        unsupported_columns=int(x.shape[1]-len(positions)), coordinate_tolerance_mm=1e-7,
        interpolation='Measured center row, otherwise linear interpolation between adjacent transverse rows; no extrapolation or filling holes.')
    return xy, {key: np.asarray(values)[order] for key, values in samples.items()}, audit


def _dic_reference_displacement(case):
    obs = case.observation
    if case.remove_rigid_body:
        from fgm_asm.load_case import evaluate_observation
        return evaluate_observation(case, np.zeros(obs.H.shape[1]))['residual'].reshape(-1, 2)
    return obs.u_measured.reshape(-1, 2)


def dic_relative_error_scale(case):
    """DIC-only component RMS in mm in the reference used for evaluation."""
    obs = case.observation
    deformation = _dic_reference_displacement(case)
    weights = obs.weight_vector.reshape(-1, 2)
    total = weights.sum(axis=0)
    if np.any(total <= 0):
        raise ValueError('Each DIC component needs positive observation weight')
    scale = np.sqrt(np.sum(weights*deformation**2, axis=0)/total)
    raw_rms = np.sqrt(np.sum(weights*obs.u_measured.reshape(-1, 2)**2, axis=0)/total)
    scale[scale <= 64*np.finfo(float).eps*np.maximum(raw_rms, np.finfo(float).tiny)] = np.nan
    return scale


def relative_displacement_errors(case, prediction):
    """Area-weighted L2 relative errors, normalized only by DIC deformation."""
    obs = case.observation
    predicted = np.asarray(prediction, dtype=float).reshape(-1)
    if predicted.shape != obs.u_measured.shape or not np.isfinite(predicted).all():
        raise ValueError('Prediction must be finite and aligned with the flattened observation vector.')
    deformation = _dic_reference_displacement(case)
    residual = (obs.u_measured-predicted).reshape(-1, 2)
    weight = obs.weight_vector.reshape(-1, 2)
    numerator = np.sum(weight*residual**2, axis=0)
    denominator = np.sum(weight*deformation**2, axis=0)
    defined = np.isfinite(dic_relative_error_scale(case))
    result = np.full(2, np.nan)
    result[defined] = 100*np.sqrt(numerator[defined]/denominator[defined])
    total = (100*np.sqrt(numerator.sum()/denominator.sum()) if defined.any() else np.nan)
    return {'axial_relative_error_percent': float(result[0]),
            'transverse_relative_error_percent': float(result[1]),
            'displacement_relative_error_percent': float(total)}


def plot_dic_fe_components(output, name, x_grid, y_grid, fields, limits, model, title,
                           observation_label='DIC', error_fields=None, figure_config=None, *,
                           residual_only=False):
    """Show both displacement components in one figure, in the DIC reference."""
    models = [model] if isinstance(model, str) else list(model)
    options = figure_options(figure_config)
    sizes = options['experiment_canvas']
    comparison_labels = options['comparison_labels']
    labels = {'forward': comparison_labels['calibration'], 'inverse': comparison_labels['plane2d_prediction']}
    rows = [('dic', observation_label)] + [(key, labels[key]) for key in models]
    if residual_only:
        from matplotlib.ticker import MaxNLocator

        residual_ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
    if error_fields:
        error_rows = [(f'{key}_error', 'Relative Error' if len(models) == 1 else f'{labels[key]} Relative Error')
                      for key in models]
        rows = error_rows if residual_only else rows + error_rows
    aspect = float(np.ptp(x_grid))/max(float(np.ptp(y_grid)), 1e-12)
    height = sizes['forward_row_height_in']*len(rows)+sizes['forward_margin_in']
    with publication_style(figure_config):
        if residual_only:
            fig, axes = plt.subplots(2, 1, figsize=sizes['residual_in'], sharex=True, sharey=True, squeeze=False)
            fig.subplots_adjust(left=.12, right=.84, bottom=.1372, top=.878, hspace=.30)
            axes[0, 0].set_anchor('N')
            axes[1, 0].set_anchor('S')
        else:
            fig, axes = plt.subplots(len(rows), 2, figsize=(sizes['forward_width_in'], height), sharex=True, sharey=True,
                                     squeeze=False)
            fig.subplots_adjust(left=.075, right=.88, bottom=.22 if len(rows) == 1 else .13,
                                top=.85 if len(rows) == 1 else .94, wspace=.55, hspace=.65)
        for column, component in enumerate(('ux', 'uy')):
            for row, (key, label) in enumerate(rows):
                ax = axes[column, 0] if residual_only else axes[row, column]
                residual = key.endswith('_error')
                values = (error_fields if residual else fields)[f'{key}_{component}']
                low, high = limits[f'{key}_{component}'] if residual else limits[f'dic_{component}']
                if np.isfinite(values).any():
                    if residual_only:
                        high = residual_ticks.tick_values(low, high)[-1]
                    image = ax.pcolormesh(x_grid, y_grid, np.ma.masked_invalid(values),
                        shading='nearest', cmap=figure_options(figure_config)['colormaps']['absolute_error' if residual else 'value'],
                        vmin=low, vmax=high, rasterized=True)
                    color_options = figure_options(figure_config)['colorbar']
                    color_axis = ax.inset_axes([1.+color_options['gap'], 0., color_options['width'], 1.])
                    field_colorbar(fig, image, color_axis=color_axis, label='%' if residual else 'mm', configuration=figure_config,
                                   tick_count=5 if residual_only else (2 if aspect > 3 else None),
                                   round_ticks=residual_only)
                else:
                    ax.text(.5, .5, 'Undefined relative residual', transform=ax.transAxes, ha='center')
                ax.set(xlim=(x_grid.min(), x_grid.max()), ylim=(y_grid.min(), y_grid.max()),
                       aspect='equal', title=f'{label}: $u_{component[-1]}$', ylabel='y (mm)')
                style_axis(ax, y_ticks=2)
                bottom = column == 1 if residual_only else row == len(rows)-1
                ax.tick_params(labelbottom=bottom, labelleft=True)
                if bottom:
                    ax.set_xlabel('x (mm)')
        names = dict(forward='calibrated_forward', inverse='inverse_forward')
        stem = 'dic_displacement_components' if not models else 'dic_'+'_'.join(names[k] for k in models)+'_displacement_and_relative_residuals'
        if residual_only:
            stem = 'layerwise_forward_relative_residuals'
        save_figure(fig, Path(output)/stem, figure_config, fixed_canvas=True)
        plt.close(fig)
    return Path(output)/f'{stem}.pdf'


def plot_layerwise_forward_displacement(output, xy, observed, prediction, scale, grid_ids=None, *,
                                        affine_tolerance_mm=1e-5):
    """Draw the independent layerwise forward calculation on the saved observation grid."""
    center = observed.mean(axis=0)
    displayed = {'dic': observed-center, 'forward': prediction-center}
    residual = 100*np.abs(prediction-observed)/scale
    fields, errors, limits = {}, {}, {}
    for index, component in enumerate(('ux', 'uy')):
        component_fields = [data[:, index] for data in displayed.values()]
        low = min(data.min() for data in component_fields)
        high = max(data.max() for data in component_fields)
        limits[f'dic_{component}'] = (low, high) if high > low else (low-1e-12, high+1e-12)
        for model, data in displayed.items():
            fields[f'{model}_{component}'] = data[:, index]
        key = f'forward_error_{component}'
        errors[key] = residual[:, index]
        limits[key] = (0., max(1e-12, residual[:, index].max()) if np.isfinite(scale[index]) else 1.)
    x, y, grids = grid_fields_from_points(xy, fields, grid_ids, affine_tolerance_mm=affine_tolerance_mm)
    _, _, error_grids = grid_fields_from_points(
        xy, errors, grid_ids, allow_nan=True, affine_tolerance_mm=affine_tolerance_mm)
    full = plot_dic_fe_components(output, 'layerwise_forward', x, y, grids, limits, 'forward',
                                 '', error_fields=error_grids)
    residuals = plot_dic_fe_components(output, 'layerwise_forward', x, y, grids, limits, 'forward',
                                      '', error_fields=error_grids, residual_only=True)
    return full, residuals


def save_dic_comparison(output, cases, model_states, fit_names, grid_ids=None, *, nu=None, figure_config=None,
                        plots=True, affine_tolerance_mm=1e-5):
    """DIC, one or both FE models, and signed relative errors in post_DIC style."""
    import pandas as pd

    output = Path(output)
    labels = figure_options(figure_config)['comparison_labels']
    headings = {'forward': labels['calibration'], 'inverse': labels['plane2d_prediction']}
    if not model_states or set(model_states)-headings.keys():
        raise ValueError('Expected forward and/or inverse saved model states')
    if any(len(states) != len(cases) for states in model_states.values()):
        raise ValueError('Each model must contain one state per DIC case')
    rows, relative_rows = [], []
    for index, case in enumerate(cases):
        observation_label = 'Synthetic FE' if case.metadata.get('synthetic_observations') else 'DIC'
        condition = case.name if nu is None else f'{case.name}, nu={nu:.2f}'
        xy = np.column_stack([case.observation.x_meas, case.observation.y_meas])
        observed = case.observation.u_measured.reshape(-1, 2)
        states = {model: values[index] for model, values in model_states.items()}
        predictions = {model: state['prediction'].reshape(-1, 2) for model, state in states.items()}
        if any(value.shape != observed.shape or not np.isfinite(value).all() for value in predictions.values()):
            raise ValueError('Each prediction must be finite and aligned with DIC points')
        errors = {model: value-observed for model, value in predictions.items()}
        scale = dic_relative_error_scale(case)
        relative = {model: 100*error/scale for model, error in errors.items()}
        maps, error_maps, limits, titles = {}, {}, {}, {}
        point_table = {'x_mm': xy[:, 0], 'y_mm': xy[:, 1]}
        for component, label in enumerate(('ux', 'uy')):
            origin = observed[:, component].mean()
            displayed = {model: values[:, component]-origin for model, values in
                         {'dic': observed, **predictions}.items()}
            low, high = min(v.min() for v in displayed.values()), max(v.max() for v in displayed.values())
            if high == low:
                low, high = low-1e-12, high+1e-12
            bound = (max(1e-12, *(np.abs(error[:, component]).max() for error in relative.values()))
                     if np.isfinite(scale[component]) else 1.)
            for model, value in displayed.items():
                key = f'{model}_{label}'
                maps[key], titles[key] = value, f'{condition}\n{headings.get(model, observation_label)}: {label}'
                limits[key] = (low, high)
                point_table[f'{key}_mm'] = {'dic': observed, **predictions}[model][:, component]
            for model, error in errors.items():
                key = f'{model}_error_{label}'
                error_maps[key] = np.abs(relative[model][:, component])
                titles[key] = f'{condition}: {model} relative error, {label}\n{observation_label} deformation amplitude = {scale[component]:.5g} mm'
                limits[key] = (0., bound)
                point_table[f'{key}_mm'] = error[:, component]
                point_table[f'{model}_relative_error_{label}_percent'] = relative[model][:, component]
            point_table[f'dic_deformation_rms_{label}_mm'] = np.full(len(xy), scale[component])
        ids = (grid_ids or {}).get(case.name)
        if plots:
            x_grid, y_grid, fields = grid_fields_from_points(xy, maps, ids, affine_tolerance_mm=affine_tolerance_mm)
            plot_grid_fields(output/case.name, case.name, x_grid, y_grid,
                             [(key, value, titles[key]) for key, value in fields.items()],
                             cmap=figure_options(figure_config)['colormaps']['value'], limits=limits, title_prefix='', unit='mm', figure_config=figure_config)
            displacement_fields = fields
            x_grid, y_grid, fields = grid_fields_from_points(xy, error_maps, ids, allow_nan=True,
                                                             affine_tolerance_mm=affine_tolerance_mm)
            plot_dic_fe_components(output/case.name, case.name, x_grid, y_grid,
                displacement_fields, limits, list(states), condition, observation_label=observation_label,
                error_fields=fields, figure_config=figure_config)
            plot_grid_fields(output/case.name, case.name, x_grid, y_grid,
                             [(key, value, titles[key]) for key, value in fields.items()],
                             cmap=figure_options(figure_config)['colormaps']['absolute_error'], limits=limits, title_prefix='', unit='%', figure_config=figure_config)
        (output/case.name).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(point_table).to_csv(output/case.name/'point_fields.csv', index=False)
        for model, state in states.items():
            error = errors[model]
            rows.append({'case': case.name, 'role': 'fit' if case.name in fit_names else 'prediction',
                         'model': model, 'weighted_rms_mm': state['weighted_rms'],
                         'rmse_ux_mm': np.sqrt(np.mean(error[:, 0]**2)),
                         'rmse_uy_mm': np.sqrt(np.mean(error[:, 1]**2)),
                         'absolute_p95_ux_mm': np.quantile(np.abs(error[:, 0]), .95),
                         'absolute_p95_uy_mm': np.quantile(np.abs(error[:, 1]), .95)})
            weights = case.observation.weight_vector.reshape(-1, 2)
            for component, label in enumerate(('ux', 'uy')):
                values = relative[model][:, component]
                relative_rows.append({
                    'case': case.name, 'role': rows[-1]['role'], 'model': model, 'component': label,
                    'dic_deformation_rms_mm': scale[component], 'relative_defined': bool(np.isfinite(scale[component])),
                    'relative_weighted_rms_percent': np.sqrt(np.average(values**2, weights=weights[:, component])),
                    'absolute_relative_p95_percent': np.quantile(np.abs(values), .95),
                })
    table = pd.DataFrame(rows)
    if len(model_states) == 2:
        table.to_csv(output/'forward_inverse_comparison.csv', index=False)
    pd.DataFrame(relative_rows).to_csv(output/'relative_error_summary.csv', index=False)
    import json
    display = dict(field_colormaps=figure_options(figure_config)['colormaps'],
        plotted_relative_error='100*abs(u_model-u_DIC)/s_DIC',
        stored_relative_residual='100*(u_model-u_DIC)/s_DIC; signed values retained in point_fields.csv',
        description=RELATIVE_ERROR_DESCRIPTION)
    (output/'figure_display_metadata.json').write_text(json.dumps(display, ensure_ascii=False, indent=2), encoding='utf-8')
    return table


def _load_saved_network_prediction(directory):
    import json
    from .experiment_data import file_sha256

    directory=Path(directory)
    metadata=json.loads((directory/'run_metadata.json').read_text(encoding='utf-8'))
    if metadata['workflow']!='dic_network_prediction' or metadata['status'] not in ('predicted','completed','plot_failed'):
        raise ValueError('Require saved numerical experiment predictions before plotting')
    for name,digest in metadata['files'].items():
        if file_sha256(directory/name)!=digest:
            raise ValueError(f'Prediction numerical file changed: {directory/name}')
    with np.load(directory/'input.npz',allow_pickle=False) as z:
        inputs={k:z[k] for k in z.files}
    with np.load(directory/'prediction.npz',allow_pickle=False) as z:
        values={k:z[k] for k in z.files}
    return metadata,inputs,values


def _prediction_fields(values, suffix):
    return (values['E_'+suffix],values.get('displacement_'+suffix+'_aligned'),
            values.get('displacement_'+suffix+'_residual'))


def plot_network_dic_prediction(directory, figure_config=None, *, adjoint_reference=None, output=None):
    """Replot frozen network and optional adjoint fields without inference or FE."""
    from config import NETWORK_SCALING_NOISE_PLOT_STYLES
    from .experiment_data import file_sha256
    import json

    metadata,inputs,values=_load_saved_network_prediction(directory)
    observation_field=metadata.get('displacement_observation_field','displacement_observed')
    sources={'network': str(Path(directory).resolve())}
    predictions={}
    if 'E_adjoint' in values:
        predictions['2D Adjoint']=_prediction_fields(values,'adjoint')
    if adjoint_reference is not None:
        if predictions:
            raise ValueError('This prediction already includes an adjoint reference')
        adjoint_metadata,adjoint_inputs,adjoint_values=_load_saved_network_prediction(adjoint_reference)
        if adjoint_metadata.get('displacement_observation_field','displacement_observed')!=observation_field:
            raise ValueError('Adjoint reference uses a different displacement reference')
        sources['adjoint']=str(Path(adjoint_reference).resolve())
        for key in ('prepared_metadata_sha256','prepared_fields_sha256','calibration_source_sha256'):
            if metadata[key]!=adjoint_metadata[key]:
                raise ValueError(f'Adjoint reference does not share {key}')
        for key in ('thickness_mm','nu','loading_mode'):
            if metadata['prediction_protocol'][key]!=adjoint_metadata['prediction_protocol'][key]:
                raise ValueError(f'Adjoint reference does not share physical condition {key}')
        for key in ('coordinates','conditions_physical',observation_field,'valid_mask'):
            if not np.array_equal(inputs[key],adjoint_inputs[key]):
                raise ValueError(f'Adjoint reference does not share paired {key}')
        for key in ('E_reference','displacement_error_scale_mm'):
            if key not in values or key not in adjoint_values or not np.array_equal(
                    values[key],adjoint_values[key],equal_nan=True):
                raise ValueError(f'Adjoint reference does not share {key}')
        for key in ('E_adjoint','displacement_adjoint_aligned','displacement_adjoint_residual'):
            if key not in adjoint_values:
                raise ValueError(f'Adjoint reference is missing {key}')
        predictions['2D Adjoint']=_prediction_fields(adjoint_values,'adjoint')
    run_name = PureWindowsPath(metadata.get('checkpoint', '')).parent.name
    styles = getattr(figure_config, 'NETWORK_SCALING_NOISE_PLOT_STYLES', NETWORK_SCALING_NOISE_PLOT_STYLES)
    if run_name in styles:
        label = styles[run_name]['label']
    else:
        label = metadata.get('model_label', metadata.get('model_name', 'U-Net'))
        if label == 'MSE':
            label = 'U-Net'
    predictions[label]=_prediction_fields(values,'pred')
    destination=Path(directory) if output is None else Path(output).resolve()
    if output is not None:
        destination.mkdir(parents=True,exist_ok=False)
    _plot_network_dic_fields(destination,inputs,predictions,values.get('E_reference'),
                             values.get('displacement_error_scale_mm'),figure_config,
                             observation_field=observation_field)
    if output is not None:
        record=dict(workflow='dic_network_prediction_replot',status='completed',
                    methods=list(predictions),shape=list(values['E_pred'].shape),
                    prepared_metadata_sha256=metadata['prepared_metadata_sha256'],
                    prepared_fields_sha256=metadata['prepared_fields_sha256'],
                    sources={name:dict(directory=path,metadata_sha256=file_sha256(Path(path)/'run_metadata.json'))
                             for name,path in sources.items()})
        (destination/'run_metadata.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',
                                                     encoding='utf-8')


def _plot_network_dic_fields(directory,inputs,predictions,reference,scale,figure_config=None,*,
                             observation_field='displacement_observed'):
    """Use one color scale per physical quantity across all saved methods."""
    ny, nx = next(iter(predictions.values()))[0].shape
    length,height,_=inputs['conditions_physical'][0]
    observed=inputs[observation_field].reshape(ny,nx,2)
    has_forward=all(field[1] is not None for field in predictions.values())
    options = figure_options(figure_config)
    sizes = options['experiment_canvas']
    labels = options['comparison_labels']
    names = [labels['plane2d_inversion'] if name == '2D Adjoint' else name for name in predictions]
    field_rows=[('Modulus','MPa',[reference]+[field[0] for field in predictions.values()])]
    error_rows=[('Relative error','%',[
        None if reference is None else 100*np.abs(field[0]-reference)/reference
        for field in predictions.values()])]
    if has_forward:
        for c, quantity in enumerate((r'$u_x$', r'$u_y$')):
            field_rows.append((quantity,'mm',[observed[:,:,c]]+[
                field[1].reshape(ny,nx,2)[:,:,c] for field in predictions.values()]))
            error_rows.append(('Relative error','%',[
                None if not np.isfinite(scale[c]) else 100*np.abs(field[2].reshape(ny,nx,2)[:,:,c])/scale[c]
                for field in predictions.values()]))

    def draw(rows, headings):
        columns = len(headings)
        many_columns = columns > 3
        if columns <= 4 and len(rows) == 6:
            width, canvas_height = sizes['comparison_experiment_in']
        else:
            width = np.clip(sizes['comparison_column_in']*columns+sizes['comparison_extra_width_in'],
                            *sizes['comparison_width_limits_in'])
            canvas_height = sizes['comparison_row_in'][many_columns]*len(rows)+sizes['comparison_margin_in'][many_columns]
        with publication_style(figure_config) as options:
            profile_height = 2.0
            fig = plt.figure(figsize=(width, canvas_height + profile_height), layout='constrained')
            sub_top, sub_bot = fig.subfigures(2, 1, height_ratios=[canvas_height, profile_height], hspace=0.04)
            axes = sub_top.subplots(len(rows), columns+1, squeeze=False,
                                    gridspec_kw={'width_ratios': [1]*columns+[.055]})
            fig.get_layout_engine().set(w_pad=0.025, wspace=0.012)
            for row,(quantity,unit,fields) in enumerate(rows):
                error = row % 2 == 1
                finite=[field[np.isfinite(field)] for field in fields if field is not None]
                finite=[v for v in finite if v.size]
                low=0. if error else min((v.min() for v in finite),default=0.)
                high=max((v.max() for v in finite),default=1.)
                if high<=low:
                    high=low+max(1e-12,abs(low)*.01)
                artist=None
                for col,(label,field) in enumerate(zip(headings,fields)):
                    ax=axes[row,col]
                    if error and col == 0:
                        ax.set_axis_off()
                        continue
                    if row == 0:
                        ax.set_title(label)
                        column_label = chr(ord('a')+col)
                        ax.annotate(f'({column_label})', xy=(0, 1), xycoords='axes fraction',
                                    xytext=(-33, 16 if many_columns else 6), textcoords='offset points',
                                    ha='left', va='baseline', fontweight='normal')
                    elif col == 0:
                        ax.set_title(labels['dic'])
                    else:
                        ax.set_title('Relative Error' if error else 'Prediction')
                    if field is None or not np.isfinite(field).any():
                        ax.text(.5,.5,'Unavailable',ha='center',va='center',transform=ax.transAxes)
                        ax.set_axis_off()
                        continue
                    artist=ax.imshow(field,origin='lower',extent=(0,length,0,height),aspect='equal',
                                     cmap=options['colormaps']['absolute_error' if error else 'value'],
                                     vmin=low,vmax=high,interpolation='nearest')
                    style_axis(ax,y_ticks=2)
                    last_reference = col == 0 and row == len(rows)-2
                    if row == len(rows)-1 or last_reference:
                        ax.set_xlabel('x (mm)')
                    else:
                        ax.tick_params(labelbottom=False)
                    if col == (1 if error else 0):
                        row_label = f'{quantity}\ny (mm)' if col == 0 and row > 0 else 'y (mm)'
                        ax.set_ylabel(row_label)
                    else:
                        ax.tick_params(labelleft=False)
                cax=axes[row,-1]
                if artist is None:
                    cax.set_axis_off()
                else:
                    round_ticks = unit in ('MPa', '%')
                    field_colorbar(sub_top, artist, color_axis=cax, label=f'{quantity} ({unit})',
                                   configuration=figure_config, tick_count=4 if round_ticks else 2,
                                   round_ticks=round_ticks)
                    cax.yaxis.label.set_size(8.5)
                    cax.yaxis.labelpad = 2
                    cax.tick_params(axis='y', labelsize=8, pad=2)
                    cax.set_box_aspect(3.4)
            # Bottom panel (d): width-averaged axial modulus profile comparison
            ax_prof = sub_bot.subplots(1, 1)
            x_line = np.linspace(0.0, length, nx)
            profile_styles = [
                dict(color='#333333', linestyle=':', linewidth=1.6),
                dict(color='#0072B2', linestyle='--', linewidth=1.7),
                dict(color='#D55E00', linestyle='-', linewidth=1.8),
            ]
            modulus_fields = rows[0][2]
            prof_vals = []
            for idx_m, (label, field) in enumerate(zip(headings, modulus_fields)):
                if field is None or not np.isfinite(field).any():
                    continue
                prof = np.trapezoid(field, axis=0) / (field.shape[0] - 1)
                prof_vals.append(prof[np.isfinite(prof)])
                st = profile_styles[idx_m % len(profile_styles)]
                ax_prof.plot(x_line, prof, label=label, **st)
            panel_label = chr(ord('a') + columns)
            ax_prof.annotate(f'({panel_label})', xy=(0, 1), xycoords='axes fraction',
                             xytext=(-33, 6), textcoords='offset points',
                             ha='left', va='baseline', fontweight='normal')
            ax_prof.set_title('Width-averaged modulus profile')
            ax_prof.set_xlabel('x (mm)')
            ax_prof.set_ylabel('Modulus (MPa)')
            ax_prof.set_xlim(0.0, length)
            if prof_vals:
                all_prof = np.concatenate(prof_vals)
                y_lo, y_hi = float(all_prof.min()), float(all_prof.max())
                y_span = max(y_hi - y_lo, 1.0)
                ax_prof.set_ylim(max(0.0, y_lo - 0.20 * y_span), y_hi + 0.26 * y_span)
            style_axis(ax_prof, y_ticks=4)
            from matplotlib.ticker import MaxNLocator
            ax_prof.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=4, steps=[1, 2, 2.5, 4, 5, 6, 8, 10]))
            ax_prof.legend(frameon=False, ncol=min(len(headings), 3), loc='best', fontsize=8.5)
            save_figure(fig, directory/'figures'/'network_reconstruction_fields', figure_config, fixed_canvas=True)
            plt.close(fig)

    rows = []
    for fields, (quantity, unit, differences) in zip(field_rows, error_rows):
        rows.extend((fields, (quantity, unit, [None]+differences)))
    draw(rows, [labels['calibration']] + names)


def plot_multistage_axial_strain(
    cfg,
    output_dir,
    *,
    specimen='central_maximum',
    run='1',
    export_subdir='all',
    stages=(65, 85, 110, 131),
):
    """Plot width-averaged normalized DIC axial strain across elastic load stages."""
    import pandas as pd
    from matplotlib.ticker import FixedLocator

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dic_dir = Path(cfg.EXPERIMENT_ROOT) / 'dic' / specimen / str(run) / export_subdir
    pred_dir = (
        Path(cfg.RESULTS_ROOT)
        / 'dic_experiment'
        / specimen
        / 'network_prediction'
        / 'equiv_noisy'
    )

    inp = np.load(pred_dir / 'input.npz')
    pred = np.load(pred_dir / 'prediction.npz')
    ny, nx = pred['E_reference'].shape
    coords = inp['coordinates'].reshape(ny, nx, 2)
    x_grid = coords[0, :, 0] - coords[0, 0, 0]
    e_ref = np.trapezoid(pred['E_reference'], axis=0) / (ny - 1)
    changes = np.where(np.abs(np.diff(e_ref)) > 1.0)[0]
    bounds = [0.0] + [0.5 * (x_grid[i] + x_grid[i + 1]) for i in changes] + [float(x_grid[-1])]
    length = bounds[-1]

    def _read_stage(stage_idx):
        df = pd.read_csv(dic_dir / f'stage_{int(stage_idx):05d}_comdata.csv', skiprows=3, encoding='utf-8')
        df.columns = ['row', 'col', 'X', 'Y', 'DX', 'DY', 'U', 'EXX', 'EYY', 'EXY']
        df['y_ref'] = df['Y'] - df['DY']
        grouped = (
            df.groupby('row')
            .agg(y_ref=('y_ref', 'mean'), dy=('DY', 'mean'), eyy=('EYY', 'mean'))
            .sort_values('y_ref')
        )
        x = grouped['y_ref'].to_numpy()
        x = x - x[0]
        u = grouped['dy'].to_numpy()
        if u[-1] < u[0]:
            u = -u
        return x, u, grouped['eyy'].to_numpy()

    x_pk, u_pk, _ = _read_stage(stages[-1])
    eg_pk = (u_pk[-1] - u_pk[0]) / (x_pk[-1] - x_pk[0])

    infill_seq = cfg.dic_adjoint_acquisitions['infill_by_specimen'].get(specimen)
    infill_labels = [f'{int(v)}%' for v in infill_seq] if infill_seq else []

    with publication_style():
        fig, ax = plt.subplots(1, 1, figsize=(6.2, 2.85), dpi=300)
        fig.subplots_adjust(left=0.10, right=0.985, bottom=0.17, top=0.89)

        if len(bounds) >= 6:
            ax.axvspan(bounds[2], bounds[3], color='#fde0dd', alpha=0.35, zorder=0)
            ax.axvspan(bounds[4], bounds[5], color='#deebf7', alpha=0.45, zorder=0)
        for b in bounds[1:-1]:
            ax.axvline(b, color='#999999', linestyle=':', linewidth=0.75, zorder=1)

        colors = ['#9ecae1', '#4292c6', '#08519c', '#D55E00']
        lws = [1.3, 1.4, 1.5, 1.9]
        lss = ['-', '-', '--', '-']

        for idx, st in enumerate(stages):
            x, u, eyy = _read_stage(st)
            eg = (u[-1] - u[0]) / (x[-1] - x[0])
            pct = int(round(eg / eg_pk * 100))
            valid = eyy != 0
            eyy_norm = eyy[valid] / eyy[valid].mean()
            lbl = f'{pct}% peak ({eg*1e6:,.0f} $\\mu\\varepsilon$)'
            ax.plot(
                x[valid],
                eyy_norm,
                color=colors[idx % len(colors)],
                linewidth=lws[idx % len(lws)],
                linestyle=lss[idx % len(lss)],
                label=lbl,
                zorder=3,
            )

        for i, il in enumerate(infill_labels):
            if i + 1 < len(bounds):
                xm = 0.5 * (bounds[i] + bounds[i + 1])
                ax.text(xm, 1.72, il, ha='center', va='top', fontsize=7.5, color='#555555')

        ax.set_xlim(0.0, length)
        ax.set_ylim(0.24, 1.78)
        ax.set_xlabel('x (mm)')
        ax.set_ylabel(r'Normalized axial strain $\bar{\varepsilon}_{xx}(x)/\bar{\varepsilon}_{\mathrm{glob}}$')
        ax.set_title('Width-averaged DIC axial strain across elastic load levels')
        style_axis(ax, x_ticks=5, y_ticks=4)
        ax.yaxis.set_major_locator(FixedLocator([0.4, 0.8, 1.2, 1.6]))
        ax.legend(frameon=False, loc='lower center', ncol=2, fontsize=7.5, columnspacing=1.4, handlelength=2.0)

        stem = output_dir / 'multistage_axial_strain'
        save_figure(fig, stem, fixed_canvas=True)
        plt.close(fig)

    return {'figure': stem.with_suffix('.pdf')}
