"""Strict DIC platform import and independent tensile-calibration adapters."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .io_utils import read_dic_csv, remove_duplicate_grid_points


@dataclass(frozen=True)
class DICPlatform:
    """Reference coordinates and time-mean displacements, all in export units."""

    coordinates: np.ndarray
    displacement: np.ndarray
    temporal_std: np.ndarray
    grid_ids: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class DICFrameSeries:
    """Matched reference points and displacements with shape (frames, points, 2)."""

    coordinates: np.ndarray
    frame_displacements: np.ndarray
    grid_ids: np.ndarray
    metadata: dict


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _fit_hold_entry(time, values, seed, *, half_widths, search_half_width):
    """Continuous two-line least squares, following the archived DIC timing analysis."""
    keep = (time >= seed - half_widths[0]) & (time <= seed + half_widths[1])
    time, values = time[keep], values[keep]
    knots = seed + np.arange(-round(100 * search_half_width),
                             round(100 * search_half_width) + 1) / 100
    best, residual = None, np.inf
    for knot in knots:
        if np.sum(time < knot) < 3 or np.sum(time > knot) < 3:
            continue
        dt = time - knot
        design = np.column_stack((np.ones(len(time)), dt, np.maximum(dt, 0.)))
        intercept, slope, slope_change = np.linalg.lstsq(design, values, rcond=None)[0]
        error = np.sum((values - design @ [intercept, slope, slope_change]) ** 2)
        if error < residual:
            best, residual = (knot, slope, slope + slope_change), error
    if best is None or best[0] in (knots[0], knots[-1]):
        raise ValueError(f'Hold transition is unresolved near {seed:g} s')
    return best


def _match_fullfield_exports(folder, trace, tolerance):
    """Map contiguous export batches by both DY traces, regardless of local frame numbers."""
    matches = {}
    point_ids = None
    directories = [folder, *(path for path in folder.rglob('*') if path.is_dir())]
    for directory in sorted(directories, key=lambda path: (path.name.startswith('export_'), path)):
        files = sorted(path for path in directory.glob('stage_*.csv')
                       if re.fullmatch(r'stage_\d+(?:\.comdat)?_comdata\.csv', path.name))
        if not files:
            continue
        local_stages = [int(re.match(r'stage_(\d+)', path.name)[1]) for path in files]
        if local_stages != list(range(local_stages[0], local_stages[0] + len(files))):
            raise ValueError(f'{directory}: place each contiguous full-field export in its own directory')
        points = []
        for path in files:
            raw = read_dic_csv(path).dropna(subset=['grid_row', 'grid_col', 'DY'])
            unique = remove_duplicate_grid_points(raw)
            points.append(unique.set_index(['grid_row', 'grid_col']).DY)
        table = pd.concat(points, axis=1, join='inner')
        dy = table.to_numpy()
        if len(files) > len(trace):
            raise ValueError(f'{directory}: more full-field files than DIC trace frames')
        windows = np.lib.stride_tricks.sliding_window_view(trace, len(files), axis=0)
        candidates = []
        declared = re.fullmatch(r'export_(\d+)', directory.name)
        if declared:
            first = int(declared[1])
            if first >= len(windows):
                raise ValueError(f'{directory}: declared original start frame is outside the DIC trace')
            starts = [(first, windows[first])]
        else:
            starts = enumerate(windows)
        for first, window in starts:
            if point_ids is not None:
                if set(point_ids).issubset(table.index) and np.allclose(
                        table.loc[list(point_ids)].to_numpy(), window, rtol=0, atol=tolerance + 1e-12):
                    candidates.append(first)
                continue
            close = np.all(np.abs(dy[:, None, :] - window) <= tolerance + 1e-12, axis=2)
            if np.all(close.any(axis=0)) and np.count_nonzero(close.any(axis=1)) >= 2:
                candidates.append(first)
        if declared and not candidates:
            raise ValueError(f'{directory}: displacement traces disagree with the declared original start frame')
        if len(candidates) != 1:
            continue
        if not declared and point_ids is None:
            window = windows[candidates[0]]
            close = np.all(np.abs(dy[:, None, :] - window) <= tolerance + 1e-12, axis=2)
            if np.all(close.sum(axis=0) == 1):
                point_ids = tuple(table.index[close.argmax(axis=0)])
        for stage, path in enumerate(files, candidates[0]):
            matches.setdefault(stage, path)
    return matches


def _pair_covered_frames(time, machine_time, force, offsets, max_gap):
    """Pair frames and bound their raw force over the full clock-offset interval."""
    offset, low, high = offsets
    paired = np.full(len(time), np.nan)
    bounds = np.full((len(time), 2), np.nan)
    for stage, camera_time in enumerate(time):
        lower, upper = camera_time + low, camera_time + high
        if lower < machine_time[0] or upper > machine_time[-1]:
            continue
        left = np.searchsorted(machine_time, lower, side='right') - 1
        right = np.searchsorted(machine_time, upper, side='left')
        if np.any(np.diff(machine_time[left:right + 1]) > max_gap + 1e-12):
            continue
        values = np.r_[np.interp([lower, upper], machine_time, force), force[left + 1:right]]
        paired[stage] = np.interp(camera_time + offset, machine_time, force)
        bounds[stage] = [values.min(), values.max()]
    return paired, bounds


def select_maximum_load_frames(settings: dict) -> tuple[list[dict], list[dict]]:
    """Prefer a recorded settled hold, otherwise select a force-covered loading end."""
    from .tensile_calibration import read_blocks

    summaries, requests = [], []
    fps, count = settings['fps'], settings['frame_count']
    if not np.isfinite(fps) or fps <= 0 or not isinstance(count, int) or count < 1:
        raise ValueError('DIC selection requires a positive frame rate and positive integer frame count')
    force_filename_overrides = settings.get('force_filename_overrides', {})
    camera_seeds = settings['camera_entry_seeds_s']
    machine_seeds = settings['machine_entry_seeds_s']
    clock_offsets = settings['clock_offsets_s']
    for name in sorted(clock_offsets.keys() | camera_seeds.keys()):
        folder = settings['root'] / name
        disp_path = folder / settings['displacement_filename']
        force_path = folder / force_filename_overrides.get(name, settings['force_filename'])
        hashes = {str(path): file_sha256(path) for path in (disp_path, force_path)}
        disp = np.loadtxt(disp_path, delimiter=',', skiprows=1, encoding='latin-1', ndmin=2)
        if (disp.shape[1] != 3 or not np.isfinite(disp).all() or
                not np.array_equal(disp[:, 0], np.arange(len(disp)))):
            raise ValueError(f'{disp_path}: expected consecutive zero-based stages and two finite DY columns')
        blocks = read_blocks(force_path)
        if len(blocks) != 1 or not np.isfinite(blocks[0]).all() or len(blocks[0]) < 8:
            raise ValueError(f'{force_path}: expected one finite machine time record')
        machine_time, force, crosshead, _ = blocks[0].T
        if np.any(np.diff(machine_time) <= 0):
            raise ValueError(f'{force_path}: machine time must be strictly increasing')

        time = disp[:, 0] / fps
        trace = disp[:, 1:3]
        if name in camera_seeds:
            dy = np.column_stack((trace, trace.mean(axis=1)))
            fits = [_fit_hold_entry(time, point, camera_seeds[name], half_widths=(6 - shift, 5 + shift),
                                    search_half_width=3.)
                    for shift in (-1., 0., 1.) for point in dy.T]
            entry, before, after = fits[5]
            entries = [fit[0] for fit in fits]
            if before <= 0 or abs(after / before) > settings['maximum_hold_slope_ratio']:
                raise ValueError(f'{folder}: final DY transition does not show a loading-to-hold slope change')
            first = int(np.ceil((entry + settings['delay_s']) * fps - 1e-8))
            last = first + count - 1
            if (last >= len(time) or time[first] < max(entries) + settings['minimum_settle_s'] or
                    time[last] > entry + settings['latest_after_entry_s']):
                raise ValueError(f'{folder}: requested settled window is outside the available DIC interval')
            machine_entries = [_fit_hold_entry(machine_time, values, machine_seeds[name],
                                               half_widths=(4., 5.), search_half_width=2.)[0]
                               for values in (force, crosshead)]
            offsets = (machine_entries[1] - entry, min(machine_entries) - max(entries),
                       max(machine_entries) - min(entries))
            selection = 'settled_hold'
        else:
            offsets = clock_offsets[name]
            selection = 'loading_end'
        offset, low, high = offsets
        if not np.isfinite(offsets).all() or not low <= offset <= high or force.max() <= 0:
            raise ValueError(f'{folder}: need a finite ordered clock-offset interval and positive force peak')
        paired, bounds = _pair_covered_frames(time, machine_time, force, offsets,
                                             settings['maximum_force_gap_s'])
        near_peak = bounds[:, 0] >= force.max() * (1 - settings['maximum_force_peak_deviation'])
        if selection == 'loading_end':
            ends = [stage for stage in np.flatnonzero(near_peak) if stage >= count - 1 and
                    np.isfinite(paired[stage - count + 1:stage + 1]).all()]
            if not ends:
                raise ValueError(f'{folder}: no near-peak end frame preceded by {count - 1} force-covered frames')
            last = int(max(ends, key=lambda stage: (paired[stage], stage)))
            first = last - count + 1
        elif not near_peak[first:last + 1].all():
            raise ValueError(f'{folder}: settled window lacks complete near-peak force coverage')
        matches = _match_fullfield_exports(folder, trace, settings['export_match_tolerance_mm'])

        if any(file_sha256(Path(path)) != digest for path, digest in hashes.items()):
            raise RuntimeError(f'{folder}: timing input changed during selection')
        summaries.append(dict(acquisition=name, stage_first=first, stage_last=last,
                              selection=selection, machine_time_offset_s=offset,
                              offset_sensitivity_s=[low, high], raw_record_peak_N=force.max(),
                              force_record_end_s=machine_time[-1],
                              paired_force_mean_N=float(paired[first:last + 1].mean()),
                              raw_force_window_bounds_N=[float(bounds[first:last + 1, 0].min()),
                                                         float(bounds[first:last + 1, 1].max())],
                              export_needed_stages=[stage for stage in range(first, last + 1) if stage not in matches],
                              status='paired_raw_force', input_sha256=hashes))
        requests.extend(dict(acquisition=name, stage=stage,
                             expected_filename=f'stage_{stage:05d}.comdat_comdata.csv',
                             camera_time_s=time[stage], paired_raw_force_N=paired[stage],
                             raw_force_min_N=bounds[stage, 0], raw_force_max_N=bounds[stage, 1],
                             within_peak_tolerance=bool(near_peak[stage]),
                             export_needed=stage not in matches, matched_fullfield=matches.get(stage, ''),
                             matched_fullfield_sha256=file_sha256(matches[stage]) if stage in matches else '')
                        for stage in range(first, last + 1))
    return summaries, requests


def load_dic_frame_series(folder: Path, first_stage: int, last_stage: int, *,
                          coordinate_state: str = 'deformed', stage_files=None,
                          reference_tolerance_mm: float = 1e-5) -> DICFrameSeries:
    """Read matched frames once, retaining all temporal samples for diagnostics."""
    if coordinate_state not in {'deformed', 'reference'}:
        raise ValueError("DIC coordinate_state must be 'deformed' or 'reference'")
    if not np.isfinite(reference_tolerance_mm) or reference_tolerance_mm < 0:
        raise ValueError('Reference coordinate tolerance must be finite and nonnegative')
    if stage_files is None:
        selected = {}
        for path in sorted(Path(folder).glob('stage_*.comdat_comdata.csv')):
            stage = int(re.search(r'stage_(\d+)', path.name).group(1))
            if first_stage <= stage <= last_stage:
                if stage in selected:
                    raise ValueError(f'Duplicate stage {stage} in {folder}')
                selected[stage] = path
    else:
        selected = {int(stage): Path(path) for stage, path in stage_files.items()}
        if len(set(selected.values())) != len(selected):
            raise ValueError(f'{folder}: multiple original stages refer to the same full-field file')
    expected = set(range(first_stage, last_stage + 1))
    if set(selected) != expected:
        raise ValueError(f'{folder}: missing stages {sorted(expected - selected.keys())}')
    frames, sources = [], []
    for stage in sorted(selected):
        path = selected[stage]
        raw = read_dic_csv(path)
        finite = raw.dropna(subset=['grid_row', 'grid_col', 'X', 'Y', 'DX', 'DY'])
        if not np.allclose(finite[['grid_row', 'grid_col']],
                           np.round(finite[['grid_row', 'grid_col']]), rtol=0, atol=0):
            raise ValueError(f'{path}: noninteger DIC grid IDs')
        unique = remove_duplicate_grid_points(finite)
        if coordinate_state == 'deformed':
            frame = unique.assign(X_ref=unique['X']-unique['DX'], Y_ref=unique['Y']-unique['DY'])
        else:
            frame = unique.assign(X_ref=unique['X'], Y_ref=unique['Y'])
        frame = frame.set_index(['grid_row', 'grid_col'])
        frames.append(frame)
        sources.append({'path': str(path), 'stage': stage, 'sha256': file_sha256(path),
                        'raw_rows': len(raw), 'valid_rows': len(finite),
                        'duplicates_removed': len(finite) - len(unique)})
    common = frames[0].index
    for frame in frames[1:]:
        common = common.intersection(frame.index)
    common = common.sort_values()
    if len(common) < 2:
        raise ValueError(f'{folder}: fewer than two common valid points')
    coordinates = frames[0].loc[common, ['X_ref', 'Y_ref']].to_numpy()
    for frame in frames[1:]:
        if not np.allclose(frame.loc[common, ['X_ref', 'Y_ref']], coordinates,
                           rtol=0, atol=reference_tolerance_mm):
            raise ValueError(f'{folder}: reference coordinates change across platform frames')
    displacement = np.stack([f.loc[common, ['DX', 'DY']].to_numpy() for f in frames])
    metadata = {
        'sources': sources, 'frame_count': len(frames), 'common_points': len(common),
        'valid_points_per_frame': [len(f) for f in frames],
        'reference_bounds': np.stack([coordinates.min(axis=0), coordinates.max(axis=0)]).tolist(),
        'reference_span': np.ptp(coordinates, axis=0).tolist(),
        'reference_coordinate_tolerance_mm': reference_tolerance_mm,
        'displacement_reference': 'initial_unloaded_image',
        'csv_coordinate_state': coordinate_state,
        'reference_coordinate_rule': ('[X-DX,Y-DY]' if coordinate_state == 'deformed'
                                       else '[X,Y]'),
        'noise_note': 'Temporal SD is diagnostic; frames are not assumed independent.',
    }
    return DICFrameSeries(coordinates, displacement, np.array(common.tolist()), metadata)


def load_dic_platform(folder: Path, first_stage: int, last_stage: int, *,
                      coordinate_state: str = 'deformed', stage_files=None,
                      reference_tolerance_mm: float = 1e-5) -> DICPlatform:
    """Average matched grid IDs; retain temporal SD without sqrt(frame count)."""
    series = load_dic_frame_series(folder, first_stage, last_stage,
                                   coordinate_state=coordinate_state, stage_files=stage_files,
                                   reference_tolerance_mm=reference_tolerance_mm)
    displacement = series.frame_displacements
    return DICPlatform(series.coordinates, displacement.mean(axis=0),
                       displacement.std(axis=0, ddof=1) if len(displacement) > 1
                       else np.zeros_like(series.coordinates), series.grid_ids, series.metadata)


def load_calibration(path: Path, method: str = 'independent',
                     infill_percent=(40, 50, 60, 70, 80, 90, 100)) -> pd.DataFrame:
    """Retain group SD, count and batch; do not replace groups by a fitted line."""
    table = pd.read_csv(path)
    table = table.loc[table['fit_method'] == method].sort_values('infill_percent').copy()
    selected = list(infill_percent)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Requested infill groups must be nonempty and distinct')
    table = table[table['infill_percent'].isin(selected)]
    if table['infill_percent'].duplicated().any() or set(table['infill_percent']) != set(selected):
        raise ValueError(f'Calibration must contain exactly one group per requested infill: {selected}')
    table = table.set_index('infill_percent').loc[selected].reset_index()
    if not np.all(np.isfinite(table['mean_E_MPa']) & (table['mean_E_MPa'] > 0)):
        raise ValueError('Calibration modulus must be finite and positive (MPa)')
    return table[['infill_percent', 'batch', 'n', 'mean_E_MPa', 'sd_E_MPa', 'fit_method']]


def check_platform_reference(platforms: dict[str, DICPlatform]) -> dict:
    """Check shared grid IDs against one initial reference, before registration."""
    frames = {name: pd.DataFrame(platform.coordinates,
                                index=pd.MultiIndex.from_arrays(platform.grid_ids.T))
              for name, platform in platforms.items()}
    if not frames:
        return {}
    first_name = next(iter(frames))
    first = frames[first_name]
    report = {}
    for name, frame in frames.items():
        common = first.index.intersection(frame.index)
        difference = (frame.loc[common].to_numpy() - first.loc[common].to_numpy())
        max_error = float(np.max(np.abs(difference))) if len(common) else None
        if max_error is not None and max_error > 1e-5:
            raise ValueError(f'{name}: shared reference grid differs from {first_name}; '
                             'check coordinate_state and initial reference image')
        report[name] = {'reference_platform': first_name, 'common_grid_points': len(common),
                        'max_coordinate_difference_export_units': max_error}
    return report


def dic_roi_mask(coordinates: np.ndarray, length: float, width: float) -> np.ndarray:
    """Admit boundary roundoff using the Q4 observation operator's tolerance."""
    tol = 1e-9 * max(length, width, 1.) + 1e-12
    return ((coordinates[:, 0] >= -tol) & (coordinates[:, 0] <= length + tol) &
            (coordinates[:, 1] >= -tol) & (coordinates[:, 1] <= width + tol))
