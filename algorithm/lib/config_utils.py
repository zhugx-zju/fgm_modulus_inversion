"""Explicit configuration and frozen preparation location."""

from pathlib import Path
import importlib
import importlib.util
import json
from types import SimpleNamespace


def configuration_fingerprint(configuration) -> str:
    from .run_layout import configuration_hash
    return configuration_hash(configuration)


def load_python_configuration(name: str):
    """Read the saved user file afresh, including repeated runs in one IDE."""
    if not name.endswith('.py'):
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None or not spec.origin.endswith('.py'):
            raise ValueError(f'Cannot locate Python configuration: {name}')
        name = spec.origin
    path = Path(name).resolve()
    spec = importlib.util.spec_from_file_location('dic_case_user_config', path)
    if spec is None or spec.loader is None:
        raise ValueError(f'Cannot load Python configuration: {path}')
    configuration = importlib.util.module_from_spec(spec)
    exec(compile(path.read_bytes(), str(path), 'exec'), vars(configuration))
    return configuration


def configure_dic_adjoint_acquisition(configuration, acquisition, *, frame_count=None):
    """Resolve one acquisition from recorded force and the same original DIC frames."""
    import numpy as np
    from .experiment_data import file_sha256, select_maximum_load_frames
    from .tensile_calibration import read_blocks

    selection = configuration.dic_export_selection.copy()
    if frame_count is not None:
        selection['frame_count'] = int(frame_count)
    available = selection['clock_offsets_s'].keys() | selection['camera_entry_seeds_s'].keys()
    if acquisition not in available:
        matches = sorted(name for name in available if name.split('/', 1)[0] == acquisition)
        if len(matches) == 1:
            acquisition = matches[0]
        else:
            raise ValueError(f'Unknown DIC acquisition: {acquisition}')
    for key in ('clock_offsets_s', 'camera_entry_seeds_s', 'machine_entry_seeds_s'):
        selection[key] = {name: value for name, value in selection[key].items() if name == acquisition}
    (summary,), requests = select_maximum_load_frames(selection)
    rows = [row for row in requests if row['within_peak_tolerance']]
    missing = [row['stage'] for row in rows if row['export_needed']]
    if missing:
        raise ValueError(f'{acquisition}: missing peak-window full-field original stages {missing}')
    stages = [row['stage'] for row in rows]
    if stages != list(range(stages[0], stages[-1] + 1)):
        raise ValueError(f'{acquisition}: the peak-window original stages are not contiguous')
    folder = selection['root'] / acquisition
    force_file = folder / selection.get('force_filename_overrides', {}).get(acquisition, selection['force_filename'])
    force_block, = read_blocks(force_file)
    if file_sha256(force_file) != summary['input_sha256'][str(force_file)]:
        raise RuntimeError(f'{acquisition}: force workbook changed during input preparation')
    reference = float(force_block[0, 1])
    frame_forces = [dict(original_stage=row['stage'], raw_force_N=float(row['paired_raw_force_N']),
                         net_force_N=float(row['paired_raw_force_N']) - reference,
                         raw_force_bounds_N=[float(row['raw_force_min_N']), float(row['raw_force_max_N'])],
                         fullfield_sha256=row['matched_fullfield_sha256']) for row in rows]
    if any(frame['net_force_N'] <= 0 for frame in frame_forces):
        raise ValueError(f'{acquisition}: matched frame has a nonpositive net tensile force')

    settings = configuration.dic_adjoint_acquisitions
    specimen = acquisition.split('/', 1)[0].split('_light', 1)[0]
    note = ('Recorded synchronized frame force minus this acquisition’s first machine force reading. '
            'Record-start reference alignment follows the prior project assumption.')
    cfg = SimpleNamespace(**vars(configuration))
    cfg.DATASET_ID = cfg.DATASET_NAME = cfg.CASE_ID = specimen
    cfg.DIC_DIRECTORY, cfg.FRAME_RANGE = folder, (stages[0], stages[-1])
    cfg.FORCE_FILE, cfg.TIMING_FILE = force_file, folder / selection['displacement_filename']
    cfg.FORCE_REFERENCE_NOTE, cfg.FORCE_ASSUMED = note, True
    measured_widths = settings.get('measured_load_section_widths_mm', {})
    cfg.LOAD_SECTION_WIDTH = float(measured_widths.get(acquisition, cfg.SPECIMEN_GEOMETRY['gauge_width']))
    cfg.LOAD_SECTION_WIDTH_SOURCE = ('measured_specimen_gauge_width' if acquisition in measured_widths
                                     else 'nominal_specimen_gauge_width')
    cfg.PLATFORMS = {'observation_1': dict(
        folder=folder, stages=cfg.FRAME_RANGE,
        stage_files={str(row['stage']): row['matched_fullfield'] for row in rows},
        reference_tolerance_mm=settings['reference_coordinate_tolerance_mm'],
        force_N=float(np.mean([frame['net_force_N'] for frame in frame_forces])),
        reference_force_N=reference, force_note=note, frame_force_pairing=frame_forces)}
    cfg.MESH_SOURCE = 'network_density'
    cfg.CALIBRATION_CSV = settings.get('calibration_by_specimen', {}).get(specimen, settings['calibration'])
    cfg.CALIBRATION_COMPARISON_ENABLED = True
    cfg.REGION_INFILL_PERCENT = settings['infill_by_specimen'][specimen]
    cfg.REGION_BOUNDARIES_CENTERED_X = cfg.REGION_BOUNDARIES_MANUFACTURING_X
    cfg.REGISTRATION = dict(cfg.REGISTRATION, note='Original +Y is axial; use the DIC ROI center without rescaling.')
    return cfg


def prepared_input(path: Path | None, config: str) -> Path:
    """Configuration locates a case; scientific inputs still come from frozen step 1."""
    if path is not None:
        return path.resolve()
    cfg = load_python_configuration(config)
    from .run_layout import find_prepared
    source = find_prepared(cfg)
    record = source/'run_metadata.json'
    if not record.exists():
        raise FileNotFoundError(f'Prepared data not found: {source}. Run step 1 first or specify --input.')
    metadata = json.loads(record.read_text(encoding='utf-8'))
    fingerprint = metadata.get('requested_configuration_sha256')
    if hasattr(cfg, 'DATA_MODE') and fingerprint != configuration_fingerprint(cfg):
        raise ValueError(
            'Current configuration differs from step 1. Re-run step 1 for a new run, '
            'or pass --input explicitly to reuse an existing prepared directory.')
    frozen = metadata['configuration']
    mode = frozen.get('DATA_MODE', 'dic')
    print(f"Prepared input: data={mode}, mesh={frozen.get('MESH_SOURCE')}, "
          f"regularization={frozen['REGULARIZATION_MODE']}\nLocation: {source}")
    return source
