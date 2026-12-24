"""Independent uniform-infill tensile calibration."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

import argparse
from pathlib import Path
from lib.config_utils import load_python_configuration
from lib.calibration_workflow import calibrate_material


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT / 'config.py'))
    parser.add_argument('--batch-dir', type=Path, help='Directory containing the infill folders for one batch')
    parser.add_argument('--batch-id', help='Batch label when it differs from the directory name')
    parser.add_argument('--geometry', type=Path, help='Geometry workbook for --batch-dir')
    parser.add_argument('--ignore-time-overlap-for', action='append', default=[], metavar='SPECIMEN_ID',
                        help='Discard overlapping time intervals for a named folder-mode specimen')
    args = parser.parse_args()
    cfg = load_python_configuration(args.config)
    if args.batch_dir is not None:
        if args.geometry is None:
            parser.error('--batch-dir requires --geometry')
        if not args.batch_dir.is_dir() or not args.geometry.is_file():
            parser.error('--batch-dir and --geometry must point to existing inputs')
        cfg.CALIBRATION_ROOT = args.batch_dir.resolve()
        cfg.CALIBRATION_GEOMETRY = args.geometry.resolve()
        cfg.CALIBRATION_INPUT_MODE = 'folders'
        cfg.CALIBRATION_BATCH = args.batch_id or cfg.CALIBRATION_ROOT.name
        cfg.CALIBRATION_ID = f'calibration_{cfg.CALIBRATION_BATCH}'
    elif args.geometry is not None or args.batch_id is not None:
        parser.error('--geometry and --batch-id require --batch-dir')
    if args.ignore_time_overlap_for:
        if cfg.CALIBRATION_INPUT_MODE != 'folders':
            parser.error('--ignore-time-overlap-for requires folder-mode inputs')
        cfg.CALIBRATION_IGNORE_TIME_OVERLAP_FOR = args.ignore_time_overlap_for
    if getattr(cfg, 'CALIBRATION_INPUT_MODE', 'manifest') == 'manifest' and not cfg.CALIBRATION_MANIFEST.is_file():
        raise FileNotFoundError(f'Calibration specimen manifest is required: {cfg.CALIBRATION_MANIFEST}')
    from types import SimpleNamespace
    from lib.run_layout import allocate_run, finalize_run
    cfg = SimpleNamespace(**vars(cfg))
    cfg.RESULTS_ROOT = cfg.CALIBRATION_ROOT / 'results'
    cfg.CALIBRATION_OUTPUT = cfg.RESULTS_ROOT
    cfg.DATASET_ID = cfg.CALIBRATION_ID
    cfg, run_root = allocate_run(cfg, 'fits')
    cfg.CALIBRATION_OUTPUT = run_root / 'fit'
    try:
        print(calibrate_material(cfg).to_string(index=False))
    except Exception as exc:
        finalize_run(run_root, 'failed', error=str(exc))
        raise
    finalize_run(run_root, 'computed', result_directory=cfg.CALIBRATION_OUTPUT)
    print('Calibration:', cfg.CALIBRATION_OUTPUT)


if __name__ == '__main__':
    main()
