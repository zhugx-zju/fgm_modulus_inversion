"""Step 1: prepare DIC displacement observations and loading metadata."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

import argparse
from pathlib import Path

from lib.config_utils import load_python_configuration
from lib.dic_case_workflow import plot_saved_stage, prepare_dic
from lib.run_layout import publish_stage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT / 'config.py'),
                        help='Python module or .py path')
    parser.add_argument('--output', type=Path, help='Override prepared directory')
    parser.add_argument('--calibration', type=Path,
                        help='Calibration fit directory or group_summary.csv for regional reference')
    parser.add_argument('--acquisition', help='Configured DIC acquisition name')
    parser.add_argument('--frame-count', type=int,
                        help='Number of peak-load frames to average (1 for single peak-load frame; default from config)')
    parser.add_argument('--plot-only', action='store_true',
                        help='Redraw saved fields only; do not reread raw CSV')
    args = parser.parse_args(argv)
    cfg = load_python_configuration(args.config)
    if args.acquisition:
        if args.calibration:
            parser.error('The acquisition uses its configured calibration')
        from lib.config_utils import configure_dic_adjoint_acquisition
        cfg = configure_dic_adjoint_acquisition(cfg, args.acquisition, frame_count=args.frame_count)
    if args.calibration:
        from lib.calibration_reference import configure_calibration_reference
        cfg = configure_calibration_reference(cfg, args.calibration)
    if args.output:
        output = args.output
    elif args.plot_only:
        from lib.run_layout import find_prepared
        output = find_prepared(cfg)
    else:
        from lib.run_layout import allocate_run
        cfg, run_root = allocate_run(cfg, 'dic2d')
        output = run_root / 'prepared'
    result = plot_saved_stage(output) if args.plot_only else prepare_dic(cfg, output)
    print('Preparation:', result['status'], output.resolve())
    publish_stage(output.parent, 'prepared', output, result)
    if result['status'] == 'needs_registration':
        raise SystemExit(3)


if __name__ == '__main__':
    main()
