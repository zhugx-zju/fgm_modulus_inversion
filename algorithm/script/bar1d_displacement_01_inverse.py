"""1D axial bar H1 inversion: fullpoint and centerline observation protocols."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

import argparse
import json
from pathlib import Path
from lib.config_utils import load_python_configuration
from lib.bar1d_workflow import run_bar_inverse, plot_bar_results
from lib.run_layout import publish_stage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT / 'config.py'))
    parser.add_argument('--input', type=Path, help='Prepared DIC directory')
    parser.add_argument('--output', type=Path, help='1D bar output directory')
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--observations', choices=('fullpoint', 'centerline'),
                        help='Override BAR1D_OBSERVATION_MODE in config.py')
    parser.add_argument('--fixed-asm', type=Path, help='Fixed-observation ASM directory with paired figure provenance')
    args = parser.parse_args(argv)
    cfg = load_python_configuration(args.config)
    cfg.BAR1D_OBSERVATION_MODE = getattr(cfg, 'BAR1D_OBSERVATION_MODE', 'fullpoint')
    if args.observations is not None:
        cfg.BAR1D_OBSERVATION_MODE = args.observations
    if args.fixed_asm:
        from lib.bar1d_workflow import fixed_grid_comparison
        if not args.output or args.input:
            parser.error('--fixed-asm requires --output without --input')
        fixed_grid_comparison(args.fixed_asm, args.output, cfg, plot_only=args.plot_only)
        return
    overlay=getattr(cfg,'BAR1D_CALIBRATION_OVERLAY',None)
    from lib.config_utils import prepared_input
    source = prepared_input(args.input, args.config)
    scan_points=len(getattr(cfg,'BAR1D_GAMMA_CANDIDATES',cfg.GAMMA_CANDIDATES))
    stage = f'bar1d_inverse_{cfg.BAR1D_OBSERVATION_MODE}_scan{scan_points}'
    output = args.output or source.parent/stage
    if args.plot_only:
        plot_bar_results(output,calibration_overlay=overlay)
    else:
        print('Loading coordinates, displacements, and force from prepared directory; using 1D mesh/solver settings from config.py.')
        result = run_bar_inverse(source, output, cfg)
        print('1D bar:', result['status'], output.resolve())
    summary = json.loads((output/'run_metadata.json').read_text(encoding='utf-8'))
    stage = f"bar1d_inverse_{summary.get('observation_sampling', {}).get('mode', 'fullpoint')}_scan{summary['scan_point_count']}"
    parent_case = json.loads((source/'run_metadata.json').read_text(encoding='utf-8'))['case_id']
    publish_stage(source.parent, stage, output, dict(summary, case_id=parent_case))
    print('Figures directory:', output.resolve())
    print('modulus_comparison_publication.png / .pdf')
    print('axial_displacement_comparison_publication.png / .pdf')
    print('axial_displacement_relative_error_publication.png / .pdf')
    if summary['status'] != 'computed':
        raise SystemExit(2)


if __name__ == '__main__':main()
