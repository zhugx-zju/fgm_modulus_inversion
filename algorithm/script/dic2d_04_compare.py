"""Step 4: compare saved DIC, forward and inverse results; no recomputation."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap


import argparse
import json
from pathlib import Path

from lib.config_utils import prepared_input
from lib.dic_case_workflow import compare_dic_results
from lib.run_layout import publish_stage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='prepared directory; omit only when exactly one matching prepared run exists')
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT / 'config.py'), help='User configuration; verified against frozen step-1 inputs')
    parser.add_argument('--forward', type=Path)
    parser.add_argument('--inverse', type=Path)
    parser.add_argument('--bar1d', type=Path, required=True, help='Matching fullpoint or centerline 1D bar inversion directory')
    parser.add_argument('--output', type=Path)
    drawing = parser.add_mutually_exclusive_group()
    drawing.add_argument('--no-plots', action='store_true')
    drawing.add_argument('--plot-only', action='store_true', help='Refresh plots from the saved comparison; no numerical changes')
    args = parser.parse_args(argv)
    source = prepared_input(args.input, args.config)
    root = source.parent
    bar_metadata = json.loads((args.bar1d/'run_metadata.json').read_text(encoding='utf-8'))
    mode = bar_metadata.get('observation_sampling', {}).get('mode', 'fullpoint')
    stage = f'comparison_{mode}'
    output = args.output or root/stage
    result = compare_dic_results(source, args.forward or root/'forward_calibrated',
                                  args.inverse or root/'adjoint_inverse', output, plots=not args.no_plots,
                                  plot_only=args.plot_only, bar1d=args.bar1d)
    print('Comparison:', result['status'], output.resolve())
    publish_stage(root, stage, output, result)
    print('Figures directory:', output.resolve())
    print(f'bar1d_plane2d_{mode}_comparison.png / .pdf')
    print('plane2d_reconstruction_fields.png / .pdf')


if __name__ == '__main__':
    main()
