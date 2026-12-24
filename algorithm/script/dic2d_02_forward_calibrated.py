"""Step 2: independent calibrated forward problem, using frozen step-1 inputs."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap


import argparse
from pathlib import Path

from lib.config_utils import prepared_input
from lib.dic_case_workflow import forward_calibrated, plot_saved_stage
from lib.run_layout import publish_stage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='prepared directory; omit only when exactly one matching prepared run exists')
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT / 'config.py'), help='User configuration; verified against frozen step-1 inputs')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plot-only', action='store_true', help='Redraw saved fields only; no FE solve')
    args = parser.parse_args(argv)
    source = prepared_input(args.input, args.config)
    output = args.output or source.parent/'forward_calibrated'
    result = plot_saved_stage(output, source) if args.plot_only else forward_calibrated(source, output)
    print('Forward:', result['status'], output.resolve())
    publish_stage(source.parent, 'forward_calibrated', output, result)
    print('Figures directory:', output.resolve())


if __name__ == '__main__':
    main()
