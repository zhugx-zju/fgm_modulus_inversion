"""Plot width-averaged normalized DIC axial strain across multiple elastic load stages."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

import argparse
from pathlib import Path

from lib.config_utils import load_python_configuration
from lib.dic_preprocessing import plot_multistage_axial_strain


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT / 'config.py'))
    parser.add_argument('--specimen', default='central_maximum')
    parser.add_argument('--run', default='1')
    parser.add_argument('--export-subdir', default='all')
    parser.add_argument('--stages', type=int, nargs='+', default=[65, 85, 110, 131])
    parser.add_argument('--output', type=Path, help='Output directory for the multi-stage strain figure')
    args = parser.parse_args(argv)

    cfg = load_python_configuration(args.config)
    output = args.output or (cfg.RESULTS_ROOT / 'dic_experiment' / args.specimen / 'comparison' / 'figures')
    result = plot_multistage_axial_strain(
        cfg,
        output,
        specimen=args.specimen,
        run=args.run,
        export_subdir=args.export_subdir,
        stages=tuple(args.stages),
    )
    print('Multi-stage strain figure:', result['figure'].resolve())


if __name__ == '__main__':
    main()
