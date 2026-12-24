"""Replot prepared DIC inputs or generate the extensometer vs. DIC comparison figure."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

import argparse
from pathlib import Path
import sys
from script.dic2d_01_prepare import main as _compute_main


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if '--extensometer-calibration' not in args:
        _compute_main(['--plot-only', *args])
        return

    from lib.config_utils import load_python_configuration
    from lib.dic_preprocessing import plot_extensometer_comparisons

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extensometer-calibration', action='store_true')
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT / 'config.py'))
    parser.add_argument('--output', type=Path, help='New directory for the comparison figures')
    options = parser.parse_args(args)
    cfg = load_python_configuration(options.config)
    output = options.output or (cfg.RESULTS_ROOT / 'dic_experiment' / 'extensometer_comparison')
    plot_extensometer_comparisons(cfg, output)
    print('Extensometer comparison figures:', output.resolve())


if __name__ == "__main__":
    main()
