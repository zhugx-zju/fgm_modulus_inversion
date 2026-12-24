"""Replot saved 1D/2D comparison figures without recomputation."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

import sys


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if any(argument.split('=', 1)[0] == '--saved-comparison' for argument in arguments):
        import argparse
        from pathlib import Path
        from lib.results_io import replot_experimental_curves
        parser = argparse.ArgumentParser(description='Replot saved 2x2 curves without FE evaluation')
        parser.add_argument('--saved-comparison', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args(arguments)
        result = replot_experimental_curves(args.saved_comparison, args.output)
        print('Curve figures:', args.output.resolve(), result['figures'])
        return
    from script.dic2d_04_compare import main as _compute_main
    _compute_main(["--plot-only", *arguments])


if __name__ == "__main__":
    main()
