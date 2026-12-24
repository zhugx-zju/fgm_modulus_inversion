"""Replot saved 2D adjoint inversion results without recomputation."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

import sys
from script.dic2d_03_inverse import main as _compute_main


def main(argv=None):
    _compute_main(["--plot-only", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
