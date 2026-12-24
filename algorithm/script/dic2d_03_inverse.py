"""Step 3: free 2D DIC inversion and held-out prediction; no calibrated forward fit."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap


import argparse
import json
from pathlib import Path

from lib.config_utils import prepared_input, load_python_configuration
from lib.dic_case_workflow import inverse_dic, plot_saved_stage, resume_l_curve
from lib.run_layout import publish_stage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='prepared directory; omit only when exactly one matching prepared run exists')
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT / 'config.py'), help='User configuration; verified against frozen step-1 inputs')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plot-only', action='store_true', help='Redraw saved fields only; no inversion')
    parser.add_argument('--resume', action='store_true', help='Recover unresolved scan line searches within the original remaining budget')
    args = parser.parse_args(argv)
    if args.resume and args.plot_only:
        parser.error('--resume and --plot-only are mutually exclusive')
    source = prepared_input(args.input, args.config)
    output = args.output or source.parent/'adjoint_inverse'
    cfg = load_python_configuration(args.config)
    if args.plot_only or args.resume:
        saved = json.loads((output/'run_metadata.json').read_text(encoding='utf-8'))['configuration']
    else:
        ranges = getattr(cfg, 'DIC_GAMMA_CANDIDATES_BY_ACQUISITION', {})
        if ranges:
            case_id = json.loads((source/'run_metadata.json').read_text(encoding='utf-8'))['case_id']
            cfg.GAMMA_CANDIDATES = ranges.get(case_id, cfg.GAMMA_CANDIDATES)
        saved = vars(cfg)
    stopping = f"FTOL={saved['FTOL']:g}, GTOL={saved['GTOL']:g}"
    print(f"Saved solver settings: {stopping}; "
          f"regularization={saved['REGULARIZATION_MODE']}; gamma selection=L-curve; "
          f"{len(saved['GAMMA_CANDIDATES'])} candidates, "
          f"[{min(saved['GAMMA_CANDIDATES']):g}, {max(saved['GAMMA_CANDIDATES']):g}]")
    if args.resume:
        result = resume_l_curve(source, output)
    else:
        result = plot_saved_stage(output, source) if args.plot_only else inverse_dic(source, output, solver_configuration=cfg)
    print('Inverse:', result['status'], output.resolve())
    publish_stage(source.parent, 'adjoint_inverse', output, result)
    print('Figures directory:', output.resolve())
    if result['status'] != 'computed':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
