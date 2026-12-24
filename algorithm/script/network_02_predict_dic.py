"""Predict modulus from prepared DIC observations or replot saved fields."""
import _bootstrap
import argparse
from pathlib import Path
from types import SimpleNamespace

from lib.config_utils import load_python_configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT / 'config.py'))
    parser.add_argument('--input', type=Path, help='Prepared DIC directory')
    parser.add_argument('--checkpoint', type=Path, help='Trained U-Net model.pt')
    parser.add_argument('--training-manifest', type=Path,
                        help='Hash-matched manifest for checkpoints lacking embedded protocol metadata')
    parser.add_argument('--observation', help='Observation identifier')
    parser.add_argument('--output', type=Path, help='Output directory for prediction or replot')
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--adjoint', type=Path, help='Saved adjoint result from the same preparation')
    comparison.add_argument('--matched-adjoint', action='store_true',
                            help='Run H1 adjoint inversion on the same interpolated DIC grid')
    parser.add_argument('--gamma', type=float)
    parser.add_argument('--gamma-source')
    parser.add_argument('--no-forward', action='store_true')
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--plot-only', type=Path,
                        help='Replot a saved prediction without loading weights or running FE')
    parser.add_argument('--adjoint-reference', type=Path,
                        help='For --plot-only, a separate run containing paired adjoint fields')
    args = parser.parse_args()

    if args.adjoint_reference is not None and args.plot_only is None:
        parser.error('--adjoint-reference requires --plot-only')
    cfg = load_python_configuration(args.config)
    if args.plot_only is not None:
        if (any(v is not None for v in (args.input, args.checkpoint, args.training_manifest,
                                        args.observation, args.adjoint, args.gamma, args.gamma_source))
                or args.matched_adjoint or args.no_forward or args.no_plots):
            parser.error('--plot-only is separate from prediction options')
        from lib.dic_preprocessing import plot_network_dic_prediction
        plot_network_dic_prediction(args.plot_only, cfg, adjoint_reference=args.adjoint_reference, output=args.output)
        print('Result figures:', (args.output or args.plot_only).resolve() / 'figures')
        return

    settings = dict(cfg.NETWORK_EXPERIMENT)
    for key, value in [
        ('prepared', args.input), ('checkpoint', args.checkpoint),
        ('training_manifest', args.training_manifest), ('observation', args.observation),
        ('output', args.output), ('adjoint', args.adjoint),
        ('adjoint_gamma', args.gamma), ('adjoint_gamma_source', args.gamma_source),
    ]:
        if value is not None:
            settings[key] = value
    if args.matched_adjoint:
        settings['matched_adjoint'] = True
    if args.no_forward:
        settings['forward_check'] = False
    if settings['prepared'] is None or settings['checkpoint'] is None:
        parser.error('Specify prepared DIC and checkpoint with --input/--checkpoint or NETWORK_EXPERIMENT')
    if (args.gamma is not None or args.gamma_source is not None) and not settings['matched_adjoint']:
        parser.error('--gamma and --gamma-source require --matched-adjoint')

    prepared = Path(settings['prepared']).resolve()
    output = settings['output']
    if output is None:
        run_id = Path(settings['checkpoint']).resolve().parent.name
        style = getattr(cfg, 'NETWORK_SCALING_NOISE_PLOT_STYLES', {}).get(run_id)
        name = style['label'].replace('–', '_').lower() if style else 'unet'
        output = prepared.parent / 'network_prediction' / name

    resolved = SimpleNamespace(**vars(cfg))
    resolved.NETWORK_EXPERIMENT = settings
    import torch
    from lib.dic_case_workflow import predict_dic_network
    torch.set_num_threads(cfg.NETWORK_TRAIN['cpu_threads'])
    record = predict_dic_network(resolved, prepared, settings['checkpoint'], output, plots=not args.no_plots)
    if Path(output).resolve().is_relative_to(prepared.parent / 'network_prediction'):
        from lib.run_layout import publish_stage
        publish_stage(prepared.parent, 'network_prediction_' + Path(output).name, Path(output), record)
    print('Prediction:', record['status'], Path(output).resolve())
    for warning in record['warnings']:
        print('Scope:', warning)
    if not args.no_plots:
        print('Result figures:', Path(output).resolve() / 'figures')


if __name__ == '__main__':
    main()
