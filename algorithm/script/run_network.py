"""Inspect active sources and run U-Net data, training, evaluation, and plotting workflows."""
import _bootstrap
import argparse
import ast
import json
from pathlib import Path
from lib.run_layout import active_source_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--syntax-only', action='store_true')
    parser.add_argument('--network-mesh', action='store_true',
                        help='Inspect the density-based network grid without training or inversion')
    parser.add_argument('--network-data', action='store_true',
                        help='Inspect dataset splits and one prepared batch per split')
    parser.add_argument('--network-train', action='store_true', help='Train a U-Net using NETWORK_TRAIN')
    parser.add_argument('--network-evaluate', action='store_true',
                        help='Evaluate paired checkpoints and noise levels on a dataset split')
    parser.add_argument('--modulus-range', type=Path, metavar='CHECKPOINT',
                        help='Evaluate Equiv-Noisy on finite-element cases across modulus and load ranges')
    parser.add_argument('--replot-modulus-range', type=Path, metavar='DIRECTORY',
                        help='Replot the modulus-range comparison from saved fields')
    parser.add_argument('--training-manifest', type=Path,
                        help='Hash-matched dataset manifest when the checkpoint lacks embedded protocol metadata')
    parser.add_argument('--no-plots', action='store_true', help='Skip figure generation after computation')
    parser.add_argument('--replot-training', type=Path, help='Replot saved training history curves')
    parser.add_argument('--replot-evaluation', type=Path, nargs='+', metavar='DIRECTORY',
                        help='Replot one or more saved evaluations without network/FE calculations')
    parser.add_argument('--checkpoint', nargs=2, action='append', metavar=('RUN_ID', 'PATH'),
                        help='Unique run ID and checkpoint path')
    parser.add_argument('--split', choices=('val', 'test'), help='Evaluation split')
    parser.add_argument('--modulus-scale', choices=('global', 'apparent'),
                        help='Scale used for the nodal modulus target during training')
    parser.add_argument('--train-noise-levels', nargs='+', type=float, metavar='PERCENT',
                        help='Online training noise levels; validation for checkpoint selection stays clean')
    parser.add_argument('--compare-mse-variants', action='store_true',
                        help='Evaluate paired MSE scaling and training-noise variants')
    parser.add_argument('--noise-levels', nargs='+', type=float)
    parser.add_argument('--field-sample', nargs='+', type=int,
                        help='Sample IDs for spatial field plots')
    parser.add_argument('--evaluation-samples', nargs='+', type=int)
    parser.add_argument('--include-adjoint', action='store_true')
    parser.add_argument('--include-apparent-reference', action='store_true',
                        help='Evaluate the uniform field E(x,y)=E_eq alongside the checkpoints')
    parser.add_argument('--gamma', type=float)
    parser.add_argument('--gamma-source', type=str)
    parser.add_argument('--output', type=Path, help='Output directory for training or evaluation')
    parser.add_argument('--epochs', type=int, help='Training epoch budget')
    parser.add_argument('--dataset-root', type=Path, help='Dataset directory for loading, training or evaluation')
    parser.add_argument('--length-mm', type=float, help='Network domain length; defaults to GEO_L')
    parser.add_argument('--width-mm', type=float, help='Network domain width; defaults to GEO_H')
    args = parser.parse_args()

    replot = args.replot_training is not None or args.replot_evaluation is not None
    modulus_range = args.modulus_range is not None
    if sum((args.syntax_only, args.network_mesh, args.network_data, args.network_train,
            args.network_evaluate, replot, modulus_range, args.replot_modulus_range is not None)) > 1:
        parser.error('Choose a single syntax, mesh, data, training, evaluation or replot mode')
    if args.training_manifest is not None and not modulus_range:
        parser.error('--training-manifest requires --modulus-range')
    if args.no_plots and not (args.network_train or args.network_evaluate or modulus_range):
        parser.error('--no-plots requires training or evaluation')
    if args.dataset_root is not None and not (args.network_data or args.network_train or args.network_evaluate):
        parser.error('--dataset-root requires data, training or evaluation')
    if args.output is not None and not (args.network_train or args.network_evaluate or modulus_range):
        parser.error('--output requires training or evaluation')
    if args.epochs is not None and not args.network_train:
        parser.error('--epochs requires --network-train')
    if (args.modulus_scale is not None or args.train_noise_levels is not None) and not args.network_train:
        parser.error('--modulus-scale and --train-noise-levels require --network-train')
    if args.compare_mse_variants and (not args.network_evaluate or not args.checkpoint or args.include_adjoint):
        parser.error('--compare-mse-variants requires explicit checkpoints without --include-adjoint')
    if args.field_sample is not None and not (args.network_evaluate or args.replot_evaluation):
        parser.error('--field-sample requires --network-evaluate or --replot-evaluation')
    if (any(x is not None for x in (args.checkpoint, args.noise_levels, args.evaluation_samples,
                                    args.gamma, args.gamma_source, args.split))
            or args.include_adjoint or args.include_apparent_reference):
        if not args.network_evaluate:
            parser.error('Evaluation options require --network-evaluate')
    if not args.network_mesh and (args.length_mm is not None or args.width_mm is not None):
        parser.error('--length-mm and --width-mm require --network-mesh')

    root = _bootstrap.ALGORITHM_ROOT
    sources = active_source_files(root)
    for p in sources:
        tree = ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p))
        if p.parent != root / 'script':
            for n in tree.body:
                if isinstance(n, ast.If) and '__name__' in ast.unparse(n.test):
                    raise ValueError(f'Executable entry point outside script/: {p}')
    print(f'Syntax checked: {len(sources)}')

    if args.replot_modulus_range is not None:
        import config
        from lib.results_io import plot_modulus_range
        plot_modulus_range(args.replot_modulus_range, config)
        print(args.replot_modulus_range.resolve() / 'figures')
        return

    if modulus_range:
        import config
        import torch
        from igfe_unet.model.test import run_modulus_range
        torch.set_num_threads(config.NETWORK_TRAIN['cpu_threads'])
        output = args.output or config.NETWORK_MODULUS_RANGE['output']
        result = run_modulus_range(
            config, args.modulus_range, output,
            training_manifest=args.training_manifest, plots=not args.no_plots)
        print(json.dumps(dict(output=str(output.resolve()), status=result['status']), indent=2))
        return

    if replot:
        import config
        if args.replot_training is not None:
            from igfe_unet.model.train import plot_training
            plot_training(args.replot_training, config)
            print(args.replot_training.resolve() / 'figures')
        if args.replot_evaluation is not None:
            from igfe_unet.model.test import plot_evaluation
            for directory in args.replot_evaluation:
                plot_evaluation(directory, config, sample_ids=args.field_sample)
                print(directory.resolve() / 'figures')
        return

    if args.network_evaluate:
        import config
        from types import SimpleNamespace
        import torch
        from igfe_unet.model.test import Testing
        data = dict(config.NETWORK_DATA)
        evaluation = dict(config.NETWORK_EVALUATION)
        if args.dataset_root is not None:
            data['dataset_root'] = args.dataset_root
        if args.checkpoint:
            if len({k for k, _ in args.checkpoint}) != len(args.checkpoint):
                parser.error('Duplicate checkpoint labels')
            evaluation['checkpoints'] = dict(args.checkpoint)
        if args.split is not None:
            evaluation['split'] = args.split
        for key, value in (('noise_levels', args.noise_levels), ('field_sample_ids', args.field_sample),
                           ('sample_ids', args.evaluation_samples), ('adjoint_gamma', args.gamma),
                           ('adjoint_gamma_source', args.gamma_source)):
            if value is not None:
                evaluation[key] = value
        if args.include_adjoint:
            evaluation['include_adjoint'] = True
        if args.include_apparent_reference:
            evaluation['include_apparent_reference'] = True
        if args.compare_mse_variants:
            evaluation['compare_mse_variants'] = True
        cfg = SimpleNamespace(**{k: v for k, v in vars(config).items() if k.isupper()})
        cfg.NETWORK_DATA = data
        cfg.NETWORK_EVALUATION = evaluation
        torch.set_num_threads(config.NETWORK_TRAIN['cpu_threads'])
        output = args.output or evaluation['output']
        record = Testing(cfg).run(output, plots=not args.no_plots)
        print(json.dumps(dict(output=str(output.resolve()), status=record['status'], rows=record['rows']), indent=2))
        return

    if args.network_train:
        import config
        from types import SimpleNamespace
        import torch
        from igfe_unet.model.train import Training, plot_training
        data = dict(config.NETWORK_DATA)
        if args.dataset_root is not None:
            data['dataset_root'] = args.dataset_root
        if args.train_noise_levels is not None:
            data['train_noise_levels'] = tuple(args.train_noise_levels)
        cfg = SimpleNamespace(**{k: v for k, v in vars(config).items() if k.isupper()})
        cfg.NETWORK_DATA = data
        cfg.NETWORK_TRAIN = dict(config.NETWORK_TRAIN)
        if args.modulus_scale is not None:
            cfg.NETWORK_TRAIN['modulus_scale'] = args.modulus_scale
        torch.set_num_threads(config.NETWORK_TRAIN['cpu_threads'])
        output = args.output or config.NETWORK_TRAIN['output']
        epochs = config.NETWORK_TRAIN['epochs'] if args.epochs is None else args.epochs
        record = Training(cfg).run_train(output, epochs=epochs)
        if not args.no_plots:
            plot_training(output, cfg)
        print(json.dumps(dict(
            output=str(output.resolve()), status=record['status'],
            selected_epoch=record['selected_epoch'], validation_mae_MPa=record['validation_mae_MPa'],
        ), indent=2))
        return

    if args.network_data:
        import config
        from types import SimpleNamespace
        from igfe_unet.utils.utils_training import load_grid_data
        settings = dict(config.NETWORK_DATA)
        if args.dataset_root is not None:
            settings['dataset_root'] = args.dataset_root
        loaders = load_grid_data(SimpleNamespace(NETWORK_DATA=settings, NETWORK_TRAIN=config.NETWORK_TRAIN))
        summaries = {}
        for split, loader in loaders.items():
            batch = next(iter(loader))
            summaries[split] = dict(
                samples=len(loader.dataset), batches=len(loader),
                device=str(batch['input'].device),
                shapes=len(loader.dataset.shape_indices),
                input=list(batch['input'].shape),
                output=list(batch['output'].shape),
                conditions=list(batch['conditions'].shape),
            )
        print(json.dumps(summaries, indent=2))
        return

    if args.network_mesh:
        import config
        from fgm_asm.mesh import MeshInfo
        length = config.GEO_L if args.length_mm is None else args.length_mm
        width = config.GEO_H if args.width_mm is None else args.width_mm
        try:
            mesh = MeshInfo.from_density(length, width, **config.NETWORK_MESH)
        except ValueError as exc:
            parser.error(str(exc))
        shapes = [[mesh.nods_y, mesh.nods_x]]
        for _ in range(config.NETWORK_MESH['pooling_stages']):
            shapes.append([size // 2 for size in shapes[-1]])
        print(json.dumps(dict(
            length_mm=mesh.geo_l, width_mm=mesh.geo_h,
            aspect_ratio=mesh.geo_l / mesh.geo_h,
            mesh_settings=config.NETWORK_MESH,
            elements_xy=[mesh.nel_x, mesh.nel_y],
            nodes_xy=[mesh.nods_x, mesh.nods_y],
            spacing_mm_xy=[mesh.el, mesh.eh],
            actual_density_xy=[mesh.nel_x / mesh.geo_l, mesh.nel_y / mesh.geo_h],
            encoder_shapes_yx=shapes,
        ), indent=2))
        return


if __name__ == '__main__':
    main()
