"""U-Net training loop and history plotting for full-field modulus reconstruction."""
import csv
import json
import math
import sys
import time
from pathlib import Path
import torch
from lib.experiment_data import file_sha256
from lib.run_layout import active_source_files, json_value
from ..architectures.losses import deterministic_loss
from ..architectures.unet import UNet
from ..utils.utils_data import make_prediction_protocol
from ..utils.utils_training import apparent_modulus_MPa, batch_to_device, load_grid_data, resolve_device


class Training:
    def __init__(self, cfg):
        self.cfg = cfg
        network = cfg.NETWORK if hasattr(cfg, 'NETWORK') else vars(cfg)
        self.settings = dict(cfg.NETWORK_TRAIN) if hasattr(cfg, 'NETWORK_TRAIN') else vars(cfg).copy()
        self.settings.setdefault('method', 'MSE')
        self.settings.setdefault('modulus_scale', 'apparent')
        self.settings.setdefault('min_axial_strain', 1e-6)
        if self.settings['method'] != 'MSE':
            raise ValueError('Only MSE training is supported')
        if self.settings['modulus_scale'] not in ('global', 'apparent'):
            raise ValueError('Choose global or apparent modulus scaling')
        if not math.isfinite(self.settings['min_axial_strain']) or self.settings['min_axial_strain'] <= 0:
            raise ValueError('min_axial_strain must be positive and finite')
        if not math.isfinite(self.settings['learning_rate']) or self.settings['learning_rate'] <= 0:
            raise ValueError('learning_rate must be positive and finite')
        for key in ('lr_patience', 'stop_patience'):
            if isinstance(self.settings[key], bool) or not isinstance(self.settings[key], int) or self.settings[key] < 1:
                raise ValueError(f'{key} must be a positive integer')
        self.model_name = 'MSE'
        self.model_spec = dict(
            nfilters=list(network['filters_list']),
            kernel_size=network['kernel_size'],
            use_batch_norm=network['use_batch_norm'],
        )
        data = cfg.NETWORK_DATA if hasattr(cfg, 'NETWORK_DATA') else vars(cfg)
        self.data_root = Path(data['dataset_root']).resolve()
        self.dataset_hash = file_sha256(self.data_root / 'dataset_manifest.json')
        self.device = resolve_device(self.settings['device'])
        print(f'Training device: {self.device}; loading mode: {data.get("loading_mode", "resident")}')
        self.dtype = getattr(torch, data['tensor_dtype'])
        torch.manual_seed(data['seed'])
        self.net = UNet(**self.model_spec).to(device=self.device, dtype=self.dtype)

    def epoch(self, loader, optimizer=None):
        training = optimizer is not None
        self.net.train(training)
        totals = dict(loss=0.0, mae=0.0, relative_l2=0.0)
        count = 0
        with torch.set_grad_enabled(training):
            for data in loader:
                batch = (
                    data if data['input'].device == self.device and data['input'].dtype == self.dtype
                    else batch_to_device(data, self.device, dtype=self.dtype)
                )
                if training:
                    optimizer.zero_grad(set_to_none=True)
                scale = None
                if self.settings['modulus_scale'] == 'apparent':
                    ny, nx = batch['shape']
                    observed = batch['dof'].reshape(-1, ny, nx, 2).permute(0, 3, 1, 2)
                    scale = apparent_modulus_MPa(
                        observed, batch['conditions_physical'], batch['thickness_mm'],
                        self.settings['min_axial_strain']).to(dtype=self.dtype)
                    if not torch.isfinite(scale).all():
                        raise ValueError('Cannot determine equivalent modulus: check axial extension and min_axial_strain')
                prediction = self.net(batch['input'])
                losses = deterministic_loss(prediction, batch, modulus_scale_MPa=scale)
                if not all(torch.isfinite(v) for v in losses.values()):
                    raise FloatingPointError('Training produced a non-finite loss or metric')
                if training:
                    losses['loss'].backward()
                    optimizer.step()
                n = len(prediction)
                count += n
                for key, value in losses.items():
                    totals[key] += float(value.detach()) * n
        if not count:
            raise ValueError('Cannot train/evaluate an empty dataset split')
        return {key: value / count for key, value in totals.items()}

    def restore_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint.get('model_name', self.model_name) != self.model_name:
            raise ValueError('Checkpoint model name does not match MSE')
        if checkpoint['model_spec'] != self.model_spec or checkpoint['dataset_manifest_sha256'] != self.dataset_hash:
            raise ValueError('Checkpoint architecture or dataset identity does not match')
        scale_mode = self.settings['modulus_scale']
        if (checkpoint['settings'].get('modulus_scale', 'global') != scale_mode
                or (scale_mode == 'apparent' and checkpoint['settings'].get('min_axial_strain') != self.settings['min_axial_strain'])):
            raise ValueError('Checkpoint modulus scaling does not match training settings')
        manifest = json.loads((self.data_root / 'dataset_manifest.json').read_text(encoding='utf-8'))
        if checkpoint['normalization'] != manifest['normalization']:
            raise ValueError('Checkpoint normalization disagrees with dataset')
        expected_protocol = make_prediction_protocol(manifest)
        if checkpoint.get('prediction_protocol', expected_protocol) != expected_protocol:
            raise ValueError('Checkpoint prediction definitions disagree with training data')
        self.net.load_state_dict(checkpoint['model'])
        self.net.eval()
        return checkpoint

    def run_train(self, output, *, epochs=None, loaders=None):
        settings = self.settings
        epochs = settings['epochs'] if epochs is None else epochs
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError('epochs must be a positive integer')
        loaders = load_grid_data(self.cfg, splits=('train', 'val')) if loaders is None else loaders
        output = Path(output).resolve()
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f'Refusing to overwrite training output: {output}')
        output.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((self.data_root / 'dataset_manifest.json').read_text(encoding='utf-8'))
        optimizer = torch.optim.Adam(self.net.parameters(), lr=settings['learning_rate'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=settings['lr_patience'],
            factor=0.5, min_lr=1e-6, threshold=1e-4, threshold_mode='rel')
        root = Path(__file__).resolve().parents[2]
        record = dict(
            status='running', model_name=self.model_name, dataset_root=str(self.data_root),
            dataset_manifest_sha256=self.dataset_hash, normalization=manifest['normalization'],
            prediction_protocol=make_prediction_protocol(manifest), model_spec=self.model_spec,
            settings=settings, epochs_requested=epochs, selection_metric='validation_mae_MPa',
            source_sha256={str(p.relative_to(root)): file_sha256(p) for p in active_source_files(root)},
            torch_version=str(torch.__version__), device=str(self.device), command=sys.argv,
            reader_settings=(self.cfg.NETWORK_DATA if hasattr(self.cfg, 'NETWORK_DATA') else vars(self.cfg)),
            resident_bytes={split: getattr(loader, 'resident_bytes', 0) for split, loader in loaders.items()},
        )
        record_path = output / 'training.json'
        label_space = 'E/E_eq from observed axial extension' if settings['modulus_scale'] == 'apparent' else 'E/E_star'
        loss_definition = f'Nodal MSE of {label_space}'

        def save_record():
            record_path.write_text(json.dumps(json_value(record), indent=2, allow_nan=False) + '\n', encoding='utf-8')

        save_record()
        started = time.perf_counter()
        stale = 0
        selected = float('inf')
        history = []
        try:
            with (output / 'history.csv').open('x', newline='', encoding='utf-8') as stream:
                writer = None
                for epoch in range(epochs):
                    loaders['train'].set_epoch(epoch)
                    train = self.epoch(loaders['train'], optimizer)
                    val = self.epoch(loaders['val'])
                    scheduler.step(val['mae'])
                    row = dict(
                        epoch=epoch + 1,
                        **{'train_' + k: v for k, v in train.items()},
                        **{'val_' + k: v for k, v in val.items()},
                        learning_rate=optimizer.param_groups[0]['lr'],
                    )
                    history.append(row)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    if val['mae'] < selected:
                        selected = val['mae']
                        stale = 0
                        torch.save(dict(
                            model=self.net.state_dict(), model_name=self.model_name,
                            optimizer=optimizer.state_dict(), epoch=epoch + 1,
                            validation_mae_MPa=selected, model_spec=self.model_spec,
                            loss_definition=loss_definition, normalization=manifest['normalization'],
                            dataset_manifest_sha256=self.dataset_hash,
                            reader_settings=json_value(record['reader_settings']),
                            prediction_protocol=json_value(record['prediction_protocol']),
                            settings=json_value(settings),
                        ), output / 'model.pt')
                    else:
                        stale += 1
                    print(f"Epoch {epoch + 1}: train={train['loss']:.6g}, val MAE={val['mae']:.6g} MPa")
                    if stale >= settings['stop_patience']:
                        break
            checkpoint = self.restore_checkpoint(output / 'model.pt')
            record.update(
                status='completed', epochs_completed=len(history), selected_epoch=checkpoint['epoch'],
                validation_mae_MPa=checkpoint['validation_mae_MPa'],
                stop_reason='validation_patience' if stale >= settings['stop_patience'] else 'epoch_budget',
                elapsed_seconds=time.perf_counter() - started,
            )
            record['files'] = {name: file_sha256(output / name) for name in ('model.pt', 'history.csv')}
            save_record()
        except Exception as exc:
            record.update(
                status='failed', error=f'{type(exc).__name__}: {exc}',
                elapsed_seconds=time.perf_counter() - started)
            save_record()
            raise
        return record


def plot_training(directory, configuration=None):
    """Plot training and validation loss/MAE curves from saved CSV records."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from lib.results_io import _add_panel_labels, _apply_axis_style, publication_style, save_figure

    directory = Path(directory).resolve()
    record = json.loads((directory / 'training.json').read_text(encoding='utf-8'))
    for filename in ('history.csv', 'model.pt'):
        digest = record.get('files', {}).get(filename)
        if filename == 'model.pt' and not (directory / filename).is_file():
            continue
        if digest is not None and file_sha256(directory / filename) != digest:
            raise ValueError(f'Training artifact changed: {directory / filename}')
    history = pd.read_csv(directory / 'history.csv')
    with publication_style(configuration, network=True) as options:
        color = options['network_comparison_styles']['MSE']['color']
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), squeeze=False)
        for ax, key in zip(axes[0], ('loss', 'mae')):
            ax.plot(history.epoch, history['train_' + key], color=color, linewidth=1.2, ls='-', alpha=0.85, label='Train')
            ax.plot(history.epoch, history['val_' + key], color=color, linewidth=1.5, ls='--', alpha=0.95, label='Validation')
            ax.set_title('Loss' if key == 'loss' else 'Validation MAE')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss' if key == 'loss' else 'MAE (MPa)')
            if key == 'loss':
                ax.set_yscale('log')
            ax.legend(fontsize=9, frameon=True, edgecolor='black', facecolor='white')
            _apply_axis_style(ax)
        _add_panel_labels(list(axes.flat), x=-0.16, y=1.06, fontsize=18)
        fig.tight_layout()
        save_figure(fig, directory / 'figures' / 'training_curves', configuration)
        plt.close(fig)
