"""Displacement noise injection and modulus error metrics for evaluation."""
import numpy as np
import torch


def generate_noise_data(org_data, noise_level=1, seed=None):
    """Add Gaussian white noise scaled to a target relative L2 norm (in percent)."""
    if isinstance(org_data, torch.Tensor):
        if not np.isfinite(noise_level) or noise_level < 0:
            raise ValueError('noise_level must be nonnegative and finite')
        norm = org_data.norm()
        if norm == 0:
            raise ValueError('Cannot define relative noise for zero deformation')
        generator = None if seed is None else torch.Generator(device=org_data.device).manual_seed(int(seed))
        z = torch.randn(org_data.shape, device=org_data.device, dtype=org_data.dtype, generator=generator)
        return org_data + z * ((noise_level / 100) * norm / z.norm())
    data_np = np.asarray(org_data)
    denom = np.linalg.norm(data_np)
    rng = np.random.default_rng(seed) if seed is not None else None
    z = rng.standard_normal(data_np.shape) if rng is not None else np.random.randn(*data_np.shape)
    return data_np + z * ((noise_level / 100.0) * denom / np.linalg.norm(z))


def _load_split(cfg, split):
    from types import SimpleNamespace
    from .utils_training import load_grid_data
    data = cfg.NETWORK_DATA if hasattr(cfg, 'NETWORK_DATA') else vars(cfg)
    training = cfg.NETWORK_TRAIN if hasattr(cfg, 'NETWORK_TRAIN') else dict(device=getattr(cfg, 'device', 'auto'))
    settings = SimpleNamespace(NETWORK_DATA=dict(data, noise_percent=0.0, train_noise_levels=()), NETWORK_TRAIN=training)
    return load_grid_data(settings, splits=(split,))[split]


def load_test_data(cfg):
    return _load_split(cfg, 'test')


def load_validation_data(cfg):
    return _load_split(cfg, 'val')


def relative_modulus_errors(reference, prediction):
    """Compute nodal relative L1 error and area-weighted transverse relative L2 error."""
    from ..architectures.losses import nodal_weights
    reference, prediction = np.asarray(reference, dtype=float), np.asarray(prediction, dtype=float)
    if (reference.ndim != 2 or reference.shape != prediction.shape or not np.isfinite(reference).all()
            or not np.isfinite(prediction).all() or np.any(reference <= 0)):
        raise ValueError('Expected aligned finite 2D modulus fields with positive reference')
    w = nodal_weights(reference.shape, device='cpu', dtype=torch.float64).numpy()
    numerator = np.sum(np.abs(prediction - reference))
    denominator = np.sum(np.abs(reference))
    width_weights = w.sum(axis=1)
    reference_local = reference - width_weights @ reference
    prediction_local = prediction - width_weights @ prediction
    local_norm = np.sqrt(np.sum(w * reference_local**2))
    local_error = np.sqrt(np.sum(w * (prediction_local - reference_local)**2))
    return dict(
        relative_l1_percent=float(100 * numerator / denominator),
        transverse_relative_l2_percent=float(100 * local_error / local_norm)
        if local_norm > 1e-12 * np.sum(w * reference) else np.nan,
    )
