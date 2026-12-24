"""Nodal MSE loss and quadrature weights for modulus reconstruction."""
import torch


def nodal_weights(shape, *, device, dtype):
    """Area quadrature weights on a uniform Q4 grid."""
    ny, nx = shape
    x = torch.ones(nx, device=device, dtype=dtype)
    x[[0, -1]] = 0.5
    y = torch.ones(ny, device=device, dtype=dtype)
    y[[0, -1]] = 0.5
    return y[:, None] * x[None, :] / ((ny - 1) * (nx - 1))


def deterministic_loss(prediction, batch, *, modulus_scale_MPa=None):
    """Compute dimensionless nodal MSE loss and physical MAE in MPa."""
    if prediction.shape != batch['output'].shape or not torch.isfinite(prediction).all():
        raise ValueError('Prediction and label must be finite [B,1,Ny,Nx] with identical shapes')
    global_scale = batch['normalization']['modulus_MPa']
    scale = global_scale if modulus_scale_MPa is None else modulus_scale_MPa
    target = batch['output'] if modulus_scale_MPa is None else batch['output'] * (global_scale / scale)
    difference = prediction - target
    loss = difference.square().mean()
    w = nodal_weights(batch['shape'], device=prediction.device, dtype=prediction.dtype)
    relative = (
        (difference[:, 0].square() * w).sum((1, 2))
        / (target[:, 0].square() * w).sum((1, 2))
    ).sqrt()
    mae = difference.abs().mean() * global_scale if modulus_scale_MPa is None else (difference.abs() * scale).mean()
    return dict(loss=loss, mae=mae, relative_l2=relative.mean())
