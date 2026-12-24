"""Tikhonov regularization module for inverse problems."""

import numpy as np


def get_tikhonov_regularization(mesh_info, material_info):
    """Calculate the Tikhonov regularization value."""
    E_vec = material_info.get_current_modulus()
    E_ele = E_vec[mesh_info.ele_nods_id - 1]
    weights = mesh_info.gauss_abs_det_j * mesh_info.gauss_w[:, None]
    grad_x = np.einsum('gea,ea->ge', mesh_info.gauss_dNdx, E_ele)
    grad_y = np.einsum('gea,ea->ge', mesh_info.gauss_dNdy, E_ele)
    return float(np.sum(weights*(grad_x**2 + grad_y**2)))


def get_tikhonov_gradient(mesh_info, material_info):
    """Calculate the gradient of the Tikhonov regularization with respect to modulus."""
    L_reg = mesh_info.get_regularization_matrix()
    E_vec = material_info.get_current_modulus()
    return 2.0 * np.asarray(L_reg @ E_vec).ravel()


