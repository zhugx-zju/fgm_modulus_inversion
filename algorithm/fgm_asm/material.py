"""Material property management module for FGM problems."""

import numpy as np

from .grf import generate_grf_field


class MaterialInfo:
    """Material information class for FGM."""

    def __init__(self, nu, dis_type='exp', alpha=0.0, beta=0.0, store_history=False,
                 modulus_function=None, modulus_scale=1.0):
        """Initialize material information."""
        self.nu = nu
        self.dis_type = dis_type
        self.alpha = alpha
        self.beta = beta
        if not np.isfinite(modulus_scale) or modulus_scale <= 0:
            raise ValueError('modulus_scale must be positive and finite')
        self.modulus_scale = float(modulus_scale)
        self.store_history = store_history
        self.modulus_function = modulus_function

        self.iter = 1
        self.E_ini_vec = None
        self.current_E_vec = None
        self.E_his_vec = {}

    def update(self, iter_E_vec, iteration=None):
        """Update modulus values after iteration."""
        if iteration is None:
            iteration = self.iter

        iter_E_vec = np.asarray(iter_E_vec)

        if self.E_ini_vec is None:
            self.E_ini_vec = iter_E_vec.copy()

        self.iter = iteration
        self.current_E_vec = iter_E_vec
        if self.store_history:
            self.E_his_vec[iteration] = iter_E_vec.copy()

    def get_current_modulus(self):
        """Get current iteration modulus vector."""
        if self.current_E_vec is not None:
            return self.current_E_vec
        return self.E_his_vec[self.iter]

    def get_modulus_field(self, coord):
        """Generate modulus field from coordinates based on distribution type."""
        X = coord[:, 0]
        Y = coord[:, 1]

        if self.dis_type == 'bil':
            E_field = 1.0 + self.alpha * X + self.beta * Y
        elif self.dis_type == 'exp':
            E_field = np.exp(self.alpha * X + self.beta * Y)
        else:
            raise ValueError(f"Unknown distribution type: {self.dis_type}")

        return self.modulus_scale * E_field

    def get_elasticity_matrix(self):
        """Get plane stress elasticity matrix D0 (without modulus)."""
        nu = self.nu
        D0 = np.array([
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - nu)]
        ]) / (1.0 - nu**2)

        return D0


def generate_fgm_modulus(
    mesh_info,
    dis_type='exp',
    Ex=2.0,
    Ey=2.0,
    grf_E_max=8.0,
    grf_sigma_g=1.0,
    grf_ell=1.0,
    grf_seed=42,
    *,
    modulus_scale=1.0,
    grf_E_min=0.0,
    nu=0.30,
):
    """Generate FGM modulus field for forward problem."""
    if dis_type == 'grf':
        E_field = generate_grf_field(
            mesh_info,
            E_max=grf_E_max,
            sigma_g=grf_sigma_g,
            ell=grf_ell,
            seed=grf_seed,
            E_min=grf_E_min,
        )
        return E_field, MaterialInfo(nu=nu, dis_type='grf')

    if dis_type not in {'bil', 'exp'}:
        raise ValueError(f"Unknown distribution type: {dis_type!r}")

    geo_l = mesh_info.geo_l
    geo_h = mesh_info.geo_h

    if dis_type == 'bil':
        alpha = (Ex - 1.0) / geo_l
        beta = (Ey - 1.0) / geo_h
    else:
        alpha = np.log(Ex) / geo_l
        beta = np.log(Ey) / geo_h

    material_info = MaterialInfo(nu=nu, dis_type=dis_type, alpha=alpha, beta=beta,
                                 modulus_scale=modulus_scale)

    E_field = material_info.get_modulus_field(mesh_info.coord)

    E_field_2d = E_field.reshape(mesh_info.nods_y, mesh_info.nods_x)

    return E_field_2d, material_info
