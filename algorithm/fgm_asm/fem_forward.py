"""Forward FEM solver for FGM plane stress problems."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu


class FEMInfo:
    """Finite element information storage."""

    def __init__(self, mesh_info, material_info, bc_info):
        """Initialize FEM information."""
        self.mesh_info = mesh_info
        self.material_info = material_info
        self.bc_info = bc_info

        self.B_gauss = mesh_info.B_gauss
        self.det_j_gauss = mesh_info.gauss_det_j
        self.D0 = None

        self.K = None
        self._solve_free = None

        self.fix_dof = np.asarray(bc_info['fixdof'], dtype=np.int32)
        free_mask = np.ones(mesh_info.n_dof, dtype=bool)
        free_mask[self.fix_dof] = False
        self.free_dof = np.flatnonzero(free_mask)


def _get_gauss_modulus(mesh_info, material_info):
    """Interpolate the nodal modulus field to the Gauss points."""
    if getattr(material_info, 'modulus_function', None) is not None:
        x = np.einsum('en,gn->ge', mesh_info.x_ele, mesh_info.gauss_N)
        y = np.einsum('en,gn->ge', mesh_info.y_ele, mesh_info.gauss_N)
        values = np.asarray(material_info.modulus_function(x, y), dtype=float)
        if values.shape != x.shape or not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError('Forward modulus function must return positive finite Gauss values')
        return values
    E_vec = material_info.get_current_modulus()
    G_ele = E_vec[mesh_info.ele_nods_id - 1]
    return (G_ele @ mesh_info.gauss_N.T).T


def _unit_gauss_stiffness(mesh_info, D0):
    """Cache geometry/nu-dependent unit-modulus quadrature matrices."""
    key = np.asarray(D0).tobytes()
    cache = getattr(mesh_info, '_unit_stiffness_cache', None)
    if cache is None or cache[0] != key:
        unit = np.einsum('geia,ij,gejb,ge->geab', mesh_info.B_gauss, D0,
                         mesh_info.B_gauss, mesh_info.gauss_det_j)
        mesh_info._unit_stiffness_cache = (key, unit)
    return mesh_info._unit_stiffness_cache[1]


def nodal_stiffness_templates(mesh_info, D0) -> np.ndarray:
    """Return dK_e/dE_a [element,4,8,8], per unit thickness."""
    key = np.asarray(D0).tobytes()
    cached = getattr(mesh_info, '_nodal_stiffness_cache', None)
    if cached is None or cached[0] != key:
        values = np.einsum('ga,geij,g->eaij', mesh_info.gauss_N,
                           _unit_gauss_stiffness(mesh_info, D0), mesh_info.gauss_w)
        mesh_info._nodal_stiffness_cache = (key, values)
    return mesh_info._nodal_stiffness_cache[1]


def element_force_operator(mesh_info, D0, displacement: np.ndarray) -> np.ndarray:
    """Return C_e(u) [element,8,4] such that internal force = C_e @ E_e."""
    displacement = np.asarray(displacement, dtype=float)
    if displacement.shape != (mesh_info.n_dof,) or not np.isfinite(displacement).all():
        raise ValueError('Expected finite interleaved displacement [n_dof]')
    return np.einsum('eaij,ej->eia', nodal_stiffness_templates(mesh_info, D0),
                     displacement[mesh_info.ele_dof_id])


def assemble_element_forces(mesh_info, element_forces: np.ndarray) -> np.ndarray:
    """Scatter [element,8] or [element,8,1] internal forces to global DOFs."""
    values = np.asarray(element_forces, dtype=float)
    if values.shape == (mesh_info.n_el, 8, 1):
        values = values[..., 0]
    if values.shape != (mesh_info.n_el, 8) or not np.isfinite(values).all():
        raise ValueError('Expected finite element forces [n_elements,8,1]')
    force = np.zeros(mesh_info.n_dof)
    np.add.at(force, mesh_info.ele_dof_id.ravel(), values.ravel())
    return force


def get_fgm_ke(mesh_info, material_info, D0):
    """Calculate element stiffness matrices for all elements."""
    E_gauss = _get_gauss_modulus(mesh_info, material_info)
    weights = E_gauss * mesh_info.gauss_w[:, None]
    return np.einsum('geab,ge->eab', _unit_gauss_stiffness(mesh_info, D0), weights)


def assemble_global_stiffness(mesh_info, ke):
    """Assemble the global stiffness matrix from element stiffness blocks."""
    K = csr_matrix(
        (ke.ravel(), (mesh_info.global_row_idx.ravel(), mesh_info.global_col_idx.ravel())),
        shape=(mesh_info.n_dof, mesh_info.n_dof),
    )
    K.sum_duplicates()
    return K.tocsr()


def fem_assemble(mesh_info, material_info, bc_info):
    """Assemble FEM system information for the current modulus field."""
    fem_info = FEMInfo(mesh_info, material_info, bc_info)
    fem_info.D0 = material_info.get_elasticity_matrix()
    ke = get_fgm_ke(mesh_info, material_info, fem_info.D0)
    fem_info.K = assemble_global_stiffness(mesh_info, ke)
    return fem_info


def _get_free_solver(fem_info):
    """Return the cached sparse solve callable for the free DOFs."""
    if fem_info._solve_free is None:
        K_free = fem_info.K[fem_info.free_dof][:, fem_info.free_dof].tocsc()
        fem_info._solve_free = splu(K_free, permc_spec='MMD_AT_PLUS_A').solve
    return fem_info._solve_free


def solve_system(fem_info, rhs):
    """Solve a linear system with the current stiffness matrix."""
    solver = _get_free_solver(fem_info)
    solution = np.zeros(fem_info.mesh_info.n_dof)
    solution[fem_info.free_dof] = solver(np.asarray(rhs)[fem_info.free_dof])
    return solution


def forward_solver(fem_info):
    """Solve the forward FEM problem for displacement."""
    return solve_system(fem_info, fem_info.bc_info['force'])


def compute_reaction_forces(fem_info, U):
    """Compute reaction forces at fixed DOFs."""
    return fem_info.K @ U - fem_info.bc_info['force']


def peak_principal_strain(mesh_info, displacement: np.ndarray) -> float:
    """Maximum absolute in-plane principal strain at Q4 Gauss points."""
    displacement = np.asarray(displacement, dtype=float)
    if displacement.shape != (mesh_info.n_dof,) or not np.isfinite(displacement).all():
        raise ValueError('Expected finite interleaved displacement [n_dof]')
    strains = np.einsum('geij,ej->gei', mesh_info.B_gauss,
                        displacement[mesh_info.ele_dof_id])
    average = .5 * (strains[..., 0] + strains[..., 1])
    radius = .5 * np.hypot(strains[..., 0] - strains[..., 1], strains[..., 2])
    return float(np.max(np.maximum(np.abs(average + radius), np.abs(average - radius))))
