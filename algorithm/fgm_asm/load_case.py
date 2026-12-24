"""Load cases shared by synthetic and experimental displacement observations."""

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix

from .observation import ObservationPackage
from .mesh import setup_boundary_conditions
from .material import MaterialInfo
from .fem_forward import element_force_operator


def displacement_to_dofs(displacement: np.ndarray) -> np.ndarray:
    """Reorder [batch,2,Ny,Nx] to node-major interleaved [batch,2*Ny*Nx]."""
    values = np.asarray(displacement)
    if (values.ndim != 4 or values.shape[1] != 2 or values.shape[0] < 1
            or min(values.shape[2:]) < 2 or not np.isfinite(values).all()):
        raise ValueError('Expected finite displacement [batch,2,Ny,Nx]')
    return values.transpose(0, 2, 3, 1).reshape(values.shape[0], -1)


def prepare_physics_inputs(mesh, displacement: np.ndarray, force_N: float,
                           thickness: float, nu: float) -> dict:
    """Prepare FE element-force operators and boundary indices for a displacement field."""
    values = np.asarray(displacement)
    if values.shape != (mesh.n_dof,) or not np.isfinite(values).all():
        raise ValueError('Expected finite interleaved displacement [n_dof]')
    if not np.isfinite(nu) or not -1 < nu < .5:
        raise ValueError('nu must lie between -1 and 0.5')
    bc = setup_boundary_conditions(mesh, mesh.geo_l, mesh.geo_h, force_N, thickness)
    free = np.setdiff1d(np.arange(mesh.n_dof), bc['fixdof'], assume_unique=True)
    return dict(dof=values, force=bc['force'], fixed_dofs=bc['fixdof'], free_dofs=free,
                element_dofs=mesh.ele_dof_id, element_nodes=mesh.ele_nods_id - 1,
                element_operator=element_force_operator(mesh, MaterialInfo(nu).get_elasticity_matrix(), values),
                geometry_key=(mesh.geo_l, mesh.geo_h, mesh.nel_x, mesh.nel_y, float(nu), float(thickness)))


@dataclass(frozen=True)
class ObservationCase:
    """One force-controlled state; displacements mm, force N, modulus MPa."""

    name: str
    bc_info: dict
    observation: ObservationPackage
    remove_rigid_body: bool = True
    metadata: dict = field(default_factory=dict)
    consistent_mass: csr_matrix | None = None

    def __post_init__(self):
        if self.bc_info.get('loading_mode') != 'two_end_traction':
            raise ValueError('ObservationCase requires two_end_traction boundary conditions')
        obs = self.observation
        if obs.u_measured.size == 0:
            raise ValueError('ObservationCase needs at least one valid measurement')
        if not all(np.all(np.isfinite(a)) for a in
                   (obs.x_meas, obs.y_meas, obs.u_measured, obs.weight_vector)):
            raise ValueError('Observation coordinates, displacements and weights must be finite')
        if np.any(obs.weight_vector < 0) or not np.any(obs.weight_vector > 0):
            raise ValueError('Observation weights must be nonnegative with positive total')
        if self.consistent_mass is not None:
            mass = self.consistent_mass
            if mass.shape != (obs.u_measured.size,) * 2:
                raise ValueError('Consistent mass must be on the observation mesh')
            if not np.all(np.isfinite(mass.data)) or mass.sum() <= 0:
                raise ValueError('Consistent mass must have finite entries and positive total')


def evaluate_observation(case, displacement):
    """Eliminate three rigid modes, returning cost and the adjoint RHS."""
    obs = case.observation
    mass = case.consistent_mass
    prediction = np.asarray(obs.H @ displacement).ravel()
    residual = obs.u_measured - prediction
    coefficients = np.zeros(3)
    if case.remove_rigid_body:
        x = obs.x_meas - np.mean(obs.x_meas)
        y = obs.y_meas - np.mean(obs.y_meas)
        rigid = np.zeros((2 * len(x), 3))
        rigid[0::2, 0] = 1.
        rigid[1::2, 1] = 1.
        rigid[0::2, 2] = -y
        rigid[1::2, 2] = x
        if mass is None:
            root_weight = np.sqrt(obs.weight_vector)
            coefficients, _, rank, _ = np.linalg.lstsq(
                root_weight[:, None] * rigid, root_weight * residual, rcond=None,
            )
        else:
            weighted_rigid = mass @ rigid
            coefficients, _, rank, _ = np.linalg.lstsq(
                rigid.T @ weighted_rigid, weighted_rigid.T @ residual, rcond=None,
            )
        if rank < 3:
            raise ValueError('Valid DIC points cannot determine three rigid-body modes')
        prediction = prediction + rigid @ coefficients
        residual = obs.u_measured - prediction
    weighted = obs.weight_vector * residual if mass is None else mass @ residual
    total_weight = obs.weight_vector.sum() if mass is None else mass.sum()
    return {
        'name': case.name,
        'prediction': prediction,
        'residual': residual,
        'rigid_coefficients': coefficients,
        'rigid_origin': np.array([np.mean(obs.x_meas), np.mean(obs.y_meas)]),
        'cost_tar': 0.5 * float(residual @ weighted),
        'adjoint_rhs': np.asarray(obs.H.T @ weighted).ravel(),
        'weighted_rms': float(np.sqrt(residual @ weighted / total_weight)),
    }
