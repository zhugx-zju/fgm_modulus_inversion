"""Shared forward, observation and prediction steps for the research workflows."""

import numpy as np

from .fem_forward import fem_assemble, forward_solver
from .load_case import ObservationCase
from .material import MaterialInfo
from .mesh import setup_boundary_conditions
from .observation import build_observation_package


def partition_modulus(moduli, boundaries):
    """Piecewise E(x) with explicitly configured physical partition boundaries."""
    moduli = np.asarray(moduli, dtype=float)
    boundaries = np.asarray(boundaries, dtype=float)
    if moduli.shape != (len(boundaries) + 1,) or not np.all(
            np.isfinite(moduli) & (moduli > 0)):
        raise ValueError('Expected one positive modulus per partition')
    if not np.all(np.isfinite(boundaries)) or np.any(np.diff(boundaries) <= 0):
        raise ValueError('Partition boundaries must be finite and strictly increasing')

    def field(x, y):
        return moduli[np.searchsorted(boundaries, x, side='right')]

    return field


def solve_forward(mesh, force_N, thickness, nu, modulus):
    """Use the same two-end traction kernel for nodal or analytical modulus."""
    function = modulus if callable(modulus) else None
    values = function(mesh.X, mesh.Y) if function else np.asarray(modulus, dtype=float)
    if np.shape(values) != (mesh.n_nod,) or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError('Forward modulus must be a positive finite nodal field or callable')
    material = MaterialInfo(nu=nu, modulus_function=function)
    material.update(values)
    bc = setup_boundary_conditions(mesh, mesh.geo_l, mesh.geo_h, force_N, thickness)
    fem = fem_assemble(mesh, material, bc)
    return forward_solver(fem), bc


def solve_equal_apparent_field(mesh, force_N, thickness, nu, modulus, target_MPa, rtol):
    """Scale a nodal field to the target apparent modulus and re-solve its displacement."""
    shape = mesh.nods_y, mesh.nods_x
    axial_factor = force_N*mesh.geo_l/(mesh.geo_h*thickness)
    target_extension = axial_factor/target_MPa

    def forward(field):
        uv, _ = solve_forward(mesh, force_N, thickness, nu, field.ravel())
        uv = uv.reshape(*shape, 2).transpose(2, 0, 1)
        difference = uv[0, :, -1]-uv[0, :, 0]
        extension = np.trapezoid(difference)/(shape[0]-1)
        if not np.isfinite(extension) or extension <= 0:
            raise ValueError('The axial end extension must be positive and finite')
        return uv, extension

    initial_uv, initial_extension = forward(modulus)
    initial_scale = axial_factor/initial_extension
    multiplier = target_MPa/initial_scale
    modulus = modulus*multiplier
    uv, extension = forward(modulus)
    if not np.isclose(extension, target_extension, rtol=rtol, atol=0.):
        raise ValueError('Re-solved displacement does not match the intended axial extension')
    np.testing.assert_allclose(uv, initial_uv/multiplier, rtol=rtol, atol=rtol*target_extension)
    return modulus, uv, dict(apparent_modulus_MPa=float(axial_factor/extension),
                             axial_extension_mm=float(extension), scale_multiplier=float(multiplier),
                             unscaled_apparent_modulus_MPa=float(initial_scale))


def make_observation_case(mesh, name, force_N, thickness, xy, uv,
                          point_weights=None, noise_std=None, metadata=None,
                          remove_rigid_body=True, *, use_consistent_mass=False):
    """Construct identical pointwise inputs for simulations and DIC."""
    xy, uv = np.asarray(xy, dtype=float), np.asarray(uv, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or uv.shape != xy.shape:
        raise ValueError('Expected coordinates and displacement with shape (n_points,2)')
    mass = None
    if use_consistent_mass:
        if not np.array_equal(xy, mesh.coord):
            raise ValueError('Consistent mass requires observations at all FE nodes in mesh order')
        if point_weights is not None or noise_std is not None:
            raise ValueError('Consistent mass cannot be combined with custom observation weights')
        mass = mesh.M if mesh.M is not None else mesh.assemble_mass_matrix()
        point_weights = np.asarray(mass.sum(axis=1)).ravel()[0::2]
    component_weights = np.ones_like(uv)
    if noise_std is not None:
        sigma = np.broadcast_to(np.asarray(noise_std, dtype=float), uv.shape)
        if not np.all(np.isfinite(sigma) & (sigma > 0)):
            raise ValueError('Noise standard deviations must be positive and finite')
        component_weights = 1.0 / sigma**2
    package = build_observation_package(
        mesh, xy[:, 0], xy[:, 1], uv[:, 0], uv[:, 1], point_weights,
        sampling_mode='physical_points', ux_component_weight=component_weights[:, 0],
        uy_component_weight=component_weights[:, 1],
    )
    bc = setup_boundary_conditions(mesh, mesh.geo_l, mesh.geo_h, force_N, thickness)
    return ObservationCase(name, bc, package, remove_rigid_body, metadata or {},
                           consistent_mass=mass)


