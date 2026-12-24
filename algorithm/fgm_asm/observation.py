"""Observation-operator helpers for comparing FE predictions with measured DIC data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags

from .mesh import MeshInfo


@dataclass(frozen=True)
class ObservationPackage:
    """Prepared measurement data and the operators used in the data-misfit term."""

    x_meas: np.ndarray
    y_meas: np.ndarray
    ux_meas: np.ndarray
    uy_meas: np.ndarray
    u_measured: np.ndarray
    point_weights: np.ndarray
    weight_vector: np.ndarray
    H: csr_matrix
    W: csr_matrix
    sampling_mode: str


def build_observation_operator(
    mesh_info: MeshInfo,
    x_meas: np.ndarray,
    y_meas: np.ndarray,
) -> csr_matrix:
    """Assemble the sparse observation matrix ``H`` for bilinear quad elements."""
    x_meas = np.asarray(x_meas, dtype=float).ravel()
    y_meas = np.asarray(y_meas, dtype=float).ravel()
    if x_meas.shape != y_meas.shape:
        raise ValueError("x_meas and y_meas must have the same shape.")
    if not np.all(np.isfinite(x_meas)) or not np.all(np.isfinite(y_meas)):
        raise ValueError('Measurement coordinates must be finite')

    tol = 1e-9 * max(mesh_info.geo_l, mesh_info.geo_h, 1.0) + 1e-12
    if np.any(x_meas < -tol) or np.any(x_meas > mesh_info.geo_l + tol):
        raise ValueError("At least one measurement x-coordinate lies outside the FE domain.")
    if np.any(y_meas < -tol) or np.any(y_meas > mesh_info.geo_h + tol):
        raise ValueError("At least one measurement y-coordinate lies outside the FE domain.")

    if getattr(mesh_info, 'measured_nodal_grid', False):
        from scipy.spatial import cKDTree
        distance, nodes = cKDTree(mesh_info.coord).query(np.column_stack([x_meas, y_meas]))
        if np.any(distance > 1e-7):
            raise ValueError('DIC-grid observations must match measured FE nodes within 1e-7 mm')
        columns = np.column_stack([2*nodes, 2*nodes+1]).ravel()
        return csr_matrix((np.ones(len(columns)), (np.arange(len(columns)), columns)),
                          shape=(len(columns), mesh_info.n_dof))

    x_use = np.clip(x_meas, 0.0, mesh_info.geo_l)
    y_use = np.clip(y_meas, 0.0, mesh_info.geo_h)

    ex = np.floor(x_use / mesh_info.el).astype(int)
    ey = np.floor(y_use / mesh_info.eh).astype(int)
    ex = np.clip(ex, 0, mesh_info.nel_x - 1)
    ey = np.clip(ey, 0, mesh_info.nel_y - 1)

    xi = (x_use - ex * mesh_info.el) / mesh_info.el
    eta = (y_use - ey * mesh_info.eh) / mesh_info.eh
    xi[np.abs(x_use - mesh_info.geo_l) <= tol] = 1.0
    eta[np.abs(y_use - mesh_info.geo_h) <= tol] = 1.0
    xi = np.clip(xi, 0.0, 1.0)
    eta = np.clip(eta, 0.0, 1.0)

    n_points = x_use.size
    nods_x = mesh_info.nods_x
    node_bl = ey * nods_x + ex
    node_br = node_bl + 1
    node_tr = node_bl + nods_x + 1
    node_tl = node_bl + nods_x

    n1 = (1.0 - xi) * (1.0 - eta)
    n2 = xi * (1.0 - eta)
    n3 = xi * eta
    n4 = (1.0 - xi) * eta
    shape_values = np.column_stack([n1, n2, n3, n4])

    base_rows = 2 * np.arange(n_points, dtype=int)
    x_rows = np.repeat(base_rows, 4)
    y_rows = np.repeat(base_rows + 1, 4)

    x_cols = np.column_stack([2 * node_bl, 2 * node_br, 2 * node_tr, 2 * node_tl]).ravel()
    y_cols = np.column_stack([2 * node_bl + 1, 2 * node_br + 1, 2 * node_tr + 1, 2 * node_tl + 1]).ravel()
    data = shape_values.ravel()

    H = csr_matrix(
        (
            np.concatenate([data, data]),
            (
                np.concatenate([x_rows, y_rows]),
                np.concatenate([x_cols, y_cols]),
            ),
        ),
        shape=(2 * n_points, mesh_info.n_dof),
    )
    H.sum_duplicates()
    return H.tocsr()


def build_observation_package(
    mesh_info: MeshInfo,
    x_meas: np.ndarray,
    y_meas: np.ndarray,
    ux_meas: np.ndarray,
    uy_meas: np.ndarray,
    point_weights: np.ndarray | None = None,
    sampling_mode: str = "manual",
    ux_component_weight: float | np.ndarray = 1.0,
    uy_component_weight: float | np.ndarray = 1.0,
) -> ObservationPackage:
    """Create the full observation package used by a pointwise data-misfit term."""
    x_meas = np.asarray(x_meas, dtype=float).ravel()
    y_meas = np.asarray(y_meas, dtype=float).ravel()
    ux_meas = np.asarray(ux_meas, dtype=float).ravel()
    uy_meas = np.asarray(uy_meas, dtype=float).ravel()
    if not (x_meas.shape == y_meas.shape == ux_meas.shape == uy_meas.shape):
        raise ValueError("Measurement coordinate and displacement arrays must all share the same shape.")

    if point_weights is None:
        point_weights_use = np.ones_like(x_meas, dtype=float)
    else:
        point_weights_use = np.asarray(point_weights, dtype=float).ravel()
        if point_weights_use.shape != x_meas.shape:
            raise ValueError("point_weights must have the same shape as the measurement arrays.")

    H = build_observation_operator(mesh_info, x_meas, y_meas)
    u_measured = interleave_components(ux_meas, uy_meas)

    ux_weights = _coerce_component_weights(ux_component_weight, x_meas.shape, "ux_component_weight")
    uy_weights = _coerce_component_weights(uy_component_weight, x_meas.shape, "uy_component_weight")

    weight_vector = np.empty(2 * point_weights_use.size, dtype=float)
    weight_vector[0::2] = point_weights_use * ux_weights
    weight_vector[1::2] = point_weights_use * uy_weights
    W = diags(weight_vector, offsets=0, shape=(weight_vector.size, weight_vector.size), format="csr")

    return ObservationPackage(
        x_meas=x_meas,
        y_meas=y_meas,
        ux_meas=ux_meas,
        uy_meas=uy_meas,
        u_measured=u_measured,
        point_weights=point_weights_use,
        weight_vector=weight_vector,
        H=H,
        W=W,
        sampling_mode=sampling_mode,
    )


def interleave_components(ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """Interleave x and y displacement components point-by-point."""
    ux = np.asarray(ux, dtype=float).ravel()
    uy = np.asarray(uy, dtype=float).ravel()
    if ux.shape != uy.shape:
        raise ValueError("ux and uy must have the same shape.")

    u_measured = np.empty(2 * ux.size, dtype=float)
    u_measured[0::2] = ux
    u_measured[1::2] = uy
    return u_measured


def _coerce_component_weights(
    component_weight: float | np.ndarray,
    expected_shape: tuple[int, ...],
    name: str,
) -> np.ndarray:
    weights = np.asarray(component_weight, dtype=float)
    if weights.ndim == 0:
        weights = np.full(expected_shape, float(weights), dtype=float)
    else:
        weights = weights.ravel()
        if weights.shape != expected_shape:
            raise ValueError(f"{name} must be scalar or have the same shape as the measurement arrays.")
    if np.any(weights < 0.0):
        raise ValueError(f"{name} must be non-negative.")
    return weights


def _build_component_weight_values(
    ux_meas: np.ndarray,
    uy_meas: np.ndarray,
    ux_component_weight: float,
    uy_component_weight: float,
    component_weight_mode: str,
    local_max_epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    ux = np.asarray(ux_meas, dtype=float).ravel()
    uy = np.asarray(uy_meas, dtype=float).ravel()
    mode = component_weight_mode.lower()
    if mode in {"constant", "global"}:
        return (
            np.full_like(ux, float(ux_component_weight), dtype=float),
            np.full_like(uy, float(uy_component_weight), dtype=float),
        )
    if mode != "local_max":
        raise ValueError("component_weight_mode must be 'constant' or 'local_max'.")

    epsilon = float(local_max_epsilon)
    if epsilon <= 0.0:
        raise ValueError("local_max_epsilon must be positive.")

    ux_floor = max(epsilon * float(np.max(np.abs(ux))), 1e-15)
    uy_floor = max(epsilon * float(np.max(np.abs(uy))), 1e-15)

    ux_scale = np.maximum(np.abs(ux), ux_floor)
    uy_scale = np.maximum(np.abs(uy), uy_floor)
    ux_values = float(ux_component_weight) / (ux_scale ** 2)
    uy_values = float(uy_component_weight) / (uy_scale ** 2)
    return ux_values, uy_values


def _validate_grid_shapes(*arrays: np.ndarray) -> None:
    """Validate that all structured-grid arrays share one common 2D shape."""
    reference_shape = arrays[0].shape
    if len(reference_shape) != 2:
        raise ValueError("Structured-grid arrays must be 2D.")

    for array in arrays[1:]:
        if array.shape != reference_shape:
            raise ValueError("All structured-grid arrays must have the same shape.")


def _infer_sampling_mode_from_filename(path: Path) -> str:
    """Recover the configured sampling mode from a saved observation filename."""
    stem = Path(path).stem
    if "_uniform_subgrid_observation_" in stem:
        return "uniform_subgrid"
    if "_fe_gauss_nearest_observation_" in stem:
        return "fe_gauss_nearest"
    return "loaded"
