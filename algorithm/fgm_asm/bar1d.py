"""Pure axial Q1 bar: mm, N, MPa; constant area, no transverse equilibrium."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Bar1D:
    x: np.ndarray
    area_mm2: float
    regularization_width_mm: float

    def __post_init__(self):
        x = np.asarray(self.x, dtype=float)
        if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
            raise ValueError('Bar nodes must be finite and strictly increasing')
        if not np.all(np.isfinite([self.area_mm2, self.regularization_width_mm])) or min(self.area_mm2, self.regularization_width_mm) <= 0:
            raise ValueError('Bar section area and ROI regularization width must be positive')
        object.__setattr__(self, 'x', x.copy())


@dataclass(frozen=True)
class BarCase:
    name: str
    force_N: float
    xy: np.ndarray
    measured: np.ndarray
    weights: np.ndarray
    H: csr_matrix
    rigid: np.ndarray
    consistent_mass: csr_matrix | None = None

    def weighted(self, v):
        return self.weights*v if self.consistent_mass is None else self.consistent_mass @ v


def make_bar_case(model, name, force_N, xy, measured, weights, *, remove_rotation=True, fixed_mass=None):
    xy, measured, weights = [np.asarray(v, dtype=float) for v in (xy, measured, weights)]
    n = len(measured)
    if (measured.shape != (n,) or weights.shape != (n,) or xy.shape != (n, 2) or n < 2
            or not all(np.isfinite(v).all() for v in (xy, measured, weights))
            or np.any(weights < 0) or weights.sum() <= 0 or not np.isfinite(force_N) or force_N <= 0):
        raise ValueError('Require positive tensile force and finite aligned xy/axial displacement/area weights')
    tolerance = 1e-9*max(np.ptp(model.x), 1.)
    if np.any(xy[:, 0] < model.x[0]-tolerance) or np.any(xy[:, 0] > model.x[-1]+tolerance):
        raise ValueError('Observation outside the bar; no displacement extrapolation')
    x = np.clip(xy[:, 0], model.x[0], model.x[-1])
    element = np.clip(np.searchsorted(model.x, x, side='right')-1, 0, len(model.x)-2)
    fraction = (x-model.x[element])/np.diff(model.x)[element]
    H = csr_matrix((np.column_stack((1-fraction, fraction)).ravel(),
                    (np.repeat(np.arange(n), 2), np.column_stack((element, element+1)).ravel())),
                   shape=(n, len(model.x)))
    if fixed_mass is not None:
        if fixed_mass.shape != (n, n) or not np.allclose(fixed_mass @ np.ones(n), weights):
            raise ValueError('The fixed observation mass must match the axial grid and its nodal areas')
        return BarCase(name, float(force_N), xy, measured, weights, H, np.empty((n, 0)), fixed_mass)
    centered_y = xy[:, 1]-np.average(xy[:, 1], weights=weights)
    rigid = np.ones((n, 1))
    if remove_rotation and np.ptp(centered_y) > tolerance:
        rigid = np.column_stack((rigid, -centered_y))
    if np.linalg.matrix_rank(np.sqrt(weights)[:, None]*rigid) != rigid.shape[1]:
        raise ValueError('Axial observations cannot identify the configured rigid modes')
    return BarCase(name, float(force_N), xy, measured, weights, H, rigid)


def _modulus(model, E):
    E = np.asarray(E, dtype=float)
    if E.shape != model.x.shape or not np.all(np.isfinite(E) & (E > 0)):
        raise ValueError('One finite positive modulus is required per bar node')
    return E


def forward_bar(model, E, force_N):
    """Q1 equilibrium: k_e=A*mean(E_e)/h_e; left displacement fixes a gauge."""
    E = _modulus(model, E)
    if not np.isfinite(force_N):
        raise ValueError('Force must be finite')
    extension = force_N*np.diff(model.x)/(model.area_mm2*.5*(E[:-1]+E[1:]))
    return np.r_[0., np.cumsum(extension)]


def adjoint_bar(model, E, nodal_rhs):
    """Solve K_free.T @ lambda_free = rhs_free with lambda[0]=0."""
    E=_modulus(model,E)
    rhs=np.asarray(nodal_rhs,dtype=float)
    if rhs.shape!=model.x.shape or not np.isfinite(rhs).all():
        raise ValueError('Adjoint RHS must contain one finite value per bar node')
    downstream=np.cumsum(rhs[::-1])[::-1][1:]
    extension=np.diff(model.x)*downstream/(model.area_mm2*.5*(E[:-1]+E[1:]))
    return np.r_[0.,np.cumsum(extension)]


def bar_h1(model, E):
    """ROI-width times integral(E_x^2 dx), matching the existing area convention."""
    E = _modulus(model, E)
    difference = np.diff(E)
    flux = model.regularization_width_mm*difference/np.diff(model.x)
    gradient = np.zeros_like(E)
    gradient[:-1] -= 2*flux
    gradient[1:] += 2*flux
    return float(difference@flux), gradient


def bar_regularization(model, E, mode='gradient'):
    if mode == 'gradient':
        return bar_h1(model, E)
    raise ValueError('Only H1 gradient regularization is supported')


def remove_axial_rigid(case, vector):
    if case.rigid.shape[1] == 0:
        return vector, np.empty(0)
    root = np.sqrt(case.weights)
    coefficients = np.linalg.lstsq(root[:, None]*case.rigid, root*vector, rcond=None)[0]
    return vector-case.rigid@coefficients, coefficients


def evaluate_bar(model, cases, E, gamma, *, regularization_mode='gradient'):
    """Objective and discrete-adjoint derivative in nodal log(E); pure 1D."""
    E = _modulus(model, E)
    if not cases or not np.isfinite(gamma) or gamma < 0:
        raise ValueError('Require fit cases and a finite nonnegative gamma')
    data_cost, gradient = 0., np.zeros_like(E)
    states = []
    for case in cases:
        u = forward_bar(model, E, case.force_N)
        raw_prediction = np.asarray(case.H@u)
        residual, rigid = remove_axial_rigid(case, case.measured-raw_prediction)
        q = np.asarray(case.H.T@case.weighted(residual))
        adjoint=adjoint_bar(model,E,q)
        cell=model.area_mm2*np.diff(u)*np.diff(adjoint)/(2*np.diff(model.x))
        gradient[:-1] += cell
        gradient[1:] += cell
        data_cost += .5*float(residual@case.weighted(residual))
        deformation, _ = remove_axial_rigid(case, case.measured)
        denominator = float(deformation@case.weighted(deformation))
        resolvable = denominator > (64*np.finfo(float).eps)**2*max(float(case.measured@case.weighted(case.measured)), np.finfo(float).tiny)
        relative = 100*np.sqrt(float(residual@case.weighted(residual))/denominator) if resolvable else None
        states.append(dict(name=case.name, u_nodes=u, prediction=case.measured-residual,
                           residual=residual, rigid_coefficients=rigid, relative_error_percent=relative,
                           adjoint_nodes=adjoint))
    regularization, reg_gradient = bar_regularization(model, E, regularization_mode)
    return dict(objective=data_cost+.5*gamma*regularization, data_cost=data_cost,
                regularization_cost=.5*gamma*regularization,
                gradient_log_E=E*(gradient+.5*gamma*reg_gradient),
                residual_norm=np.sqrt(2*data_cost), regularization_norm=np.sqrt(regularization),
                cases=states)


def homogeneous_bar_initial(model, cases):
    numerator, denominator = 0., 0.
    for case in cases:
        unit, _ = remove_axial_rigid(case, np.asarray(case.H@forward_bar(model, np.ones(len(model.x)), case.force_N)))
        measured, _ = remove_axial_rigid(case, case.measured)
        numerator += float(unit@case.weighted(measured))
        denominator += float(unit@case.weighted(unit))
    if not np.isfinite([numerator, denominator]).all() or min(numerator, denominator) <= 0:
        raise ValueError('Axial DIC does not support a positive homogeneous bar initialization')
    return np.full(len(model.x), denominator/numerator)


def inverse_bar(model, cases, initial_E, gamma, *, max_iter, max_fun, ftol, gtol,
                regularization_mode='gradient'):
    """L-BFGS-B in log(E); return actual stop status and reusable numerical fields."""
    initial_E = _modulus(model, initial_E)
    if (min(max_iter, max_fun) < 1 or int(max_iter) != max_iter or int(max_fun) != max_fun
            or not np.isfinite([ftol, gtol]).all() or min(ftol, gtol) < 0):
        raise ValueError('Invalid optimizer budgets or stopping tolerances')
    cache = {}

    def state(m):
        if 'm' not in cache or not np.array_equal(m, cache['m']):
            with np.errstate(over='ignore', under='ignore'):
                E = np.exp(m)
            if not np.all(np.isfinite(E) & (E > 0)):
                return None
            cache.update(m=m.copy(), value=evaluate_bar(model, cases, E, gamma,
                         regularization_mode=regularization_mode))
        return cache['value']

    def objective(m):
        value = state(m)
        return (np.inf, np.zeros_like(m)) if value is None else (value['objective'], value['gradient_log_E'])

    history = [state(np.log(initial_E))['objective']]

    def callback(m):
        history.append(state(m)['objective'])

    result = minimize(objective, np.log(initial_E), jac=True, method='L-BFGS-B', callback=callback,
        options=dict(maxiter=int(max_iter), maxfun=int(max_fun), ftol=ftol, gtol=gtol, maxls=50, maxcor=10))
    final = state(result.x)
    return dict(E_final=np.exp(result.x), converged=bool(result.success), message=str(result.message),
        n_iterations=int(result.nit), n_evaluations=int(result.nfev), final_cost=final['objective'],
        final_gradient=final['gradient_log_E'], cost_history=np.asarray(history),
        residual_norm=final['residual_norm'], regularization_norm=final['regularization_norm'])
