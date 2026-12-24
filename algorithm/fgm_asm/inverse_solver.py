"""Inverse problem solver using SciPy L-BFGS-B with Tikhonov regularization."""

import numpy as np
from scipy.optimize import minimize

from .fem_forward import fem_assemble, forward_solver, solve_system
from .regularization import get_tikhonov_regularization, get_tikhonov_gradient


def lambda_distance(fem_info, forw_U=None, U_measured=None, rhs=None):
    """Compute the adjoint variable for the inverse problem."""
    if rhs is None:
        if forw_U is None or U_measured is None:
            raise ValueError("Either rhs or both forw_U and U_measured must be provided.")
        mesh_info = fem_info.mesh_info
        if mesh_info.M is None:
            mesh_info.assemble_mass_matrix()
        rhs = np.asarray(- mesh_info.M @ (forw_U - U_measured)).ravel()
    return solve_system(fem_info, rhs)


def get_stiffness_gradient(fem_info, lambda_vec, forw_U):
    """Calculate the gradient of the objective function with respect to nodal modulus."""
    mesh_info = fem_info.mesh_info
    ele_dof_id = mesh_info.ele_dof_id
    ele_nods_id = mesh_info.ele_nods_id - 1
    id_list = ele_nods_id.T.ravel()

    lambda_ele = lambda_vec[ele_dof_id]
    forw_U_ele = forw_U[ele_dof_id]

    strain_u = np.einsum('geia,ea->gei', fem_info.B_gauss, forw_U_ele)
    strain_lambda = np.einsum('geia,ea->gei', fem_info.B_gauss, lambda_ele)
    directional = np.einsum('gei,ij,gej->ge', strain_lambda, fem_info.D0, strain_u)
    weighted = directional * fem_info.det_j_gauss * mesh_info.gauss_w[:, None]
    grad_E = np.einsum('ge,gn->en', weighted, mesh_info.gauss_N)

    return np.bincount(id_list, weights=grad_E.T.ravel(), minlength=mesh_info.n_nod)


def _evaluate_inverse_state(mesh_info, bc_info, U_measured, material_info, gamma,
                            E_vec, iteration, regularization_mode='gradient',
                            observation_cases=None, regularization_options=None):
    """Evaluate the inverse objective, gradient, and reusable solver state."""
    material_info.update(E_vec, iteration=iteration)
    case_states = []
    if observation_cases is None:
        fem_info = fem_assemble(mesh_info, material_info, bc_info)
        forw_U = forward_solver(fem_info)
        residual = U_measured - forw_U
        mass_residual = np.asarray(mesh_info.M @ residual).ravel()
        cost_tar = 0.5 * float(residual @ mass_residual)
        lambda_vec = lambda_distance(fem_info, rhs=mass_residual)
        grad_tar_E = get_stiffness_gradient(fem_info, lambda_vec, forw_U)
    else:
        from .load_case import evaluate_observation

        cost_tar = 0.0
        grad_tar_E = np.zeros(mesh_info.n_nod)
        for case in observation_cases:
            fem_case = fem_assemble(mesh_info, material_info, case.bc_info)
            u_case = forward_solver(fem_case)
            state = evaluate_observation(case, u_case)
            adjoint = lambda_distance(fem_case, rhs=state['adjoint_rhs'])
            grad_tar_E += get_stiffness_gradient(fem_case, adjoint, u_case)
            cost_tar += state['cost_tar']
            state['U'] = u_case
            case_states.append(state)
            if len(case_states) == 1:
                fem_info, forw_U, lambda_vec = fem_case, u_case, adjoint
                residual = state['residual']

    if regularization_mode != 'gradient':
        raise ValueError('Only H1 gradient regularization is supported')
    reg_value = get_tikhonov_regularization(mesh_info, material_info)
    reg_gradient = get_tikhonov_gradient(mesh_info, material_info)
    cost_reg = 0.5 * gamma * reg_value
    grad_reg_E = 0.5 * gamma * reg_gradient

    grad_tar_m = grad_tar_E * E_vec
    grad_reg_m = grad_reg_E * E_vec
    grad_m = grad_tar_m + grad_reg_m

    return {
        'E_vec': np.array(E_vec, copy=True),
        'fem_info': fem_info,
        'forw_U': forw_U,
        'lambda_vec': lambda_vec,
        'residual': residual,
        'cost_tar': cost_tar,
        'cost_reg': cost_reg,
        'objective': cost_tar + cost_reg,
        'reg_value': reg_value,
        'residual_norm': float(np.sqrt(max(2.0 * cost_tar, 0.0))),
        'regularization_norm': float(np.sqrt(max(reg_value, 0.0))),
        'grad_tar_E': grad_tar_E,
        'grad_reg_E': grad_reg_E,
        'grad_tar_m': grad_tar_m,
        'grad_reg_m': grad_reg_m,
        'grad_m': grad_m,
        'case_states': case_states,
    }


def lbfgs_inverse_solver_scipy(mesh_info, bc_info=None, U_measured=None, E_init=None,
                               gamma=1e-6, E_min=0.001, E_max=1000.0,
                               max_iter=2000, ftol=1e-12, gtol=1e-8, nu=0.30,
                               regularization_mode='gradient',
                               max_fun=15000, observation_cases=None, regularization_options=None):
    """Solve the inverse problem using SciPy's L-BFGS-B optimizer in m = ln(E) space."""
    del E_max
    from .material import MaterialInfo

    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError('gamma must be nonnegative and finite')
    if observation_cases is not None:
        observation_cases = tuple(observation_cases)
        if not observation_cases:
            raise ValueError('observation_cases cannot be empty')
        for case in observation_cases:
            if case.observation.H.shape[1] != mesh_info.n_dof:
                raise ValueError('Observation operator does not match the inversion mesh')
        bc_info = observation_cases[0].bc_info
    elif bc_info is None or U_measured is None:
        raise ValueError('Provide observation_cases or bc_info and full nodal U_measured')


    if regularization_mode != 'gradient':
        raise ValueError(f"Unknown regularization mode: {regularization_mode!r}")

    if mesh_info.M is None:
        mesh_info.assemble_mass_matrix()
    mesh_info.get_regularization_matrix()

    if E_init is None:
        E_vec0 = E_min + 0.5 * np.ones(mesh_info.n_nod)
    else:
        E_vec0 = np.asarray(E_init, dtype=float).copy()

    if E_vec0.shape != (mesh_info.n_nod,) or not np.all(np.isfinite(E_vec0) & (E_vec0 > 0)):
        raise ValueError('E_init must be a positive finite nodal vector')

    m_vec0 = np.log(E_vec0)
    material_info = MaterialInfo(nu=nu)

    print("Starting L-BFGS-B optimization in m = ln(E) space...")
    print(f"  Initial modulus: min={E_vec0.min():.4f}, max={E_vec0.max():.4f}, mean={E_vec0.mean():.4f}")
    print(f"  Max iterations: {max_iter}, ftol: {ftol:.2e}, gtol: {gtol:.2e}")

    evaluation_counter = [0]
    state_cache = {'m': np.array(m_vec0, copy=True), 'state': None}

    initial_state = _evaluate_inverse_state(
        mesh_info, bc_info, U_measured, material_info, gamma, E_vec0,
        iteration=1, regularization_mode=regularization_mode,
        observation_cases=observation_cases,
        regularization_options=regularization_options,
    )
    state_cache['state'] = initial_state

    cost_history = [initial_state['objective']]
    cost_tar_history = [initial_state['cost_tar']]
    cost_reg_history = [initial_state['cost_reg']]
    gradient_norms = [np.linalg.norm(initial_state['grad_m'])]

    def objective_and_gradient(m_vec_flat):
        m_vec_use = np.array(m_vec_flat, copy=False)
        E_vec = np.exp(m_vec_use)
        evaluation_counter[0] += 1
        state = _evaluate_inverse_state(
            mesh_info,
            bc_info,
            U_measured,
            material_info,
            gamma,
            E_vec,
            iteration=evaluation_counter[0] + 1,
            regularization_mode=regularization_mode,
            observation_cases=observation_cases,
            regularization_options=regularization_options,
        )
        state_cache['m'] = np.array(m_vec_use, copy=True)
        state_cache['state'] = state
        return state['objective'], state['grad_m']

    def callback(xk):
        m_current = np.array(xk, copy=False)
        state = state_cache['state']

        if state is None or state_cache['m'] is None or not np.array_equal(m_current, state_cache['m']):
            state = _evaluate_inverse_state(
                mesh_info,
                bc_info,
                U_measured,
                material_info,
                gamma,
                np.exp(m_current),
                iteration=evaluation_counter[0] + 1,
                regularization_mode=regularization_mode,
                observation_cases=observation_cases,
                regularization_options=regularization_options,
            )
            state_cache['m'] = np.array(m_current, copy=True)
            state_cache['state'] = state

        cost_history.append(state['objective'])
        cost_tar_history.append(state['cost_tar'])
        cost_reg_history.append(state['cost_reg'])
        gradient_norms.append(np.linalg.norm(state['grad_m']))

        accepted_iterations = len(cost_history) - 1
        if accepted_iterations > 0 and accepted_iterations % 10 == 0:
            print(f"  Iteration {accepted_iterations:4d}: "
                  f"Cost = {state['objective']:.6e}, "
                  f"||grad_m|| = {gradient_norms[-1]:.6e}")

    result = minimize(
        fun=objective_and_gradient,
        x0=m_vec0,
        method='L-BFGS-B',
        jac=True,
        options={
            'maxiter': max_iter,
            'maxfun': max_fun,
            'ftol': ftol,
            'gtol': gtol,
            'disp': False,
            'maxls': 50,
            'maxcor': 10,
        },
        callback=callback,
    )

    if state_cache['m'] is not None and np.array_equal(result.x, state_cache['m']):
        final_state = state_cache['state']
    else:
        final_state = _evaluate_inverse_state(
            mesh_info,
            bc_info,
            U_measured,
            material_info,
            gamma,
            np.exp(result.x),
            iteration=evaluation_counter[0] + 1,
            regularization_mode=regularization_mode,
            observation_cases=observation_cases,
            regularization_options=regularization_options,
        )

    E_final = final_state['E_vec']

    print(f"  Optimization completed: {result.message}")
    print(f"  Final modulus: min={E_final.min():.4f}, max={E_final.max():.4f}, mean={E_final.mean():.4f}")

    return {
        'E_final': E_final,
        'U_final': final_state['forw_U'],
        'cost_history': np.array(cost_history),
        'cost_tar_history': np.array(cost_tar_history),
        'cost_reg_history': np.array(cost_reg_history),
        'grad_norm_history': np.array(gradient_norms),
        'gradient_norms': np.array(gradient_norms),
        'cond_H_history': np.ones(len(gradient_norms)),
        'n_iterations': int(result.nit),
        'n_evaluations': int(evaluation_counter[0] + 1),
        'converged': bool(result.success),
        'message': str(result.message),
        'final_cost': final_state['objective'],
        'residual_norm': final_state['residual_norm'],
        'regularization_norm': final_state['regularization_norm'],
        'regularization_mode': regularization_mode,
        'final_gradient': final_state['grad_m'],
        'final_grad_tar': final_state['grad_tar_m'],
        'final_grad_reg': final_state['grad_reg_m'],
        'case_states': final_state['case_states'],
        'data_mode': 'observation_cases' if observation_cases is not None else 'nodal_mass',
    }
