"""Active-set sensitivity of grid CO2 to a vector of IT load perturbations.

Lindberg et al. (2203.00826, II) and Valenzuela et al. (2302.14282).
The site LP minimizes cost. Compute both metered emissions and the carbon
component of the existing monetary shadow price. No grid OPF is assumed.
"""
import numpy as np


def marginal_emissions(A, U, solution, grid, intensity, electric_factor, thermal, minute,
                       final_soc, dt, discharge_efficiency):
    """Return two kg/kWh vectors, or two Nones if the basis cannot be certified.

    Holding forecast, initial state and storage directions fixed, differentiate
    H x = b + D L at the economic optimum. The time step cancels between
    grid kWh and IT kWh. Only active rows have to be materialized.
    """
    h = len(grid)
    n = h*len(minute)
    eq = np.zeros((A.shape[0], h))
    k = np.arange(h)
    eq[k, k] = electric_factor
    eq[2*h + k, k] = thermal[0]
    eq[3*h + k, k] = thermal[1]
    # For minute inlet upper/lower limits the free temperature enters
    # the RHS with opposite signs. All other inequalities have constant RHS.
    active = np.flatnonzero(solution.ineqlin.residual <= 1e-7)
    rhs = np.zeros((len(active), h))
    offset = active - (U.shape[0] - 2*n)
    for row in np.flatnonzero(offset >= 0):
        band, slot = divmod(int(offset[row]), n)
        step, which = divmod(slot, len(minute))
        rhs[row, step] = (1 if band else -1) * minute[which]

    lo, hi = solution.lower, solution.upper
    fixed = (lo.residual <= 1e-7) & (hi.residual <= 1e-7)
    bound = (lo.residual <= 1e-7) | (hi.residual <= 1e-7)
    strong = np.r_[np.ones(A.shape[0], bool),
                   np.abs(solution.ineqlin.marginals[active]) > 1e-10,
                   (fixed | (np.abs(lo.marginals) + np.abs(hi.marginals) > 1e-10))[bound]]
    H = np.vstack((A.toarray(), U[active].toarray(), np.eye(A.shape[1])[bound]))
    D = np.vstack((eq, rhs, np.zeros((bound.sum(), h))))
    # Nonzero dual rows must remain tight at any primal optimum. Reject
    # ambiguous bases and check all additional tight rows, including weak ones.
    if strong.sum() < H.shape[1]:
        return None, None
    dx, _, rank, _ = np.linalg.lstsq(H[strong], D[strong], rcond=None)
    if rank != H.shape[1] or not np.allclose(H @ dx, D, atol=1e-8, rtol=1e-8):
        return None, None
    physical = np.asarray(intensity) @ dx[grid]
    # V(L, alpha) includes -mean(price + alpha*CI) * eta_dis * SoC_T.
    # On this basis d(shadow)/d(alpha) accounts for the terminal credit too.
    net = physical - np.mean(intensity)*discharge_efficiency*dx[final_soc]/dt
    return physical, net
