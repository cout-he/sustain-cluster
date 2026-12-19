"""Heat-removal LP for cooling_v3. Cost sensitivities are local to the frozen LP."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from algorithms.lower_convex_mpc import MPCSolution


def solve_cooling(mpc, forecast, zone, energy, first_it_delta_kw, it_delta_kw,
                  *, power_model="default", first_band=None, compute_carbon=False):
    """Optional audit models leave the production control path unchanged.

    'affine' fits a separate line to each weather-dependent physical curve.
    'split' enumerates the first interval's cycling/normal regimes. Later
    intervals retain the normal LP forecast. Each candidate is still an LP.
    """
    if power_model not in ("default", "affine", "split"):
        raise ValueError(power_model)
    if compute_carbon and power_model != "default":
        raise ValueError("Carbon sensitivity is defined for the production LP only")
    plant, battery, h = mpc.plant.cooling, mpc.battery, mpc.horizon
    dt = battery.timestep_h
    if dt != plant.dt:
        raise ValueError("Cooling and storage must use the same timestep")
    effective = forecast.price_usd_per_kwh + mpc.carbon_price * forecast.carbon_kg_per_kwh
    # Fit IT(T) to the inlet band. The executed step always uses the measured
    # inlet. Future steps include thermal feedback in grid and RC constraints.
    base = plant.it_kw(forecast.loads, zone)
    cold = plant.it_kw(forecast.loads, 18.)
    slope_it = (plant.it_kw(forecast.loads, 26.) - cold) / 8
    slope_it[0] = 0.
    it = cold - 18 * slope_it
    it[0] = base[0]
    it[0] += first_it_delta_kw
    if it_delta_kw is not None:
        it += it_delta_kw
    eqpt = plant.equipment(forecast.wet_bulb_c)
    limits = plant.limit(eqpt)
    cap, _, wse = eqpt
    if power_model == "split" and wse[0] < 1 and effective[0] > 0:
        cutoff = min(limits[0], plant.min_plr * cap[0] / (1 - wse[0]))
        if first_band is None:
            alternatives = [solve_cooling(mpc, forecast, zone, energy, first_it_delta_kw,
                                          it_delta_kw, power_model="split", first_band=band)
                            for band in (["low", "high"] if cutoff < limits[0] else ["low"])]
            return min(alternatives, key=lambda s: s.objective_usd)

    grid, charge, discharge, soc, air, mass, q, power, slack = range(9)
    ix = np.arange(h * 9).reshape(h, 9)
    obj = np.zeros_like(ix, dtype=float)
    obj[:, grid] = dt * effective
    obj[:, [charge, discharge]] = dt * battery.degradation_usd_per_kwh
    obj[:, slack] = mpc.thermal_penalty
    obj[-1, soc] = -np.mean(effective) * battery.discharge_efficiency

    # Equality blocks: grid, storage, inlet, server mass.
    A = np.zeros((4*h, ix.size))
    b = np.zeros(4*h)
    tmat = plant.transition
    temp = ix[:, [air, mass]]
    initial = np.array([zone, plant.state[1]])
    bounds = []
    for t, r in enumerate(ix):
        A[t, r[[grid, charge, discharge, power]]] = [1, -1, 1, -1]
        b[t] = plant.electric_factor * it[t]
        A[h+t, r[[soc, charge, discharge]]] = [
            1, -dt*battery.charge_efficiency, dt/battery.discharge_efficiency]
        rows = np.array([2*h+t, 3*h+t])
        A[rows, temp[t]] = 1
        A[rows, r[q]] = -tmat[:, 3]
        b[rows] = tmat[:, 2:] @ [it[t], -plant.crah_kw, forecast.ambient_c[t]]
        if t:
            A[h+t, ix[t-1, soc]] = -1
            A[np.ix_(rows, temp[t-1])] = -tmat[:, :2]
            A[t, ix[t-1, air]] = -plant.electric_factor * slope_it[t]
            A[rows, ix[t-1, air]] -= tmat[:, 2] * slope_it[t]
        else:
            b[h] = energy
            b[rows] += tmat[:, :2] @ initial
        bounds.extend([(0, None), (0, battery.power_limit_kw), (0, battery.power_limit_kw),
                       (battery.min_energy_kwh, battery.max_energy_kwh),
                       (None, None), (None, None), (0, limits[t]), (0, None), (0, None)])

    # Normal unloading curve is convex. Extend it to zero only for the LP.
    # For low forecast PLR use the cycling slope. Nonpositive prices need an
    # equality to prevent artificial consumption through epigraph slack.
    knots = np.linspace(0, 1, plant.p.segments + 1)[:, None] * limits
    watts = plant.power(knots, eqpt, cycling=False)[0]
    slopes = np.diff(watts, axis=0) / np.diff(knots, axis=0)
    if np.min(np.diff(slopes, axis=0), initial=0) < -1e-8:
        raise ValueError("Nonconvex normal-load HVAC approximation")
    offsets = watts[:-1] - slopes * knots[:-1]
    ref = np.clip(base + plant.crah_kw, 1e-6, limits)
    low = (wse < 1) & (ref * (1 - wse) < plant.min_plr * cap)
    affine = (effective <= 0) | low
    if power_model == "affine":
        affine[:] = True
    if first_band is not None:
        # The low branch interpolates the *cycling* curve including auxiliaries.
        affine[0] = first_band == "low"
        bounds[ix[0, q]] = (0, cutoff) if affine[0] else (cutoff, limits[0])
        ref[0] = cutoff
    if affine.any():
        sel = ix[affine]
        extra = np.zeros((len(sel), ix.size))
        extra[np.arange(len(sel)), sel[:, power]] = 1
        slope = (plant.power(ref, eqpt)[0] - plant.crah_kw) / ref
        intercept = np.full(h, plant.crah_kw)
        if power_model == "affine":
            slope, intercept = fit_affine(plant, eqpt)
        extra[np.arange(len(sel)), sel[:, q]] = -slope[affine]
        A = np.vstack((A, extra))
        b = np.r_[b, intercept[affine]]

    seg, steps = np.nonzero(np.broadcast_to(~affine, slopes.shape))
    # Check all minute samples within each interval (endpoints above).
    guard = plant.minute_air[:-1]
    ti = np.repeat(np.arange(h), len(guard))
    g = np.tile(guard, (h, 1))
    n = len(ti)
    U = np.zeros((2*h + 1 + len(seg) + 2*n, ix.size))
    k = np.arange(h)
    U[k, ix[:, air]], U[k, ix[:, slack]] = 1, -1
    U[h+k, ix[:, air]], U[h+k, ix[:, slack]] = -1, -1
    # Avoid draining thermal headroom for free at the end of a finite horizon.
    U[2*h, temp[-1]] = plant.cap / plant.cap.sum()
    U[2*h, ix[-1, slack]] = -1
    j = 2*h + 1 + np.arange(len(seg))
    U[j, ix[steps, q]] = slopes[seg, steps]
    U[j, ix[steps, power]] = -1
    upper = mpc.thermal.maximum_c - mpc.thermal.margin_c - plant.p.hotspot_k
    lower = 18. + mpc.thermal.margin_c
    d = np.r_[np.full(h, upper), np.full(h, -lower),
              min(upper, mpc.thermal.initial_c + plant.p.server_rise_k * (1-plant.p.air_share)),
              -offsets[seg, steps]]
    free = g[:, 2]*it[ti] - g[:, 3]*plant.crah_kw + g[:, 4]*forecast.ambient_c[ti]
    free[:len(guard)] += guard[:, :2] @ initial
    hi = U[-2*n:-n]
    hi[np.arange(n), ix[ti, q]] = g[:, 3]
    future = np.flatnonzero(ti > 0)
    hi[future, ix[ti[future]-1, air]] = g[future, 0] + g[future, 2]*slope_it[ti[future]]
    hi[future, ix[ti[future]-1, mass]] = g[future, 1]
    U[-n:] = -hi
    hi[np.arange(n), ix[ti, slack]] = -1
    U[-n + np.arange(n), ix[ti, slack]] = -1
    d = np.r_[d, upper - free, free - lower]
    A, U = csr_matrix(A), csr_matrix(U)
    for _ in range(h + 1):
        result = linprog(obj.ravel(), U, d, A, b, bounds, method="highs")
        if not result.success:
            raise RuntimeError(f"Cooling MPC failed: {result.message}")
        x = result.x.reshape(ix.shape)
        simultaneous = np.flatnonzero((x[:, charge] > 1e-7) & (x[:, discharge] > 1e-7))
        if not simultaneous.size:
            break
        for t in simultaneous:
            net = x[t, charge]*battery.charge_efficiency - x[t, discharge]/battery.discharge_efficiency
            bounds[ix[t, discharge if net >= 0 else charge]] = (0, 0)
    else:
        raise RuntimeError("Failed to resolve storage directions")

    mu = result.eqlin.marginals
    direct = mu[:h] / dt
    heat = tmat[:, 2] @ mu[2*h:4*h].reshape(2, h) / dt
    hi_mu, lo_mu = result.ineqlin.marginals[-2*n:].reshape(2, h, len(guard))
    heat += (lo_mu - hi_mu) @ guard[:, 2] / dt
    factor = np.full(h, plant.electric_factor)
    shadow = direct * factor + heat
    carbon = net_carbon = None
    if compute_carbon:
        from algorithms.marginal_carbon import marginal_emissions
        carbon, net_carbon = marginal_emissions(
            A, U, result, ix[:, grid], forecast.carbon_kg_per_kwh,
            plant.electric_factor, tmat[:, 2], guard[:, 2],
            ix[-1, soc], dt, battery.discharge_efficiency)
    return MPCSolution(
        setpoint_c=x[:, air].copy(), zone_c=x[:, air], grid_kw=x[:, grid],
        energy_kwh=x[:, soc], charge_kw=x[:, charge], discharge_kw=x[:, discharge],
        thermal_slack_c=x[:, slack], objective_usd=float(result.fun),
        power_dual_usd_per_kwh=direct[0], thermal_limit_dual=-result.ineqlin.marginals[0],
        thermal_sensitivity=heat[0], marginal_pue=factor[0], shadow_price=shadow[0],
        shadow_price_trajectory=shadow, power_dual_trajectory=direct,
        thermal_sensitivity_trajectory=heat, marginal_pue_trajectory=factor,
        cooling_kw=x[:, q], hvac_kw=x[:, power], server_mass_c=x[:, mass],
        marginal_carbon_trajectory=carbon, net_carbon_trajectory=net_carbon)


def fit_affine(plant, eqpt):
    """Least-squares baseline, with no information from the optimized schedule."""
    x = np.linspace(0, 1, 101)[:, None] * np.atleast_1d(plant.limit(eqpt))
    y = plant.power(x, eqpt)[0]
    dx = x - x.mean(axis=0)
    slope = (dx * (y - y.mean(axis=0))).sum(axis=0) / (dx**2).sum(axis=0)
    return slope, y.mean(axis=0) - slope*x.mean(axis=0)
