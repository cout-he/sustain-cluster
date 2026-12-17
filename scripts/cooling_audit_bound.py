"""Offline HVAC-cost benchmark on common 4h states. No integer variables in online MPC.

Hold the controller's affine IT and RC model fixed. For positive prices, tangent
underestimators on the two convex branches with one binary per interval provide
a lower bound. Reprice candidate cooling schedules with the physical chiller
and re-optimize just the BESS to obtain feasible upper bounds. The gap covers
cooling decisions under this shared model only.
"""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import vstack, hstack, csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cooling_audit_replay import CACHE, OUT, MONTHS, configs, unpack, make_controller
from algorithms.cooling_mpc import solve_cooling

H = 16
Q = 9*np.arange(H) + 6
P = Q + 1


def shared_lp(ctrl, fc):
    # The affine model puts its HVAC equations last. Retain the remaining
    # grid, storage, thermal and terminal constraints exactly as implemented.
    p = ctrl.plant.cooling
    with patch("algorithms.cooling_mpc.linprog", wraps=linprog) as spy:
        solve_cooling(ctrl, fc, p.state[0], ctrl.battery.energy_kwh, 0., None, power_model="affine")
    c, u, d, a, b, bounds = spy.call_args_list[0].args
    assert a.shape == (5*H, 9*H) and u.shape[0] == 30*H+1
    return c, u, d, a[:4*H], b[:4*H], bounds


def tangents(plant, eq, limit, knots=25):
    cap, eir, wse = eq
    # z=0 denotes cycling, z=1 normal. At pure free cooling only z=0 is needed.
    threshold = np.minimum(limit, plant.min_plr*cap/np.maximum(1-wse, 1e-12))
    rows, rhs = [], []
    i = np.arange(H)
    band = np.zeros((H, H*10))
    band[i, Q] = 1
    band[i, H*9+i] = -(limit-threshold)
    rows.append(band)
    rhs.append(threshold)
    band = np.zeros_like(band)
    band[i, Q] = -1
    band[i, H*9+i] = threshold
    rows.append(band)
    rhs.append(np.zeros(H))

    for high in (False, True):
        start, end = (threshold, limit) if high else (np.zeros(H), threshold)
        for f in np.linspace(0, 1, knots):
            q = start + f*(end-start)
            power, _, _, reject = plant.power(q, eq)
            if high:
                dc = eir*(1-wse)*(.3286421 + 2*.4344939*q*(1-wse)/cap)
            else:
                dc = plant.power(threshold, eq)[1] / threshold
            dtower = 3*plant.p.tower_fraction*(reject/plant.nominal)**2*(1+dc)/(1+1/plant.ref_cop)**3
            slope = dc + dtower + plant.p.pump_fraction
            intercept = power - slope*q
            # Inactive tangent never exceeds zero after subtracting M.
            big_m = np.maximum(0., intercept + slope*limit)
            a = np.zeros_like(band)
            a[i, Q], a[i, P] = slope, -1
            a[i, H*9+i] = big_m if high else -big_m
            rows.append(a)
            rhs.append(-intercept + (big_m if high else 0.))
    return csr_matrix(np.vstack(rows)), np.concatenate(rhs), threshold < limit


def benchmark(ctrl, fc):
    p = ctrl.plant.cooling
    price = fc.price_usd_per_kwh + ctrl.carbon_price*fc.carbon_kg_per_kwh
    assert np.all(price > 0)
    offset = ctrl.battery.energy_kwh * price.mean()*ctrl.battery.discharge_efficiency
    c, u, d, a, b, bounds = shared_lp(ctrl, fc)
    eq = p.equipment(fc.wet_bulb_c)
    cuts, rhs, allow_high = tangents(p, eq, p.limit(eq))
    matrix = vstack([hstack([vstack([a,u]), csr_matrix((len(b)+len(d),H))]), cuts])
    low = np.r_[b, np.full(len(d)+len(rhs), -np.inf)]
    high = np.r_[b, d, rhs]
    lb = np.array([-np.inf if i is None else i for i,j in bounds])
    ub = np.array([np.inf if j is None else j for i,j in bounds])
    res = milp(np.r_[c, np.zeros(H)], integrality=np.r_[np.zeros(len(c)), np.ones(H)],
               bounds=Bounds(np.r_[lb,np.zeros(H)], np.r_[ub,allow_high.astype(float)]),
               constraints=LinearConstraint(matrix, low, high),
               options=dict(time_limit=2., mip_rel_gap=1e-5))
    if res.x is None or not np.isfinite(res.mip_dual_bound):
        raise RuntimeError(res.message)
    lower = res.mip_dual_bound + offset

    def reprice(q):
        powers = p.power(q, eq)[0]
        fixed = bounds.copy()
        for index, value in zip(np.r_[Q,P], np.r_[q,powers]):
            fixed[index] = (value, value)
        exact = linprog(c,u,d,a,b,fixed,method="highs")
        if not exact.success:
            raise RuntimeError(exact.message)
        x = exact.x.reshape(H,9)
        assert np.minimum(x[:,1], x[:,2]).max() < 1e-6
        assert exact.fun + offset >= lower - 1e-5
        return exact.fun + offset, x[:,8].sum()

    upper, violation = reprice(res.x[Q])
    out = dict(lower_usd=lower, reference_usd=upper, ref_width_pct=100*(upper-lower)/lower,
               reference_slack=violation, mip_status=res.status)
    for name, mode in [("pwl10","default"), ("affine","affine"), ("split10","split")]:
        sol = solve_cooling(ctrl, fc, p.state[0], ctrl.battery.energy_kwh, 0., None, power_model=mode)
        value, slack = reprice(sol.cooling_kw)
        out[name+"_usd"] = value
        out[name+"_gap_upper_pct"] = 100*(value-lower)/lower
        out[name+"_slack"] = slack
    return out


def main():
    rows = []
    controllers = {i: make_controller(c, "pwl10") for i,c in configs().items()}
    for month in MONTHS:
        data = np.load(CACHE / f"{month:02d}.npy")
        for site, ctrl in controllers.items():
            for t in (0,24,48,72):
                row = data[data[:,0]==site][t]
                ctrl.plant.cooling.state[:] = row[1:3]
                ctrl.battery.energy_kwh = row[3]
                vals = benchmark(ctrl, unpack(row))
                rows.append(dict(month=month, site=site, step=t, **vals))
            print(month,site,len(rows),flush=True)
        pd.DataFrame(rows).to_csv(OUT / "E4_bounds.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
