"""Trace marginal carbon from local LP derivatives through dispatch, without training."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPORT = ROOT / "experiment_reports/marginal_carbon"
OUT = REPORT / "transfer"
KEY = ["window", "step", "uid"]
SITE = KEY + ["site"]
SIGNALS = ["ci_kg", "marginal_kg", "net_kg", "refresh_kg", "refresh_net_kg"]


def finite_loads(probes):
    """Re-solve for whole tasks at the previous and realized plan origins.

    The latter sees post-routing aggregate forecasts, so it is diagnostic only.
    Keep each plan's original horizon. The earlier LP may move the pre-job slot.
    """
    from scripts.carbon_diagnostic import read_trace, solve_snapshot, configs, make_controller, unpack
    records = []
    controllers = {k: make_controller(c, "pwl10") for k, c in configs().items()}
    for i in range(4):
        tapes, cases, meta = read_trace(i)
        kw = {(c["step"], c["uid"], c["site"]): c["kw"] for c in cases}
        day = probes[probes.window == meta["window"]]
        if len(day) != 2*len(kw):
            raise ValueError("Probe count does not match the stored trajectory")
        for (step, site), group in day.groupby(["step", "site"]):
            mpc = controllers[site]
            dt = mpc.battery.timestep_h
            plans = []
            for lag in (1, 0):
                row = tapes[site][step-lag]
                base = solve_snapshot(mpc, row, marginal=True)
                if base.marginal_carbon_trajectory is None:
                    raise ValueError("Uncertified local basis")
                plans.append((row, base, unpack(row).carbon_kg_per_kwh))
            for job in group.itertuples():
                result = {k: getattr(job, k) for k in SITE + ["delay"]}
                for lag, (row, base, ci) in zip((1, 0), plans):
                    pulse = np.zeros(len(ci))
                    start = lag + job.delay
                    pulse[start:start+job.slots] = kw[step, job.uid, site]
                    np.testing.assert_allclose(pulse.sum()*dt, job.it_kwh)
                    alt = solve_snapshot(mpc, row, pulse)
                    change = (alt.grid_kw - base.grid_kw)*dt
                    label = "previous" if lag else "current"
                    result[label+"_lp_kg"] = ci @ change + job.tx_kg
                    result[label+"_derivative_kg"] = base.marginal_carbon_trajectory @ pulse*dt + job.tx_kg
                    if lag:
                        result["prior_slot_kg"] = change[0]*ci[0]
                        np.testing.assert_allclose(result["previous_derivative_kg"], job.marginal_kg,
                                                   atol=1e-8, rtol=1e-7)
                records.append(result)
    return pd.DataFrame(records)


def compare_options(group, truth, signal):
    """Excess kg per choice, averaging all predictors tied for the minimum."""
    actual, score = group[truth].to_numpy(), group[signal].to_numpy()
    if len(actual) < 2 or not np.isfinite([actual, score]).all():
        raise ValueError("Missing or non-finite alternatives")
    chosen = np.abs(score - score.min()) <= 1e-9
    loss = actual[chosen] - actual.min()
    return loss.mean(), (loss <= 1e-8).mean()


def compare_adjacent(pulses):
    key = ["window", "step", "site"]
    if not pulses.groupby(key).slot.apply(lambda v: sorted(v) == list(range(16))).all():
        raise ValueError("Incomplete adjacent LP slots")
    signals = ["ci_kg", "shadow_usd", "marginal_kg"]
    delta = pulses.sort_values(key + ["slot"]).groupby(key)[["actual_kg", *signals]].diff()
    d = delta[delta.actual_kg.abs() > 1e-8]
    if not np.isfinite(d.to_numpy()).all():
        raise ValueError("Incomplete signals")
    rows = []
    for name in signals:
        wrong = (np.sign(d[name]) != np.sign(d.actual_kg)).astype(float)
        wrong[d[name].abs() <= 1e-9] = .5
        rows.append(dict(signal=name, pairs=len(delta)-pulses.groupby(key).ngroups,
                         non_tied=len(d), accuracy=1-wrong.mean(),
                         total_excess_kg=wrong @ d.actual_kg.abs()))
    return pd.DataFrame(rows)


def summarize(probes, finite, branches):
    join = SITE + ["delay"]
    df = probes.merge(finite, on=join, how="outer", validate="1:1", indicator=True)
    if not df._merge.eq("both").all() or not df.groupby(SITE).delay.apply(
            lambda v: sorted(v) == [0, 1]).all():
        raise ValueError("Mismatched probe pairs")
    now = df[df.delay == 0].drop(columns="_merge").merge(
        branches, on=SITE+["sample"], how="outer", validate="1:1", indicator=True)
    if (not now._merge.eq("both").all() or not now.horizon.eq(16).all()
            or now.inputs_sha256.isna().any() or now.groupby(KEY).inputs_sha256.nunique().ne(1).any()):
        raise ValueError("Mismatched closed-loop outcomes")
    now["system_kg"] = 1000*now.Total_CO2_t
    rows = []
    for kind, data, key in [("site", now, KEY), ("time", df, SITE)]:
        for ident, g in data.groupby(key):
            for target in ["previous_lp_kg", "current_lp_kg", "actual_16_kg", "actual_end_kg", "system_kg"]:
                if target not in g:
                    continue
                for signal in SIGNALS + ["current_derivative_kg"]:
                    loss, hit = compare_options(g, target, signal)
                    rows.append(dict(**dict(zip(key, ident)), decision=kind, target=target,
                                     signal=signal, excess_kg=loss, hit=hit))
    rows = pd.DataFrame(rows)
    keys = ["decision", "target", "signal"]
    stats = rows.groupby(keys, as_index=False).agg(n=("hit", "size"), accuracy=("hit", "mean"),
                                                   total_excess_kg=("excess_kg", "sum"))
    errors = []
    for target in ("previous_lp_kg", "current_lp_kg", "actual_16_kg", "actual_end_kg"):
        for signal in SIGNALS + ["current_derivative_kg"]:
            err = (df[target]-df[signal]).abs()
            errors.append(dict(target=target, signal=signal, n=len(err), mae_kg=err.mean(),
                               wape=err.sum()/df[target].abs().sum()))
    differences = []
    for reference, candidate in [("ci_kg", "marginal_kg"), ("ci_kg", "refresh_kg"),
                                 ("marginal_kg", "refresh_kg")]:
        for ident, g in now.groupby(KEY):
            if any(((g[s]-g[s].min()).abs() <= 1e-9).sum() != 1 for s in (reference, candidate)):
                raise ValueError("Tied site choice needs separate attribution")
            c, m = (g.loc[g[s].idxmin()] for s in (reference, candidate))
            if c.site == m.site:
                continue
            differences.append(dict(**dict(zip(KEY, ident)), reference=reference, candidate=candidate,
                                    reference_site=c.site, candidate_site=m.site,
                                    **{k: m[k]-c[k] for k in ["previous_lp_kg", "current_lp_kg",
                                       "actual_16_kg", "actual_end_kg", "system_kg", "Finished_Tasks",
                                       "Battery_Final_Stored_kWh", "Remaining_Backlog_IT_MWh", "other_sla"]}))
    for diff in differences:
        diff["without_case_kg"] = sum(d["system_kg"] for d in differences if d is not diff
                                     and d["candidate"] == diff["candidate"] and d["reference"] == diff["reference"])
    return stats, pd.DataFrame(differences), pd.DataFrame(errors)


def main():
    probes = pd.read_csv(REPORT/"probes.csv")
    OUT.mkdir(exist_ok=True)
    if "--summary" in sys.argv:
        finite = pd.read_csv(OUT/"finite.csv")
    else:
        finite = finite_loads(probes)
        finite.to_csv(OUT/"finite.csv", index=False)
    branches = pd.concat([pd.read_csv(REPORT/f"closed_loop/h16_w{i}.csv") for i in range(4)])
    refresh = pd.concat([pd.read_csv(OUT/f"refresh_{i}.csv") for i in range(4)])
    finite = finite.merge(refresh, on=SITE+["delay"], how="outer", validate="1:1")
    stats, changes, errors = summarize(probes, finite, branches)
    adjacent = compare_adjacent(pd.read_csv(REPORT/"lp_pulses.csv"))
    for name, data in [("adjacent", adjacent), ("ranking", stats), ("changes", changes), ("errors", errors)]:
        data.to_csv(OUT/f"{name}.csv", index=False, float_format="%.12g")
    print(adjacent.to_string(index=False))
    print(stats.pivot(index=["decision", "target"], columns="signal", values="total_excess_kg"))
    print(changes.to_string(index=False))


if __name__ == "__main__":
    main()
