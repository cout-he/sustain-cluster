"""Paired ranking, influence analysis and Tucker Eq. 2 conditional moments."""
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parents[1] / "experiment_reports/marginal_carbon"
OUT = REPORT / "closed_loop"
KEY = ["window", "step", "uid", "sample"]
CARBON = ["ci_kg", "fixed_kg", "marginal_kg", "net_kg"]
COST = ["fee_usd", "nominal_usd", "sp_usd"]


def conditional_moments(q, cost, proxy):
    """Exact trace of covariance over sampled sites, in conditional logit space.

    Use the same expected-cost baseline for every target estimator. Both the
    deterministic continuation and restricted menu are part of the estimand.
    """
    q, cost, proxy = (np.asarray(x, dtype=float) for x in (q, cost, proxy))
    if (q.ndim != 1 or len(q) < 2 or q.shape != cost.shape or q.shape != proxy.shape
            or not np.isfinite([q, cost, proxy]).all() or min(q) <= 0
            or not np.isclose(q.sum(), 1., rtol=0, atol=1e-10)):
        raise ValueError("Expected aligned finite outcomes and conditional probabilities")
    score = np.eye(len(q)) - q
    g = (q @ cost - cost)[:, None] * score
    f = (q @ proxy - proxy)[:, None] * score
    corrected = g - f + q @ f
    mean = q @ g
    np.testing.assert_allclose(q @ corrected, mean, rtol=0, atol=1e-10)
    return dict(base_var=q @ np.square(g - mean).sum(1),
                cv_var=q @ np.square(corrected - mean).sum(1),
                grad_sq=mean @ mean, proxy_error_sq=np.square(q @ f - mean).sum(),
                grad_dot=mean @ (q @ f))


def ranking(cost, proxy):
    cost, proxy = np.asarray(cost), np.asarray(proxy)
    if not np.isfinite([cost, proxy]).all():
        raise ValueError("Missing candidate outcome")
    best = np.abs(proxy - min(proxy)) <= 1e-9
    excess = cost[best] - min(cost)
    return dict(regret=excess.mean(), hit=(excess < 1e-8).mean())


def load_paired(horizon):
    probes = pd.read_csv(REPORT / "probes.csv").query("delay == 0")
    branches = pd.concat([pd.read_csv(OUT / f"h{horizon}_w{i}.csv") for i in range(4)])
    pairs = probes.merge(branches, on=KEY + ["site"], how="outer", validate="1:1", indicator=True)
    if (not (pairs._merge == "both").all() or not (pairs.horizon == horizon).all()
            or pairs.checkpoint.nunique(dropna=False) != 1
            or pairs.groupby(KEY).inputs_sha256.nunique().ne(1).any()
            or pairs.inputs_sha256.isna().any()):
        raise ValueError("Incomplete or mismatched interventions")
    pairs["system_kg"] = 1000 * pairs.Total_CO2_t
    return pairs


def evaluate(pairs):
    rows = []
    for key, group in pairs.groupby(KEY):
        info = dict(zip(KEY, key))
        for target, signals in (("system_kg", CARBON), ("raw_usd", COST), ("adjusted_usd", COST)):
            for signal in signals:
                rows.append(dict(**info, target=target, signal=signal,
                                 **ranking(group[target], group[signal]),
                                 **conditional_moments(group.q, group[target], group[signal])))
    return pd.DataFrame(rows)


def aggregate(rows):
    stats = []
    for (target, signal), group in rows.groupby(["target", "signal"]):
        total = group.sum(numeric_only=True)
        stats.append(dict(target=target, signal=signal, n=len(group), accuracy=group.hit.mean(),
                          total_regret=total.regret, mean_regret=group.regret.mean(),
                          variance_ratio=total.cv_var / total.base_var if total.base_var else np.nan,
                          direct_relative_mse=total.proxy_error_sq / total.grad_sq if total.grad_sq else np.nan,
                          opposed=(group.grad_dot < -1e-12).sum(),
                          reduced=(group.cv_var < group.base_var - 1e-12).sum()))
    return pd.DataFrame(stats)


def influence(rows):
    """Positive gap favors the second predictor. Never discard observations."""
    out = []
    for target, g in rows.groupby("target"):
        wide = g.pivot(index=KEY, columns="signal", values="regret")
        left, right = ("nominal_usd", "sp_usd") if target.endswith("usd") else ("fixed_kg", "marginal_kg")
        gap = (wide[left] - wide[right]).rename("gap").reset_index()
        gap["target"], gap["reference"], gap["candidate"] = target, left, right
        gap["without_task"] = gap.gap.sum() - gap.gap
        gap["without_window"] = gap.gap.sum() - gap.groupby("window").gap.transform("sum")
        out.append(gap)
    return pd.concat(out, ignore_index=True)


def disagreement_pairs(frame):
    """Within-prefix differences. Negative values favor the shadow-price route."""
    key = ["window", "ordinal", "step", "uid", "population"]
    if frame.duplicated(key + ["rule"]).any() or set(frame.rule) != {"shadow", "nominal"}:
        raise ValueError("Expected two distinct pricing rules")
    by_rule = frame.set_index(key).sort_index()
    a = by_rule[by_rule.rule == "nominal"]
    b = by_rule[by_rule.rule == "shadow"]
    if (not a.index.equals(b.index) or not a.inputs_sha256.eq(b.inputs_sha256).all()
            or not (a.nominal_usd < b.nominal_usd).all() or not (a.sp_usd > b.sp_usd).all()
            or a.site.eq(b.site).any()):
        raise ValueError("Mismatched or non-disagreeing pair")
    cols = ["adjusted_usd", "raw_usd", "operating_usd", "tx_usd", "work_term_usd",
            "soc_term_usd", "own_sla", "other_sla", "Finished_Tasks", "Remaining_Backlog_IT_MWh",
            "Battery_Final_Stored_kWh", "Thermal_Violation_Count"]
    diff = b[cols] - a[cols]
    diff["co2_kg"] = 1000 * (b.Total_CO2_t - a.Total_CO2_t)
    if not np.isfinite(diff.to_numpy()).all():
        raise ValueError("Missing branch metric")
    np.testing.assert_allclose(diff.adjusted_usd, diff.raw_usd + diff.work_term_usd + diff.soc_term_usd,
                               atol=1e-7)
    np.testing.assert_allclose(diff.raw_usd, diff.operating_usd + 10*(diff.own_sla + diff.other_sla),
                               atol=1e-7)
    return diff.assign(nominal_site=a.site, shadow_site=b.site, duration_min=a.duration_min).reset_index()


def summarize_prices():
    data = pd.concat([pd.read_csv(OUT / f"menu_w{i}.csv") for i in range(4)])
    counts = data.groupby(["window", "dispatch"], as_index=False)[
        ["decisions", "total", "no_fee", "compute", "total_ties"]].sum()
    counts["disagreement_rate"] = counts.total / counts.decisions
    counts.to_csv(OUT / "menu.csv", index=False)
    branches = pd.concat([pd.read_csv(OUT / f"disagree_w{i}.csv") for i in range(4)])
    pairs = disagreement_pairs(branches)
    expected = counts[counts.dispatch == 1].set_index("window").total
    if (len(pairs) != 24 or not pairs.groupby("window").size().eq(6).all()
            or not pairs.window.map(expected).eq(pairs.population).all()):
        raise ValueError("Incomplete disagreement samples")
    pairs.to_csv(OUT / "disagreement.csv", index=False, float_format="%.12g")


def main():
    pairs = load_paired(16)
    rows = evaluate(pairs)
    summary = aggregate(rows)
    pulses = pd.read_csv(REPORT / "decisions.csv").query("decision == 'site'")
    pulses = pulses.rename(columns={"regret_kg": "regret"})
    gaps = influence(pd.concat([pulses, rows], ignore_index=True))
    windows = pd.concat([aggregate(g).assign(window=w) for w, g in rows.groupby("window")])
    for name, data in [("decisions", rows), ("summary", summary), ("windows", windows), ("influence", gaps)]:
        data.to_csv(OUT / f"{name}.csv", index=False, float_format="%.12g")
    print(summary.to_string(index=False))
    print(gaps.groupby("target").gap.agg(["sum", "min", "max"]))
    summarize_prices()


if __name__ == "__main__":
    main()
