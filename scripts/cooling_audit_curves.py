"""E1/E2 curve and derivative audits. E5 aggregation. Run after the E5 traces."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cooling_audit_replay import OUT, MONTHS, configs
from envs.sustaindc.cooling_v3 import CoolingPlant
from algorithms.cooling_mpc import fit_affine


def lower_hull(x, y):
    """Lower convex hull of discrete points. No extrapolation."""
    hull = []
    for i in range(len(x)):
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (y[b]-y[a])*(x[i]-x[b]) < (y[i]-y[b])*(x[b]-x[a]):
                break
            hull.pop()
        hull.append(i)
    return x[hull], y[hull]


def models(p, eq, q):
    limit = p.limit(eq)
    cutoff = min(limit, p.min_plr*eq[0]/max(1-eq[2], 1e-12))
    m, b = fit_affine(p, eq)
    yield "affine", m[0]*q+b[0], np.full_like(q, m[0])
    # Optimistic comparator: refit a single line *only* on the region
    # under test; not available to an online controller before choosing Q.
    for low in (True, False):
        if eq[2] == 1:
            break
        sel = (q < cutoff) if low else (q > cutoff)
        if sel.sum() < 2:
            continue
        a, b0 = np.polyfit(q[sel], p.power(q[sel],eq)[0], 1)
        yield ("fit_cycling" if low else "fit_normal"), a*q+b0, np.full_like(q,a)
    for n in (1, 5, 10, 20, 40):
        x = np.linspace(0, limit, n+1)
        y = p.power(x, eq, cycling=False)[0]
        s = np.diff(y)/np.diff(x)
        j = np.searchsorted(x, q, side="right").clip(1,n)-1
        out, slope = np.interp(q,x,y), s[j]
        yield f"normal{n}", out, slope
        if n == 10:
            # Compare the discrete lower hull of physical anchors to the
            # normal-branch extension and the explicit two-region surrogate.
            xx, yy = lower_hull(x, p.power(x, eq)[0])
            ii = np.searchsorted(xx, q, side="right").clip(1,len(xx)-1)-1
            yield "hull10", np.interp(q,xx,yy), (np.diff(yy)/np.diff(xx))[ii]
            low = (q < cutoff) & (eq[2] < 1)
            cycling = (p.power(cutoff, eq)[0]-p.crah_kw)/cutoff
            yield "split10", np.where(low,p.crah_kw+cycling*q,out), np.where(low,cycling,slope)


def curves():
    rows = []
    for site, cfg in configs().items():
        p = CoolingPlant(cfg)
        for wet in (-2., 4., 10., 18., 24., 30., 32.):
            eq = p.equipment(wet)
            limit = p.limit(eq)
            # Midpoints avoid all uniform PWL knots. Evaluate the smooth
            # one-sided domains separately near the unloading transition.
            q = limit*(np.arange(4000)+.5)/4000
            plr = q*(1-eq[2])/eq[0]
            y = p.power(q, eq)[0]
            eps = limit*1e-6
            dy = (p.power(q+eps, eq)[0] - p.power(q-eps, eq)[0])/(2*eps)
            masks = {"all": np.ones(len(q), bool)}
            if eq[2] < 1:
                masks.update(normal=plr > p.min_plr, cycling=plr < p.min_plr)
            for name, pred, slope in models(p, eq, q):
                for domain, use in masks.items():
                    if name.startswith("fit_") and name != "fit_"+domain:
                        continue
                    if not use.any():
                        continue
                    e = pred[use]-y[use]
                    m = use & (abs(plr-p.min_plr)>2e-6)
                    de = abs(slope[m]-dy[m])
                    rows.append(dict(site=site, wet=wet, wse=eq[2], domain=domain, model=name,
                                     n=use.sum(), power_abs=abs(e).sum(), power_true=y[use].sum(),
                                     slope_abs=de.sum(), slope_true=abs(dy[m]).sum(),
                                     power_wape_pct=100*abs(e).sum()/y[use].sum(),
                                     power_bias_pct=100*e.sum()/y[use].sum(),
                                     max_kw=abs(e).max(), slope_wape_pct=100*de.sum()/abs(dy[m]).sum(),
                                     slope_min=dy[m].min(), slope_max=dy[m].max(),
                                     slope_p95_error=np.quantile(de,.95)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "E1_E2_curves.csv", index=False, float_format="%.10f")
    g = df.groupby(["domain","model"])[["power_abs","power_true","slope_abs","slope_true"]].sum()
    result = pd.DataFrame(dict(power_wape_pct=100*g.power_abs/g.power_true,
                               slope_wape_pct=100*g.slope_abs/g.slope_true))
    result.to_csv(OUT / "E1_E2_summary.csv", float_format="%.6f")
    print(result.round(3))


def pool(prefix):
    frames = [pd.read_csv(OUT / f"{prefix}_{m:02d}.csv") for m in MONTHS]
    df = pd.concat(frames, ignore_index=True)
    out = []
    for (subset, name), z in df.groupby(["Subset", "Method"]):
        n = z.Num_Tasks
        keys = ["MAE_USD", "Replay_MAE_USD", "Top1_Site_Accuracy_Pct", "Replay_Top1_Pct",
                "Replay_Regret_USD", "Replay_Pairs_With_Violation_Pct", "Spearman_Rank_Corr"]
        out.append(dict(subset=subset, method=name, tasks=n.sum(),
                        **{key: np.average(z[key], weights=n) for key in keys}))
    pd.DataFrame(out).to_csv(OUT / f"{prefix}_summary.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    curves()
    pool("E5")
    pool("E5_split")
