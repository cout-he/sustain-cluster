"""E3/E4. Paired control replays using the E6 forecast traces, no PPO."""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from algorithms.cooling_mpc import solve_cooling
from algorithms.lower_convex_mpc import LowerConvexMPC, MPCForecast
from envs.sustaindc.continuous_battery import ContinuousBattery, ThermalModel
from envs.sustaindc.cooling_v3 import CoolingPlant, CoolingParameters
from utils.config_loader import load_yaml
from utils.dc_config_reader import DC_Config

OUT = ROOT / "experiment_reports/cooling_v3_audit"
CACHE = ROOT / "results/cooling_audit"
MONTHS = (2, 5, 8, 11)
MODELS = ("affine", "pwl5", "pwl10", "pwl20", "pwl40", "split10")


def configs():
    sites = load_yaml(ROOT / "configs/env/datacenters.yaml")["datacenters"]
    return {site["dc_id"]: DC_Config(str(ROOT / site["dc_config_file"]), site["total_cores"],
            site["total_gpus"], site["total_mem"]) for site in sites}


def unpack(row):
    return MPCForecast(row[7:55].reshape(16, 3), row[55:71], row[71:87], row[87:103], row[103:], 22.)


def make_controller(cfg, model):
    k = int(model[3:]) if model.startswith("pwl") else 10
    p = CoolingPlant(cfg, CoolingParameters(segments=k))
    gym = SimpleNamespace(cooling=p, physics_mode="cooling_v3", _it_rated_w=p.rated*1000)
    return LowerConvexMPC(gym, ContinuousBattery(p.rated), ThermalModel(), carbon_price=.30)


def simulate(model, controller, data):
    p, bat = controller.plant.cooling, controller.battery
    mode = {"affine": "affine", "split10": "split"}.get(model, "default")
    bat.reset()
    p.reset()
    for t, row in enumerate(data):
        fc = unpack(row)
        t0 = perf_counter()
        sol = solve_cooling(controller, fc, p.state[0], bat.energy_kwh, 0., None, power_model=mode)
        elapsed = (perf_counter()-t0)*1000
        q = sol.cooling_kw[0]
        if model == "pwl10":
            # The paired replay must reproduce the original live run.
            np.testing.assert_allclose([*p.state, bat.energy_kwh, q, sol.hvac_kw[0], sol.shadow_price],
                                       row[1:7], atol=1e-5, rtol=1e-7)
        info = p.step(fc.loads[0], fc.ambient_c[0], fc.wet_bulb_c[0], sol.zone_c[0], q)
        flow = bat.step(sol.charge_kw[0] if sol.charge_kw[0] > 1e-7 else 0.,
                        sol.discharge_kw[0] if sol.discharge_kw[0] > 1e-7 else 0., info["dc_total_power_kW"])
        effective = fc.price_usd_per_kwh[0] + .30*fc.carbon_kg_per_kwh[0]
        cap, _, wse = p.equipment(fc.wet_bulb_c[0])
        ref = min(info["dc_ITE_total_power_kW"] + p.crah_kw, p.nominal)
        plr = q*(1-wse)/cap
        predicted_low = ref*(1-wse)/cap < p.min_plr
        domain = ("free" if wse >= 1 else "off" if q < 1e-7 else
                  "cycling" if plr < p.min_plr-1e-9 else "normal")
        yield dict(step=t, model=model, q=q, plr=plr, domain=domain, ref_low=predicted_low,
                   cross=(wse < 1 and (predicted_low != (plr < p.min_plr)) and abs(plr-p.min_plr)>1e-8),
                   effective=effective, hvac=info["dc_HVAC_total_power_kW"], estimate=sol.hvac_kw[0],
                   cost=flow.grid_kw*effective*p.dt + flow.degradation_usd,
                   end_delta=bat.energy_kwh - .5*bat.capacity_kwh, ms=elapsed,
                   cold=info["dc_min_inlet_c"], hot=info["dc_max_inlet_c"], slack=sol.thermal_slack_c[0],
                   shadow=sol.shadow_price, it=info["dc_ITE_total_power_kW"], grid=flow.grid_kw)


def summary(df):
    err = abs(df.estimate - df.hvac)
    return dict(n=len(df), wape_pct=100*err.sum()/df.hvac.sum(), mae_kw=err.mean(),
                p95_kw=err.quantile(.95), max_kw=err.max(), median_ms=df.ms.median(),
                p95_ms=df.ms.quantile(.95), min_c=df.cold.min(), max_c=df.hot.max(),
                violations=((df.cold < 18-1e-7) | (df.hot > 26+1e-7)).sum(),
                slack_steps=(df.slack > 1e-7).sum(), nonpositive=(df.effective <= 0).sum(),
                cross_steps=df.cross.sum(), abs_error_kwh=.25*err.sum())


def switching(df):
    df = df.copy()
    df["on"] = df.domain.isin(["normal", "cycling"])
    prev = df.groupby(["month", "site", "model"]).on.shift(1,fill_value=True)
    df["off_to_on"] = df.on & ~prev
    df["error"] = abs(df.hvac-df.estimate)
    rows = []
    for model, part in df.groupby("model"):
        rows.append(dict(model=model, on_steps=part.on.sum(), off_to_on=part.off_to_on.sum(),
                         reference_crossings=part.cross.sum(),
                         crossing_error_pct=100*part.loc[part.cross,"error"].sum()/part.error.sum()))
    pd.DataFrame(rows).to_csv(OUT / "E3_switching.csv", index=False, float_format="%.6f")


def main():
    config = configs()
    rows = []
    for month in MONTHS:
        data = np.load(CACHE / f"{month:02d}.npy")
        for site, cfg in config.items():
            # Rotate model order to reduce warm-up/timing bias.
            for model in np.roll(MODELS, (month + site) % len(MODELS)):
                group = list(simulate(model, make_controller(cfg, model), data[data[:, 0] == site]))
                value = np.mean([r["effective"] for r in group]) * .95
                for r in group:
                    terminal = r["end_delta"] * value if r["step"] == 95 else 0.
                    rows.append(dict(month=month, site=site, adjusted=r["cost"]-terminal, **r))
            print(month, site, len(rows), flush=True)
        pd.DataFrame(rows).to_csv(CACHE / "replay.csv", index=False)
    df = pd.DataFrame(rows)
    switching(df)
    base = df[df.model == "pwl10"].set_index(["month", "site", "step"])
    piv = []
    for model, z in df.groupby("model", sort=False):
        z = z.set_index(["month", "site", "step"]).reindex(base.index)
        piv.append(dict(model=model, **summary(z), cost_usd=z.cost.sum(), adjusted_usd=z.adjusted.sum(),
                        delta_pct=100*(z.adjusted.sum()/base.adjusted.sum()-1),
                        q_mae_vs_10_kw=abs(z.q-base.q).mean(),
                        shadow_mae_vs_10=abs(z.shadow-base.shadow).mean()))
    pd.DataFrame(piv).to_csv(OUT / "E4_control.csv", index=False, float_format="%.8f")
    details = [dict(model=model, month=m, site=s, **summary(z), adjusted_usd=z.adjusted.sum())
               for (model,m,s), z in df.groupby(["model","month","site"])]
    pd.DataFrame(details).to_csv(OUT / "E4_sites.csv", index=False, float_format="%.8f")
    details = [dict(model=model, domain=d, **summary(z))
               for (model,d), z in df.groupby(["model","domain"])]
    pd.DataFrame(details).to_csv(OUT / "E3_regimes.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
