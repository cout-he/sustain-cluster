"""Reprice once per site before dispatch, without observing the new allocation."""
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.carbon_diagnostic import (CKPT, SEED, STEPS, evaluation_env, load_actor, read_config,
                                       read_trace, solve_cooling, unpack, REPORT)
from scripts.credit_replay import decisions


def pre_dispatch(dc):
    mpc = dc.lower_mpc
    saved = mpc.recent_loads
    try:
        fc = mpc.forecast(dc)
    finally:
        mpc.recent_loads = saved
    sol = solve_cooling(mpc, fc, dc.zone_temperature_c, dc.continuous_battery.energy_kwh,
                        0., None, compute_carbon=True)
    if sol.marginal_carbon_trajectory is None:
        raise ValueError("No certified sensitivity")
    return fc, sol


def capture(index):
    tapes, cases, meta = read_trace(index)
    random.seed(SEED)
    np.random.seed(SEED)
    cfg = read_config(ROOT / "configs/credit_pilot.yaml")
    env = evaluation_env("ppo_full", cfg, SEED, meta["window"])
    ctx = env.reset(seed=SEED)
    actor, _ = load_actor(CKPT, env)
    rows = []
    for step in range(max(STEPS)+1):
        if step in STEPS:
            plans = {dc.dc_id: pre_dispatch(dc) for dc in env.dcs}
            for dc in env.dcs:
                row = tapes[dc.dc_id][step]
                fc, _ = plans[dc.dc_id]
                ref = unpack(row)
                np.testing.assert_allclose([dc.zone_temperature_c, dc.lower_mpc.plant.cooling.state[1],
                                            dc.continuous_battery.energy_kwh], row[1:4], atol=1e-6)
                for name in ("price_usd_per_kwh", "carbon_kg_per_kwh", "ambient_c", "wet_bulb_c"):
                    np.testing.assert_allclose(getattr(fc, name), getattr(ref, name))
            for case in cases:
                if case["step"] != step:
                    continue
                site = case["site"]
                _, sol = plans[site]
                for delay in (0, 1):
                    span = slice(delay, delay+case["slots"])
                    tx = case["tx_kwh"]*plans[case["origin"]][0].carbon_kg_per_kwh[delay]
                    factor = case["kw"]*env.dt_h
                    rows.append(dict(window=meta["window"], step=step, uid=case["uid"], site=site,
                                     delay=delay, refresh_kg=factor*sum(sol.marginal_carbon_trajectory[span])+tx,
                                     refresh_net_kg=factor*sum(sol.net_carbon_trajectory[span])+tx))
        actions, _ = decisions(env, ctx, actor)
        ctx = env.step(actions, ctx)[0]
    dest = REPORT / "transfer"
    dest.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/f"refresh_{index}.csv", index=False)
    print(index, len(rows))


if __name__ == "__main__":
    capture(int(sys.argv[1]))
