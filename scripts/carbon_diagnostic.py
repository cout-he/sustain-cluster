"""Frozen-policy training-window probes for marginal emissions. No PPO updates."""
import argparse
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.lowcarbon import V3_TRAIN_WINDOWS_UTC, digest, evaluation_env, load_actor, read_config
from algorithms.lower_convex_mpc import LowerConvexMPC
from envs.hierarchical_cluster_env import TX_KWH_PER_GB
from scripts.cooling_audit_replay import configs, make_controller, unpack
from algorithms.cooling_mpc import solve_cooling
from utils.config_loader import load_yaml
from utils.transmission_cost_loader import load_transmission_matrix
from utils.transmission_region_mapper import map_location_to_region


SEED = 123
STEPS = tuple(range(8, 69, 12))
CACHE = ROOT / "results/marginal_carbon"
REPORT = ROOT / "experiment_reports/marginal_carbon"
CKPT = ROOT / "results/credit_pilot_v1/s123/ppo_full/best_checkpoint.pt"
TARGETS = ("actual_16", "actual_28", "actual_end", "adjusted_16", "adjusted_end")


def capture(index):
    """Record one day of actual controller inputs and feasible task profiles."""
    window = V3_TRAIN_WINDOWS_UTC[index]
    random.seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED + index)
    cfg = read_config(ROOT / "configs/credit_pilot.yaml")
    env = evaluation_env("ppo_full", cfg, SEED, window)
    ctx = env.reset(seed=SEED)
    actor, episode = load_actor(CKPT, env)
    traces, cases = [], []
    site_id = {id(dc.lower_mpc): dc.dc_id for dc in env.dcs}
    solve = LowerConvexMPC.solve

    def record(mpc, fc, zone, energy, **kw):
        sol = solve(mpc, fc, zone, energy, **kw)
        traces.append(np.r_[site_id[id(mpc)], zone, mpc.plant.cooling.state[1], energy,
                           sol.cooling_kw[0], sol.hvac_kw[0], sol.shadow_price,
                           fc.loads.ravel(), fc.price_usd_per_kwh, fc.carbon_kg_per_kwh,
                           fc.ambient_c, fc.wet_bulb_c])
        return sol

    with patch.object(LowerConvexMPC, "solve", record):
        for step in range(96):
            pool, actions = [], []
            for task in ctx["decision_tasks"]:
                obs, mask, _ = env.build_task_obs_and_mask(task, ctx)
                a, _ = actor.act(obs, None, deterministic=True, mask=mask)
                # A probe is an additional IT pulse shaped like an arriving job.
                # Keep the sites immediately reachable and both starts in-horizon.
                if step in STEPS and mask[0] and 0 < task.duration <= 14*env.timestep_min:
                    origin = env.dc_id_to_idx[task.origin_dc_id]
                    delay = env.tx_delay_slope[origin]*task.bandwidth_gb + env.tx_delay_intercept[origin]
                    fits = ((ctx["virt_cpu"] >= task.cores_req) & (ctx["virt_gpu"] >= task.gpu_req)
                            & (ctx["virt_mem"] >= task.mem_req))
                    slack = env._estimate_post_defer_slack_min(task, ctx, fits, delay)
                    sites = np.flatnonzero(mask[1:] & fits & (delay < 900) & (slack >= 0))
                    if len(sites) >= 2:
                        pool.append((task, sites, origin))
                env.apply_virtual_reservation(task, a, ctx)
                actions.append(a)
            if pool:
                large = max(range(len(pool)), key=lambda j: pool[j][0].gpu_req)
                draw = int(rng.integers(len(pool)))
                for j in dict.fromkeys([draw, large]):
                    task, sites, origin = pool[j]
                    power = env.task_it_power_kw(task)
                    for k in sites:
                        cases.append(dict(step=step, uid=int(task._hrl_uid),
                                          sample="uniform" if j == draw else "max_gpu",
                                          site=int(env.dcs[k].dc_id), origin=int(task.origin_dc_id),
                                          slots=int(np.ceil(task.duration/env.timestep_min)),
                                          kw=float(power[k]), tx_kwh=float(task.bandwidth_gb*TX_KWH_PER_GB)
                                          if k != origin else 0.))
            ctx = env.step(actions, ctx)[0]
    if len(traces) != 5*96 or not cases:
        raise RuntimeError("Incomplete training trace")
    CACHE.mkdir(parents=True, exist_ok=True)
    info = dict(window=window, seed=SEED, episode=episode, checkpoint=digest(CKPT),
                price=cfg["carbon_price"], samples=STEPS)
    np.savez_compressed(CACHE / f"trace_{index}.npz", trace=np.array(traces),
                        cases=json.dumps(cases), meta=json.dumps(info))
    print(f"Captured {window}: {len(traces)} site-steps, {len(cases)} candidate sites", flush=True)


def solve_snapshot(mpc, row, delta=None, *, marginal=False):
    mpc.plant.cooling.state[:] = row[1:3]
    sol = solve_cooling(mpc, unpack(row), row[1], row[3], 0., delta, compute_carbon=marginal)
    if delta is None:
        np.testing.assert_allclose([sol.cooling_kw[0], sol.hvac_kw[0], sol.shadow_price],
                                   row[4:7], rtol=1e-7, atol=1e-5)
    return sol


def replay(mpc, samples, pulse, *, check=False):
    """Re-optimize every 15 min and apply only the first control to the physical plant.

    The same exogenous forecast tape is replayed in both branches. Only the
    scheduled incremental IT profile, thermal state and battery may diverge.
    """
    if len(samples) != len(pulse):
        raise ValueError("Pulse and paired replay lengths differ")
    plant, battery = mpc.plant.cooling, mpc.battery
    plant.state[:] = samples[0, 1:3]
    battery.energy_kwh = samples[0, 3]
    future = np.pad(pulse, (0, mpc.horizon-1))
    co2 = 0.
    log = []
    for k, row in enumerate(samples):
        fc = unpack(row)
        sol = mpc.solve(fc, plant.state[0], battery.energy_kwh, it_delta_kw=future[k:k+mpc.horizon])
        if check:
            np.testing.assert_allclose([*plant.state, battery.energy_kwh, sol.cooling_kw[0]],
                                       row[1:5], atol=1e-5, rtol=1e-7)
        info = plant.step(fc.loads[0], fc.ambient_c[0], fc.wet_bulb_c[0], sol.zone_c[0],
                          sol.cooling_kw[0], extra_it_kw=pulse[k])
        flow = battery.step(sol.charge_kw[0] if sol.charge_kw[0] > 1e-7 else 0.,
                            sol.discharge_kw[0] if sol.discharge_kw[0] > 1e-7 else 0.,
                            info["dc_total_power_kW"])
        co2 += flow.grid_kw * plant.dt * fc.carbon_kg_per_kwh[0]
        violation = (info["dc_min_inlet_c"] < 18-1e-7 or
                     info["dc_max_inlet_c"] + plant.p.hotspot_k > 27+1e-7)
        log.append((co2, battery.energy_kwh, int(violation)))
    return np.asarray(log)


def read_trace(index):
    with np.load(CACHE / f"trace_{index}.npz", allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        cases = json.loads(str(f["cases"]))
        data = f["trace"]
    if (meta["window"] != V3_TRAIN_WINDOWS_UTC[index] or meta["price"] != .30
            or meta["seed"] != SEED or meta["samples"] != list(STEPS)
            or meta["checkpoint"] != digest(CKPT)):
        raise ValueError("Incompatible forecast tape, recapture before use")
    tapes = {i: data[data[:, 0] == i] for i in range(1, 6)}
    if any(x.shape != (96, 119) for x in tapes.values()):
        raise ValueError("Incomplete site tape")
    return tapes, cases, meta


def fees():
    provider = load_yaml(ROOT/"configs/env/sim_config_paper.yaml")["simulation"]["cloud_provider"]
    sites = load_yaml(ROOT/"configs/env/datacenters.yaml")["datacenters"]
    region = {s["dc_id"]: map_location_to_region(s["location"], provider) for s in sites}
    matrix = load_transmission_matrix(provider)
    return {(i, j): matrix.loc[a, b] for i, a in region.items() for j, b in region.items()}


def audit(index):
    tapes, cases, meta = read_trace(index)
    rates = fees()
    tasks, pulses = [], []
    for site, cfg in configs().items():
        mpc = make_controller(cfg, "pwl10")
        rows = tapes[site]
        for t in STEPS:
            # A decision sees the *previous* MPC plan shifted one slot.
            # Slot 15 of the new window would require extrapolation, so exclude it.
            prev = rows[t-1]
            fc = unpack(prev)
            pred = solve_snapshot(mpc, prev, marginal=True)
            mc = pred.marginal_carbon_trajectory
            net = pred.net_carbon_trajectory
            ci = fc.carbon_kg_per_kwh
            inventory = ci.mean()*mpc.battery.discharge_efficiency
            np.testing.assert_allclose(ci[1:], unpack(rows[t]).carbon_kg_per_kwh[:-1])
            common = dict(window=meta["window"], step=t, site=site, certified=mc is not None)
            # Probe all 16 columns of the LP with an independent 1 kWh re-solve.
            for slot, pulse in enumerate(np.eye(16)/mpc.battery.timestep_h):
                alt = solve_snapshot(mpc, prev, pulse)
                pulses.append(dict(**common, slot=slot, ci_kg=ci[slot],
                                   marginal_kg=mc[slot] if mc is not None else np.nan,
                                   shadow_usd=pred.shadow_price_trajectory[slot],
                                   actual_kg=(alt.grid_kw-pred.grid_kw) @ ci * mpc.battery.timestep_h,
                                   delta_soc_kwh=alt.energy_kwh[-1]-pred.energy_kwh[-1]))
            bucket = [r for r in cases if r["step"] == t and r["site"] == site]
            if not bucket:
                continue
            # 4 h primary, 7 h follow-up, then the common end of the trace.
            tape = rows[t:]
            ref = replay(mpc, tape, np.zeros(len(tape)), check=True)
            for job in bucket:
                origin = job["origin"]
                for wait in (0, 1):
                    profile = np.zeros(len(tape))
                    profile[wait:wait+job["slots"]] = job["kw"]
                    alt = replay(mpc, tape, profile)
                    kwh = profile[:15]*mpc.battery.timestep_h
                    tx = job["tx_kwh"]*unpack(tapes[origin][t-1]).carbon_kg_per_kwh[1+wait]
                    fee = rates[origin, site] * job["tx_kwh"]/TX_KWH_PER_GB
                    obs = dict(**common, uid=job["uid"], sample=job["sample"], origin=origin,
                               slots=job["slots"], delay=wait, it_kwh=kwh.sum(), tx_kg=tx,
                               ci_kg=ci[1:] @ kwh + tx, fixed_kg=1.23*(ci[1:] @ kwh) + tx,
                               marginal_kg=mc[1:] @ kwh + tx if mc is not None else np.nan,
                               net_kg=net[1:] @ kwh + tx if net is not None else np.nan,
                               inventory_kg_kwh=inventory,
                               shadow_usd=pred.shadow_price_trajectory[1:] @ kwh + fee + .30*tx,
                               thermal_steps=int(alt[:, 2].sum()), base_thermal_steps=int(ref[:, 2].sum()))
                    for h, k in (("16", 15), ("28", 27), ("end", -1)):
                        obs[f"actual_{h}_kg"] = alt[k, 0] - ref[k, 0] + tx
                        obs[f"delta_soc_{h}_kwh"] = alt[k, 1] - ref[k, 1]
                        obs[f"adjusted_{h}_kg"] = obs[f"actual_{h}_kg"] - inventory*obs[f"delta_soc_{h}_kwh"]
                    tasks.append(obs)
        print(f"Window {index}, site {site} done", flush=True)
    for name, records in (("pulses", pulses), ("tasks", tasks)):
        pd.DataFrame(records).to_csv(CACHE / f"{name}_{index}.csv", index=False)


def rank_cases(tasks):
    """Regret is excess simulated kg over the best action for that same probe.

    Site choice fixes immediate dispatch. Time choice fixes the destination.
    For indistinguishable scores report the expected result of uniform ties.
    """
    rows = []
    key = ["window", "step", "uid"]
    for decision, data, extra in (("site", tasks[tasks.delay == 0], []),
                                  ("time", tasks, ["site"])):
        for _, group in data.groupby(key + extra):
            if (len(group) < 2 or (decision == "time" and sorted(group.delay) != [0, 1])
                    or (decision == "site" and not group.site.is_unique)):
                raise ValueError("Unpaired action")
            identity = group.iloc[0][key+extra+["sample"]].to_dict()
            for target in TARGETS:
                actual = group[f"{target}_kg"].to_numpy()
                if not np.isfinite(actual).all():
                    raise ValueError("Non-finite paired outcome")
                for signal in ["ci_kg", "fixed_kg", "shadow_usd", "marginal_kg", "net_kg"]:
                    scores = group[signal].to_numpy()
                    valid = np.isfinite(scores).all()
                    if valid:
                        selected = np.abs(scores - scores.min()) <= 1e-9
                        regret = actual[selected] - actual.min()
                    rows.append(dict(**identity, decision=decision, target=target, signal=signal,
                                     regret_kg=regret.mean() if valid else np.nan,
                                     hit=(regret < 1e-8).mean() if valid else np.nan,
                                     potential_kg=np.ptp(actual), available=valid))
    return pd.DataFrame(rows)


def summarize():
    REPORT.mkdir(parents=True, exist_ok=True)
    def read(name):
        tables = []
        for index, window in enumerate(V3_TRAIN_WINDOWS_UTC):
            _, cases, _ = read_trace(index)
            table = pd.read_csv(CACHE / f"{name}_{index}.csv")
            if set(table.window) != {window} or len(table) != (
                    16*5*len(STEPS) if name == "pulses" else 2*len(cases)):
                raise ValueError(f"Unexpected {name} for {window}")
            tables.append(table)
        return pd.concat(tables, ignore_index=True)

    tasks, pulses = read("tasks"), read("pulses")
    ranks = rank_cases(tasks)
    errors = []
    for test in ("lp", *TARGETS):
        df, truth = (pulses, "actual_kg") if test == "lp" else (tasks, f"{test}_kg")
        for metric in ("ci_kg", "fixed_kg", "marginal_kg", "net_kg"):
            if metric not in df:
                continue
            err = (df[truth]-df[metric]).abs()
            errors.append(dict(test=test, signal=metric, n=len(df), available=err.count(),
                               mae_kg=err.mean(), p95_kg=err.quantile(.95),
                               wape=err.sum()/df.loc[err.notna(), truth].abs().sum()))
    errors = pd.DataFrame(errors)
    keys = ["decision", "target", "signal"]
    def summary(keys):
        return ranks.groupby(keys, as_index=False).agg(
            n=("hit", "size"), available=("available", "sum"), accuracy=("hit", "mean"),
            mean_regret_kg=("regret_kg", "mean"), total_regret_kg=("regret_kg", "sum"))
    stats = summary(keys)
    for name, table in (("probes", tasks), ("lp_pulses", pulses), ("errors", errors),
                        ("decisions", ranks), ("ranking", stats),
                        ("by_window", summary(["window", *keys]))):
        table.to_csv(REPORT/f"{name}.csv", index=False, float_format="%.12g")
    print(errors.to_string(index=False))
    print(stats[stats.target.isin(["actual_16", "actual_end"])].to_string(index=False))
    if not ranks.available.all() or (errors.available != errors.n).any():
        raise RuntimeError("Incomplete sensitivity coverage. Do not compare unpaired averages.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "audit", "summary", "all"))
    parser.add_argument("--window", type=int, choices=range(len(V3_TRAIN_WINDOWS_UTC)))
    args = parser.parse_args()
    if args.window is not None and args.stage in ("summary", "all"):
        parser.error("Choose capture or audit for a single window")
    for index in range(len(V3_TRAIN_WINDOWS_UTC)):
        if args.window is not None and index != args.window:
            continue
        if args.stage in ("capture", "all"):
            capture(index)
        if args.stage in ("audit", "all"):
            audit(index)
    if args.stage in ("summary", "all"):
        summarize()
