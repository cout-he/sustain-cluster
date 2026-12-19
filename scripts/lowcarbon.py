"""Server entry point. 'check' never trains. 'train' never uses the test split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import torch
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.carbon_baselines import dispatch
from algorithms.hrl_mpc_ppo import FastNumpyActor, MultiTaskActor
from envs.hierarchical_cluster_env import (
    HierarchicalClusterEnv, V3_TRAIN_WINDOWS_UTC, V3_VAL_WINDOW_UTC, V3_TEST_WINDOWS_UTC,
)

SPLIT = {
    "ppo_site": "site",
    "ppo_site_nominal": "site",
}
NOMINAL_POLICIES = {"ppo_nominal", "ppo_site_nominal", "nominal_greedy"}
POLICIES = ("ppo_nominal", "ppo_shadow", *SPLIT)
RULES = ("local", "lowest_price", "lowest_ci", "delayed_greedy", "carbon_window",
         "sp_greedy", "nominal_greedy")
METRICS = ["Total_CO2_t", "DC_CO2_t", "TX_CO2_t", "SLA_Violation_All_Pct",
           "Thermal_Violation_Count", "Work_And_SoC_Adjusted_Cost_USD",
           "Remaining_Backlog_IT_MWh", "Finished_Tasks"]


def read_config(path):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg["device"] not in ("cpu", "cuda", "auto"):
        raise ValueError("Choose cpu, cuda or auto")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", cfg["experiment"]):
        raise ValueError("Use a simple experiment name")
    for k, options in (("policies", POLICIES), ("baselines", RULES)):
        if not cfg[k] or len(set(cfg[k])) != len(cfg[k]) or not set(cfg[k]) <= set(options):
            raise ValueError(f"Invalid {k}: {cfg[k]}")
    if (not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"])
            or any(type(s) is not int or s < 0 for s in cfg["seeds"])):
        raise ValueError("Use distinct nonnegative integer seeds")
    for k in ("workers", "episodes", "lr_decay_episodes", "eval_every"):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(k)
    if cfg["lr"] <= 0 or cfg["carbon_price"] < 0 or cfg["sla_penalty"] < 0:
        raise ValueError("Invalid cost or learning rate")
    return cfg


def check_inputs():
    sim = yaml.safe_load((ROOT/"configs/env/sim_config_paper.yaml").read_text(encoding="utf-8"))["simulation"]
    sites = yaml.safe_load((ROOT/"configs/env/datacenters.yaml").read_text(encoding="utf-8"))["datacenters"]
    if len(sites) != 5 or sim["timestep_minutes"] != 15 or sim.get("weather_noise"):
        raise ValueError("Expected five sites with 15-minute steps and exact forecasts")
    needed = [sim["workload_path"], f"data/network_cost/{sim['cloud_provider']}_transmission_cost_matrix.csv"]
    for site in sites:
        loc = site["location"]
        needed += [site["dc_config_file"], f"data/weather/{loc}/2023.json",
                   f"data/carbon_intensity/{loc}/2023/{loc}_2023_hourly.csv",
                   f"data/electricity_prices/standardized/{loc}/2023/{loc}_electricity_prices_2023.csv"]
    missing = [p for p in needed if not (ROOT/p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing inputs (extract the workload before parallel runs): {missing}")


def train_command(cfg, policy, seed, output):
    shadow = policy not in NOMINAL_POLICIES
    return [sys.executable, "-u", "scripts/train_hrl_mpc.py",
            "--output-dir", str(output), "--run-name", policy,
            "--curve-csv", str(output/f"{policy}.csv"), "--resume", "auto",
            "--device", cfg["device"], "--seed", str(seed),
            "--episodes", str(cfg["episodes"]), "--duration-days", "7",
            "--eval-every", str(cfg["eval_every"]), "--lr-decay-episodes", str(cfg["lr_decay_episodes"]),
            "--lr", str(cfg["lr"]), "--critic-lr", str(cfg["lr"]),
            "--carbon-price", str(cfg["carbon_price"]), "--sla-penalty", str(cfg["sla_penalty"]),
            "--train-windows-utc", ",".join(V3_TRAIN_WINDOWS_UTC), "--val-start-utc", V3_VAL_WINDOW_UTC,
            "--use-state-sp", str(shadow), "--split-credit", SPLIT.get(policy, "off"),
            "--select-metric", "Work_And_SoC_Adjusted_Cost_USD"]


def launch(cmd, log):
    print(f"Starting {log}", flush=True)
    with log.open("a", encoding="utf-8") as out:
        out.write(json.dumps(cmd) + "\n")
        out.flush()
        result = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed. See {log}")
    print(f"Done {log}", flush=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_actor(path, env, *, require_shadow=True):
    # Historical checkpoints include NumPy scalars in their evaluation summaries.
    core = getattr(np, "_core", None) or np.core
    with torch.serialization.safe_globals([core.multiarray.scalar, np.dtype,
            type(np.dtype("float64")), type(np.dtype("float32")), type(np.dtype("int64"))]):
        saved = torch.load(path, weights_only=True, map_location="cpu")
    if (saved["actor_obs_dim"], saved["act_dim"]) != (env.actor_obs_dim, env.act_dim):
        raise ValueError("Expected a five-site multi-period actor with Defer")
    flags = saved["extra"]["env_flags"]
    if bool(flags["use_state_sp"]) != require_shadow:
        raise ValueError("Checkpoint pricing differs from the requested policy")
    net = MultiTaskActor(env.actor_obs_dim, env.act_dim, saved["config"]["hidden_dim"])
    net.load_state_dict(saved["actor_state_dict"])
    return FastNumpyActor(net.eval()), saved["extra"]["episode"]


def evaluation_env(name, cfg, seed, window):
    return HierarchicalClusterEnv(
        physics_mode="cooling_v3", start_utc=window, duration_days=7,
        use_lower_mpc=True, use_state_sp=name not in NOMINAL_POLICIES,
        nominal_pue=1.0, use_dynamic_sla_mask=True,
        carbon_price_usd_per_kg=cfg["carbon_price"], sla_penalty_usd=cfg["sla_penalty"], seed=seed)


def evaluate(cfg, seed, output, window):
    policies = cfg["baselines"] + cfg["policies"]
    results = []
    for name in policies:
        random.seed(seed)
        np.random.seed(seed)
        env = evaluation_env(name, cfg, seed, window)
        ctx = env.reset(seed=seed)
        epoch = None
        if name not in RULES:
            actor, epoch = load_actor(
                output/name/"best_checkpoint.pt", env, require_shadow=name not in NOMINAL_POLICIES,
            )
        while ctx is not None:
            if name in RULES:
                actions = dispatch(env, ctx, name)
            else:
                actions = []
                for t in ctx["decision_tasks"]:
                    obs, mask, _ = env.build_task_obs_and_mask(t, ctx)
                    act, _ = actor.act(obs, None, deterministic=True, mask=mask)
                    env.apply_virtual_reservation(t, act, ctx)
                    actions.append(act)
            ctx = env.step(actions, ctx)[0]
        row = env.get_episode_summary(name, name, seed)
        row["checkpoint_episode"] = epoch
        if name in POLICIES and window == V3_VAL_WINDOW_UTC:
            history = pd.read_csv(output/f"{name}.csv").set_index("episode")
            ref = history.loc[epoch]
            for key, field in (("Total_CO2_t", "eval_co2_t"),
                               ("Work_And_SoC_Adjusted_Cost_USD", "eval_work_soc_adj_cost_usd"),
                               ("SLA_Violation_All_Pct", "eval_sla_all_pct"),
                               ("Explicit_Defer_Decisions", "eval_defer_decisions")):
                if not np.isclose(row[key], ref[field], rtol=1e-8, atol=1e-6):
                    raise ValueError(f"{name} ep{epoch} validation mismatch: {key}={row[key]} vs {ref[field]}")
        results.append(row)
        print(f"{window} seed={seed} {name} CO2={row['Total_CO2_t']:.3f} t "
              f"SLA={row['SLA_Violation_All_Pct']:.3f}%", flush=True)
        del env
    if len({row["Arrived_Tasks"] for row in results}) != 1:
        raise RuntimeError("Workload mismatch")
    return results


def health(cfg, root):
    """Summarize like-for-like validation episodes. Never select on test data."""
    tables = []
    train = ["policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "kl_early_stop"]
    val = ["eval_co2_t", "eval_work_soc_adj_cost_usd", "eval_tx_usd", "eval_sla_all_pct",
           "eval_backlog_it_mwh", "eval_defer_decisions", "eval_thermal_viols",
           "eval_finished", "eval_arrived", "eval_remote_pct", "eval_min_cost_pct",
           "eval_site_gap_usd", "eval_dc_co2_t", "eval_tx_co2_t"]
    for seed in cfg["seeds"]:
        for policy in cfg["policies"]:
            path = root/f"s{seed}"/f"{policy}.csv"
            df = pd.read_csv(path)
            if df.episode.tolist() != list(range(1, cfg["episodes"] + 1)):
                raise ValueError(f"Incomplete training curve: {path}")
            if not df.split_credit.eq(SPLIT.get(policy, "off")).all():
                raise ValueError(f"Credit configuration mismatch: {path}")
            fields = train.copy()
            if policy in SPLIT:
                fields.append("credit_site_rms_usd")
                if df.credit_site_rms_usd.le(0).any():
                    raise ValueError(f"No site learning signal: {path}")
            scheduled = df.episode.isin([1, cfg["episodes"]]) | df.episode.mod(cfg["eval_every"]).eq(0)
            if (not np.isfinite(df[fields].to_numpy()).all()
                    or not np.isfinite(df.loc[scheduled, val].to_numpy()).all()):
                raise ValueError(f"Missing or non-finite training/validation metric: {path}")
            if not df.val_window_utc.eq(V3_VAL_WINDOW_UTC).all():
                raise ValueError(f"Unexpected validation window: {path}")
            if df.kl_early_stop.any() or df.eval_thermal_viols.fillna(0).gt(0).any():
                print(f"Review KL early stops and thermal violations in {path}")
            tables.append(df[["episode", *fields, *val]].assign(seed=seed, policy=policy))
    out = pd.concat(tables, ignore_index=True)
    if out.groupby("seed").eval_arrived.nunique().ne(1).any():
        raise ValueError("Validation task counts differ across runs")
    out.to_csv(root/"health.csv", index=False)
    print(out[["seed", "policy", "episode", "approx_kl", "entropy", "eval_co2_t",
               "eval_tx_usd", "eval_sla_all_pct", "eval_remote_pct",
               "eval_site_gap_usd"]].round(5).to_string(index=False))
    print(f"Metrics checked. Compare quality on the same episodes in {root/'health.csv'}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("check", "train", "health", "validate", "test"))
    ap.add_argument("--config", type=Path, default=ROOT/"configs/lowcarbon.yaml")
    args = ap.parse_args()
    os.chdir(ROOT)
    cfg = read_config(args.config)
    root = ROOT/"results"/cfg["experiment"]
    check_inputs()
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable")
    jobs = [(train_command(cfg, p, s, root/f"s{s}"), root/f"s{s}"/f"{p}.log")
            for s in cfg["seeds"] for p in cfg["policies"]]
    snapshot = root/"training.json"
    fixed = {k: v for k, v in cfg.items() if k not in (
        "episodes", "workers", "device", "seeds", "policies", "baselines")}
    fixed["train_windows"] = list(V3_TRAIN_WINDOWS_UTC)
    fixed["val_window"] = V3_VAL_WINDOW_UTC
    if snapshot.exists() and json.loads(snapshot.read_text(encoding="utf-8")) != fixed:
        raise ValueError("Training settings changed. Use a different experiment name.")
    if args.stage == "check":
        print(f"Inputs OK. {len(jobs)} jobs, {cfg['episodes']} episodes each, output {root}")
        print("Training windows:", V3_TRAIN_WINDOWS_UTC, "validation:", V3_VAL_WINDOW_UTC)
        print("No simulation or optimization started.")
        return
    if args.stage == "health":
        health(cfg, root)
        return
    if args.stage == "train":
        root.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(json.dumps(fixed, indent=2), encoding="utf-8")
        (root/"train.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        for _, log in jobs:
            log.parent.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
            futures = [pool.submit(launch, *job) for job in jobs]
            for f in futures:
                f.result()
        if any(name in SPLIT for name in cfg["policies"]):
            health(cfg, root)
        return
    if not snapshot.exists():
        ap.error("Training output not found")
    for _, log in jobs:
        history = pd.read_csv(log.with_suffix(".csv"))
        if int(history.episode.max()) != cfg["episodes"] or not (log.with_suffix("")/"best_checkpoint.pt").exists():
            raise ValueError(f"Finish the configured training first: {log}")
    windows = V3_TEST_WINDOWS_UTC if args.stage == "test" else [V3_VAL_WINDOW_UTC]
    tag = args.stage
    results = []
    for seed in cfg["seeds"]:
        for window in windows:
            results.extend(evaluate(cfg, seed, root/f"s{seed}", window))
    df = pd.DataFrame(results)
    df.to_csv(root/f"{tag}.csv", index=False)
    df.groupby("Scenario")[METRICS].mean().to_csv(root/f"{tag}_mean.csv")
    (root/f"{tag}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


if __name__ == "__main__":
    main()
