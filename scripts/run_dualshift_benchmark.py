"""Stage 1 & Stage 2 Benchmark + Progressive Ablation Runner for DualShift.

Evaluates DualShift and published literature baselines under the locked official paper setting:
  - configs/env/sim_config_paper.yaml (capacity_scale=1.0, workload_scale=5, physics_mode="calibrated")
  - Primary regime:   spatiotemporal_sla4.0 (sla_multiplier=4.0, deferrable up to 12h)
  - Secondary regime: spatial_sla1.5 (sla_multiplier=1.5, immediate spatial routing)

Compares 12 methods on identical windows & seeds:
  Baselines:
    1. Local Only
    2. Myopic LC (Step-Res)
    3. Cap80-Lookahead        (Static 80% cap + Ridge forecast)
    4. StampedeFilter-TC26    (IEEE TC 2026: length filter <60m + 30 g/kWh threshold + Ridge)
    5. CI-Lookahead-Ridge     (CI-only receding-horizon lookahead + Ridge)
    6. CI-Lookahead-Oracle    (CI-only receding-horizon lookahead + perfect future CI)
  Progressive DualShift Ablations (Ridge forecast, strictly out-of-sample 2023-2024):
    7. DS-M1 (NetCarbon)      (M1: End-to-end WAN CO2 + hard WAN-SLA feasibility gate only)
    8. DS-M1+M2a (+FastBar)   (M1 + fast Buchbinder-Naor soft-booked exponential barrier)
    9. DS-M1+M2 (+Diurnal)    (M1 + fast barrier + slow diurnal mirror ascent dual)
   10. DualShift (Full)       (M1 + M2 + M3a queue-wait-aware deadline-cliff guard)
   11. DualShift+Cal          (Full + M3b strictly causal EWMA residual bias/uncertainty calibrator)
  Fair End-to-End Oracle Upper Bound:
   12. E2E-DualShift-Oracle   (Full DualShift + perfect future CI)

Usage:
  Stage 1 (3 representative windows: winter, burst spring, cross-year 2024):
    python scripts/run_dualshift_benchmark.py --windows 2023-01 2023-04 2024-04 --workers 8
  Stage 2 (full 16 windows across 2023-2024):
    python scripts/run_dualshift_benchmark.py --all-windows --workers 8
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.dualshift import DualShiftConfig, DualShiftScheduler
from algorithms.literature_baselines import Cap80LookaheadScheduler, StampedeFilterTC26Scheduler
from envs.task_scheduling_env import TaskSchedulingEnv
from rewards.predefined.composite_reward import CompositeReward
from scripts.run_e3_q3_forecast_uncertainty import (
    LOCATIONS,
    MAX_HORIZON,
    YEAR_OFFSETS,
    _build_features_and_targets,
    _fast_get_tasks_for_timestep,
    _get_cached_tasks_df,
    _get_pooled_cluster,
    _load_continuous_ci_series,
    bootstrap_ci_mean,
    run_e3_episode,
)
from simulation.cluster_manager import DatacenterClusterManager
from utils.config_loader import load_yaml


ALL_WINDOWS = (
    [(f"2023-{m:02d}", pd.Timestamp(datetime.datetime(2023, m, 1, 5, 0, tzinfo=datetime.timezone.utc))) for m in range(1, 13)]
    + [(f"2024-{m:02d}", pd.Timestamp(datetime.datetime(2024, m, 1, 5, 0, tzinfo=datetime.timezone.utc))) for m in (1, 4, 7, 10)]
)
WINDOW_MAP = dict(ALL_WINDOWS)


def build_fast_ci_forecasts():
    """Fit exact E3 strictly-causal predictors (oracle, persist24h, ridge) on 2021-2022 -> 2023-2024 (<1s)."""
    t0 = time.perf_counter()
    series, ts_index = _load_continuous_ci_series()
    total_h = len(ts_index)
    train_start = 168
    train_end = YEAR_OFFSETS[2023] - MAX_HORIZON

    forecasts = {m: {} for m in ("oracle", "persist24h", "ridge")}
    for loc in LOCATIONS:
        ci = series[loc]
        X, Y = _build_features_and_targets(ci, ts_index)

        # 1. Oracle
        f_oracle = np.zeros((total_h, MAX_HORIZON + 1), dtype=np.float32)
        f_oracle[:, 0] = ci
        f_oracle[:, 1:] = Y
        forecasts["oracle"][loc] = f_oracle

        # 2. Persist24h
        f_pers = np.zeros((total_h, MAX_HORIZON + 1), dtype=np.float32)
        f_pers[:, 0] = ci
        for h in range(1, MAX_HORIZON + 1):
            shift = 24 - h
            if shift == 0:
                f_pers[:, h] = ci
            else:
                f_pers[:shift, h] = ci[0]
                f_pers[shift:, h] = ci[:-shift]
        forecasts["persist24h"][loc] = f_pers

        # 3. Direct Ridge (lambda = 10.0, standardized strictly on 2021-2022)
        X_tr = X[train_start:train_end]
        Y_tr = Y[train_start:train_end]
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-6, 1.0, sd)
        X_tr_n = (X_tr - mu) / sd
        X_all_n = (X - mu) / sd

        d = X_tr_n.shape[1]
        X_tr_b = np.hstack([X_tr_n, np.ones((len(X_tr_n), 1))])
        X_all_b = np.hstack([X_all_n, np.ones((len(X_all_n), 1))])
        reg = np.eye(d + 1) * 10.0
        reg[-1, -1] = 0.0
        W = np.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ Y_tr)
        pred_ridge = np.clip(X_all_b @ W, 1.0, None)
        f_ridge = np.zeros((total_h, MAX_HORIZON + 1), dtype=np.float32)
        f_ridge[:, 0] = ci
        f_ridge[:, 1:] = pred_ridge
        forecasts["ridge"][loc] = f_ridge

    print(f"Built bitwise-exact E3 CI forecast tables (oracle, persist24h, ridge) in {time.perf_counter() - t0:.2f}s.", flush=True)
    return forecasts


def build_method_specs(regime: str, forecasts: dict, theta_barrier: float, barrier_scale: float, cost_weight: float):
    """Return ordered list of (strategy_label, runner_type, spec_payload) for a given regime."""
    allow_defer = regime == "spatiotemporal_sla4.0"
    f_ridge = forecasts["ridge"]
    f_oracle = forecasts["oracle"]

    def _ds(
        use_dg=True,
        use_fast=True,
        use_diurnal=True,
        use_guard=True,
        use_cal=False,
        f_dict=None,
    ):
        cfg = DualShiftConfig(
            use_data_gravity=use_dg,
            use_fast_barrier=use_fast,
            use_diurnal_dual=use_diurnal,
            use_deadline_guard=use_guard,
            use_forecast_calibrator=use_cal,
            allow_defer=allow_defer,
            max_defer_hours=12 if allow_defer else 0,
            theta_barrier=theta_barrier,
            barrier_scale=barrier_scale,
            cost_weight=cost_weight,
        )
        return DualShiftScheduler(cfg, f_dict if f_dict is not None else f_ridge, YEAR_OFFSETS)

    specs = [
        ("Local Only",            "e3", ("Local Only", None)),
        ("Myopic LC (Step-Res)",  "e3", ("Myopic LC (Step-Res)", None)),
        ("Cap80-Lookahead",       "custom", Cap80LookaheadScheduler(f_ridge, YEAR_OFFSETS, allow_defer=allow_defer)),
        ("StampedeFilter-TC26",   "custom", StampedeFilterTC26Scheduler(f_ridge, YEAR_OFFSETS, allow_defer=allow_defer)),
        ("CI-Lookahead-Ridge",    "e3", ("Lookahead-Ridge", "ridge")),
        ("CI-Lookahead-Oracle",   "e3", ("Lookahead-Oracle", "oracle")),
        ("DS-M1 (NetCarbon)",     "custom", _ds(use_dg=True, use_fast=False, use_diurnal=False, use_guard=False, use_cal=False)),
        ("DS-M1+M2a (+FastBar)",  "custom", _ds(use_dg=True, use_fast=True,  use_diurnal=False, use_guard=False, use_cal=False)),
        ("DS-M1+M2 (+Diurnal)",   "custom", _ds(use_dg=True, use_fast=True,  use_diurnal=True,  use_guard=False, use_cal=False)),
        ("DualShift (Full)",      "custom", _ds(use_dg=True, use_fast=True,  use_diurnal=True,  use_guard=True,  use_cal=False)),
        ("DualShift+Cal",         "custom", _ds(use_dg=True, use_fast=True,  use_diurnal=True,  use_guard=True,  use_cal=True)),
        ("E2E-DualShift-Oracle",  "custom", _ds(use_dg=True, use_fast=True,  use_diurnal=True,  use_guard=True,  use_cal=False, f_dict=f_oracle)),
    ]
    return specs


def run_custom_scheduler_episode(
    win_label: str,
    regime: str,
    strat_label: str,
    scheduler,
    sim_cfg: dict,
    dc_cfg: list,
    reward_cfg: dict,
    start_ts: pd.Timestamp,
    duration_days: int,
    seed: int,
    capacity_scale: float,
    workload_scale: int,
):
    """Run one closed-loop episode driving TaskSchedulingEnv via `scheduler.step_dispatch(env, end_epoch)`."""
    t0 = time.perf_counter()
    end_ts = start_ts + datetime.timedelta(days=duration_days)
    num_steps = int((end_ts - start_ts).total_seconds() // (sim_cfg["timestep_minutes"] * 60))
    sla_mult = 1.5 if regime == "spatial_sla1.5" else 4.0
    end_epoch = end_ts.timestamp()

    if not hasattr(DatacenterClusterManager, "_orig_get_tasks_for_timestep"):
        DatacenterClusterManager._orig_get_tasks_for_timestep = DatacenterClusterManager.get_tasks_for_timestep
    DatacenterClusterManager._load_or_extract_tasks_file = staticmethod(_get_cached_tasks_df)
    DatacenterClusterManager.get_tasks_for_timestep = _fast_get_tasks_for_timestep

    run_sim_cfg = dict(sim_cfg)
    run_sim_cfg["duration_days"] = duration_days
    run_sim_cfg["shuffle_datacenters"] = False
    run_sim_cfg["randomize_start"] = False
    run_sim_cfg["weather_noise"] = False
    run_sim_cfg["disable_defer_action"] = True
    run_sim_cfg["workload_scale"] = int(workload_scale)
    run_sim_cfg["strategy"] = "manual_rl"

    tasks_path_str = str(REPO_ROOT / run_sim_cfg["workload_path"])
    cluster = _get_pooled_cluster(run_sim_cfg, dc_cfg, start_ts.year, capacity_scale, workload_scale, tasks_path_str)
    cluster.workload_scale = int(workload_scale)
    cluster.sla_multiplier = sla_mult
    cluster.tasks = _get_cached_tasks_df(tasks_path_str)
    cluster.init_day = start_ts.dayofyear - 1
    cluster.init_hour = start_ts.hour
    cluster.strategy = "manual_rl"

    env = TaskSchedulingEnv(
        cluster_manager=cluster,
        start_time=start_ts,
        end_time=end_ts,
        reward_fn=CompositeReward(components=reward_cfg, normalize=False),
        writer=None,
        sim_config=run_sim_cfg,
    )
    env.reset(seed=seed)
    scheduler.reset(cluster)

    dc_e_kwh = 0.0
    it_kwh = 0.0
    co2_kg = 0.0
    dc_cost_usd = 0.0
    tx_co2_kg = 0.0
    tx_e_kwh = 0.0
    tx_cost_usd = 0.0
    water_m3 = 0.0
    sla_met = 0
    sla_viol = 0

    for _ in range(num_steps):
        scheduler.step_dispatch(env, end_epoch)
        _, _, done, truncated, info = env.step([])

        dc_e_kwh += float(info.get("total_dc_energy_kwh", 0.0))
        co2_kg += float(info.get("total_dc_emissions_kg", 0.0))
        dc_cost_usd += float(info.get("total_dc_energy_cost_usd", 0.0))
        tx_e_kwh += float(info.get("transmission_energy_total_kwh", 0.0))
        tx_co2_kg += float(info.get("transmission_emissions_total_kg", 0.0))
        tx_cost_usd += float(info.get("transmission_cost_total_usd", 0.0))

        for dc_info in info.get("datacenter_infos", {}).values():
            common = dc_info.get("__common__", {})
            agent_dc = dc_info.get("agent_dc", {})
            sla = common.get("__sla__", {})
            sla_met += int(sla.get("met", 0))
            sla_viol += int(sla.get("violated", 0))
            it_kwh += float(agent_dc.get("dc_ITE_total_power_kW", 0.0)) * 0.25
            water_m3 += float(agent_dc.get("dc_water_usage", 0.0)) / 1000.0

        if done or truncated:
            break

    tot_co2_t = (co2_kg + tx_co2_kg) / 1000.0
    tot_e_mwh = (dc_e_kwh + tx_e_kwh) / 1000.0
    pue = dc_e_kwh / max(it_kwh, 1e-9)
    sla_tot = sla_met + sla_viol
    sla_viol_pct = (100.0 * sla_viol / sla_tot) if sla_tot > 0 else 0.0
    routed = max(1, int(getattr(scheduler, "routed_tasks", 0)))
    kept_local_pct = 100.0 * int(getattr(scheduler, "kept_local_count", 0)) / routed
    mean_defer_h = float(getattr(scheduler, "total_defer_steps", 0)) * 0.25 / routed
    unfinished_def = len(getattr(scheduler, "deferred_buffer", []))

    return {
        "Window": win_label,
        "Year": start_ts.year,
        "Regime": regime,
        "Cap_Scale": round(capacity_scale, 3),
        "Workload_Scale": int(workload_scale),
        "Strategy": strat_label,
        "Total_CO2_t": round(tot_co2_t, 4),
        "DC_CO2_t": round(co2_kg / 1000.0, 4),
        "Tx_CO2_t": round(tx_co2_kg / 1000.0, 4),
        "Total_E_MWh": round(tot_e_mwh, 3),
        "PUE": round(pue, 4),
        "Total_Cost_USD": round(dc_cost_usd + tx_cost_usd, 2),
        "DC_Cost_USD": round(dc_cost_usd, 2),
        "Tx_Cost_USD": round(tx_cost_usd, 2),
        "Water_m3": round(water_m3, 2),
        "SLA_Viol_Pct": round(sla_viol_pct, 2),
        "SLA_Completed": sla_tot,
        "Mean_Defer_h": round(mean_defer_h, 3),
        "Kept_Local_Pct": round(kept_local_pct, 2),
        "Unfinished_Deferred": unfinished_def,
        "Wall_s": round(time.perf_counter() - t0, 1),
    }


def _worker_run_chunk(args_tuple):
    (
        win_label,
        start_ts_iso,
        regime,
        method_slice,  # None for all, or (start_idx, end_idx)
        cap_scale,
        workload_scale,
        sim_cfg,
        dc_cfg,
        reward_cfg,
        forecasts,
        days,
        seed,
        theta_barrier,
        barrier_scale,
        cost_weight,
    ) = args_tuple
    os.chdir(REPO_ROOT)
    torch.set_num_threads(1)
    start_ts = pd.Timestamp(start_ts_iso)

    idle = run_e3_episode(
        win_label, regime, "Idle", None, forecasts, sim_cfg, dc_cfg, reward_cfg,
        start_ts, days, seed, cap_scale, workload_scale=workload_scale, zero_load=True
    )
    idle_co2_t = float(idle["Total_CO2_t"])

    specs = build_method_specs(regime, forecasts, theta_barrier, barrier_scale, cost_weight)
    if method_slice is not None:
        specs = specs[method_slice[0] : method_slice[1]]

    rows = []
    for s_label, rtype, payload in specs:
        if rtype == "e3":
            t0 = time.perf_counter()
            e3_strat_name, f_mod = payload
            r = run_e3_episode(
                win_label, regime, e3_strat_name, f_mod, forecasts, sim_cfg, dc_cfg, reward_cfg,
                start_ts, days, seed, cap_scale, workload_scale=workload_scale, zero_load=False
            )
            r["Strategy"] = s_label
            r["Kept_Local_Pct"] = 100.0 if s_label == "Local Only" else np.nan
            r["Wall_s"] = round(time.perf_counter() - t0, 1)
        else:
            r = run_custom_scheduler_episode(
                win_label, regime, s_label, payload, sim_cfg, dc_cfg, reward_cfg,
                start_ts, days, seed, cap_scale, workload_scale
            )
        r["Ctrl_CO2_t"] = round(r["Total_CO2_t"] - idle_co2_t, 4)
        rows.append(r)

    summary_parts = [f"{r['Strategy']}={r['Ctrl_CO2_t']:.2f}t/{r['SLA_Viol_Pct']:.1f}%" for r in rows]
    msg = f"[{regime[:10]} {win_label} slice={method_slice}] " + " | ".join(summary_parts)
    return rows, msg


def print_summary_table(df: pd.DataFrame, regimes: list, method_order: list):
    print("\n" + "=" * 145)
    print("DUALSHIFT BENCHMARK & PROGRESSIVE ABLATION SUMMARY (cap=1.0, ws=5, physics_mode=calibrated)")
    print("=" * 145)
    for regime in regimes:
        sub = df[df["Regime"] == regime]
        if sub.empty:
            continue
        my_df = sub[sub["Strategy"] == "Myopic LC (Step-Res)"].set_index("Window")
        rg_df = sub[sub["Strategy"] == "CI-Lookahead-Ridge"].set_index("Window").loc[my_df.index]
        n_win = len(my_df)
        print(f"\n>>> Regime = {regime} (n={n_win} windows: {', '.join(my_df.index.tolist())}) <<<")
        hdr = (
            f"  {'Strategy':22s} | {'CtrlCO2':>7s} | {'vsMyo':>7s} | {'vsRidge':>7s} | {'TxCO2':>6s} | "
            f"{'SLA%':>5s} | {'MaxSLA':>6s} | {'TotCost$':>8s} | {'TxCost$':>7s} | {'Water':>6s} | {'Defer':>5s} | {'Loc%':>5s}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for strat in method_order:
            st = sub[sub["Strategy"] == strat]
            if st.empty:
                continue
            st_df = st.set_index("Window").loc[my_df.index]
            ctrl_m = float(st_df["Ctrl_CO2_t"].mean())
            d_my = float(((st_df["Ctrl_CO2_t"] - my_df["Ctrl_CO2_t"]) / my_df["Ctrl_CO2_t"].clip(lower=1e-6) * 100.0).mean())
            d_rg = float(((st_df["Ctrl_CO2_t"] - rg_df["Ctrl_CO2_t"]) / rg_df["Ctrl_CO2_t"].clip(lower=1e-6) * 100.0).mean())
            tx_m = float(st_df["Tx_CO2_t"].mean())
            sla_m = float(st_df["SLA_Viol_Pct"].mean())
            sla_mx = float(st_df["SLA_Viol_Pct"].max())
            cost_m = float(st_df["Total_Cost_USD"].mean())
            txc_m = float(st_df["Tx_Cost_USD"].mean())
            wat_m = float(st_df["Water_m3"].mean())
            def_m = float(st_df["Mean_Defer_h"].mean())
            loc_s = f"{float(st_df['Kept_Local_Pct'].mean()):5.1f}" if st_df["Kept_Local_Pct"].notna().all() else "    -"
            print(
                f"  {strat:22s} | {ctrl_m:6.2f}t | {d_my:+6.2f}% | {d_rg:+6.2f}% | {tx_m:5.2f}t | "
                f"{sla_m:4.2f}% | {sla_mx:5.2f}% | ${cost_m:7,.0f} | ${txc_m:6,.0f} | {wat_m:5.1f} | {def_m:4.2f}h | {loc_s}"
            )

        # Print per-window breakdown for key methods
        print("\n  Per-Window CtrlCO2(t) / SLA(%) / Cost($k) for key methods:")
        key_strats = [
            "Myopic LC (Step-Res)",
            "StampedeFilter-TC26",
            "CI-Lookahead-Ridge",
            "CI-Lookahead-Oracle",
            "DS-M1 (NetCarbon)",
            "DualShift (Full)",
            "DualShift+Cal",
            "E2E-DualShift-Oracle",
        ]
        for w in my_df.index.tolist():
            parts = []
            for ks in key_strats:
                row = sub[(sub["Window"] == w) & (sub["Strategy"] == ks)]
                if not row.empty:
                    r0 = row.iloc[0]
                    short = ks.replace("Myopic LC (Step-Res)", "Myo").replace("StampedeFilter-TC26", "TC26") \
                              .replace("CI-Lookahead-Ridge", "CI-Rg").replace("CI-Lookahead-Oracle", "CI-Oc") \
                              .replace("DS-M1 (NetCarbon)", "M1").replace("DualShift (Full)", "DS") \
                              .replace("DualShift+Cal", "DS+Cal").replace("E2E-DualShift-Oracle", "E2E-Oc")
                    parts.append(f"{short}:{r0['Ctrl_CO2_t']:.2f}t/{r0['SLA_Viol_Pct']:.1f}%/${r0['Total_Cost_USD']/1000:.1f}k")
            print(f"    {w}: " + " | ".join(parts))


def main():
    parser = argparse.ArgumentParser(description="Run DualShift benchmark & progressive ablation.")
    parser.add_argument("--sim-config", type=str, default="configs/env/sim_config_paper.yaml")
    parser.add_argument("--windows", nargs="+", default=["2023-01", "2023-04", "2024-04"])
    parser.add_argument("--all-windows", action="store_true", help="Run all 16 official windows (12x2023 + 4x2024).")
    parser.add_argument("--regimes", nargs="+", default=["spatiotemporal_sla4.0", "spatial_sla1.5"])
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--theta-barrier", type=float, default=4.0)
    parser.add_argument("--barrier-scale", type=float, default=1.0)
    parser.add_argument("--cost-weight", type=float, default=0.0)
    parser.add_argument("--tag", type=str, default="stage1")
    parser.add_argument(
        "--reuse-baselines-csv",
        type=str,
        default=None,
        help="Optional existing benchmark CSV to reuse first 6 baseline methods and only re-run DualShift variants.",
    )
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    sim_cfg = load_yaml(args.sim_config)["simulation"]
    dc_cfg = load_yaml("configs/env/datacenters.yaml")["datacenters"]
    reward_cfg = load_yaml("configs/env/reward_config.yaml")["reward"]["components"]
    out_dir = REPO_ROOT / "experiment_reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    cap_scale = float(sim_cfg.get("capacity_scale", 1.0))
    workload_scale = int(sim_cfg.get("workload_scale", 5))
    regimes = list(args.regimes)
    selected_windows = ALL_WINDOWS if args.all_windows else [(w, WINDOW_MAP[w]) for w in args.windows]

    forecasts = build_fast_ci_forecasts()
    method_order = [s[0] for s in build_method_specs(regimes[0], forecasts, args.theta_barrier, args.barrier_scale, args.cost_weight)]
    n_methods = len(method_order)
    base_rows = []
    if args.reuse_baselines_csv:
        prev_df = pd.read_csv(args.reuse_baselines_csv)
        base_names = set(method_order[:6])
        win_names = {w for w, _ in selected_windows}
        prev_sub = prev_df[
            prev_df["Regime"].isin(regimes)
            & prev_df["Window"].isin(win_names)
            & prev_df["Strategy"].isin(base_names)
        ]
        base_rows = prev_sub.to_dict(orient="records")
        # Shard DualShift 6 methods into 2 chunks of 3 when helpful so all 8 workers stay saturated
        n_pairs = len(selected_windows) * len(regimes)
        slices = [(6, 9), (9, n_methods)] if (n_pairs < args.workers and args.workers > 1) else [(6, n_methods)]
    else:
        n_pairs = len(selected_windows) * len(regimes)
        slices = [(0, n_methods // 2), (n_methods // 2, n_methods)] if (n_pairs < args.workers and args.workers > 1) else [None]

    task_list = [
        (
            win_label,
            start_ts.isoformat(),
            regime,
            sl,
            cap_scale,
            workload_scale,
            sim_cfg,
            dc_cfg,
            reward_cfg,
            forecasts,
            args.days,
            args.seed,
            args.theta_barrier,
            args.barrier_scale,
            args.cost_weight,
        )
        for regime in regimes
        for win_label, start_ts in selected_windows
        for sl in slices
    ]

    t_start = time.perf_counter()
    print(
        f"\n=== Running DualShift Benchmark ({len(selected_windows)} windows x {len(regimes)} regimes x {n_methods} methods = "
        f"{len(selected_windows)*len(regimes)*n_methods} episodes, {len(task_list)} parallel jobs, workers={args.workers}, "
        f"cap={cap_scale}, ws={workload_scale}, theta={args.theta_barrier}, scale={args.barrier_scale}, cw={args.cost_weight}) ===",
        flush=True,
    )

    all_rows = list(base_rows)
    if args.workers <= 1:
        for t in task_list:
            rows, msg = _worker_run_chunk(t)
            all_rows.extend(rows)
            print(msg, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_run_chunk, t) for t in task_list]
            for fut in as_completed(futs):
                rows, msg = fut.result()
                all_rows.extend(rows)
                print(msg, flush=True)

    df = pd.DataFrame(all_rows)
    order_map = {m: idx for idx, m in enumerate(method_order)}
    df["_ord"] = df["Strategy"].map(order_map)
    df = df.sort_values(["Regime", "Window", "_ord"]).drop(columns=["_ord"]).reset_index(drop=True)

    ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = out_dir / f"dualshift_{args.tag}_{len(selected_windows)}win_cap{cap_scale}_ws{workload_scale}_{ts_str}.csv"
    df.to_csv(out_csv, index=False)

    print_summary_table(df, regimes, method_order)
    print(f"\nCompleted in {time.perf_counter() - t_start:.1f}s. Saved CSV to: {out_csv}", flush=True)


if __name__ == "__main__":
    main()
