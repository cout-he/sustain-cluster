"""Run a clean, deterministic benchmark of all 5 RBC baselines across workload scales.

Usage:
    python scripts/run_rbc_benchmark.py --days 7 --seed 123 --scales 1 3 5
"""

import argparse
import datetime
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envs.task_scheduling_env import TaskSchedulingEnv
from rewards.predefined.composite_reward import CompositeReward
from simulation.cluster_manager import DatacenterClusterManager
from utils.config_loader import load_yaml


STRATEGIES = [
    ("Local Only", "local_only"),
    ("Lowest Carbon", "lowest_carbon"),
    ("Lowest Price", "lowest_price"),
    ("Most Available", "most_available"),
    ("Round Robin", "round_robin"),
]


def run_strategy(name, strategy, sim_cfg, dc_cfg, reward_cfg, start_ts, duration_days, seed, workload_scale=1):
    t0 = time.perf_counter()
    end_ts = start_ts + datetime.timedelta(days=duration_days)
    num_steps = int((end_ts - start_ts).total_seconds() // (sim_cfg["timestep_minutes"] * 60))

    run_sim_cfg = dict(sim_cfg)
    run_sim_cfg["strategy"] = strategy
    run_sim_cfg["duration_days"] = duration_days
    run_sim_cfg["shuffle_datacenters"] = False
    run_sim_cfg["randomize_start"] = False
    run_sim_cfg["weather_noise"] = False
    run_sim_cfg["disable_defer_action"] = True
    run_sim_cfg["workload_scale"] = workload_scale

    cluster = DatacenterClusterManager(
        config_list=[dict(d) for d in dc_cfg],
        simulation_year=start_ts.year,
        init_day=start_ts.dayofyear - 1,
        init_hour=start_ts.hour,
        strategy=strategy,
        tasks_file_path=str(REPO_ROOT / run_sim_cfg["workload_path"]),
        shuffle_datacenter_order=False,
        cloud_provider=run_sim_cfg["cloud_provider"],
        logger=None,
        randomize_start=False,
        weather_noise=False,
        workload_scale=workload_scale,
    )
    reward_fn = CompositeReward(components=reward_cfg, normalize=False)
    env = TaskSchedulingEnv(
        cluster_manager=cluster,
        start_time=start_ts,
        end_time=end_ts,
        reward_fn=reward_fn,
        writer=None,
        sim_config=run_sim_cfg,
    )

    env.reset(seed=seed)

    dc_energy_kwh = 0.0
    tx_energy_kwh = 0.0
    dc_co2_kg = 0.0
    tx_co2_kg = 0.0
    dc_elec_cost_usd = 0.0
    tx_cost_usd = 0.0
    water_m3 = 0.0
    total_it_kwh = 0.0
    sla_met = 0
    sla_violated = 0
    cpu_utils = []
    gpu_utils = []
    pending_totals = []
    max_gpu_util = 0.0
    dc_routed_counts = {f"DC{i}": 0 for i in range(1, len(dc_cfg) + 1)}

    steps_run = 0
    for _ in range(num_steps):
        _, _, done, truncated, info = env.step([])
        steps_run += 1
        dc_energy_kwh += float(info.get("total_dc_energy_kwh", 0.0))
        tx_energy_kwh += float(info.get("transmission_energy_total_kwh", 0.0))
        dc_co2_kg += float(info.get("total_dc_emissions_kg", 0.0))
        tx_co2_kg += float(info.get("transmission_emissions_total_kg", 0.0))
        dc_elec_cost_usd += float(info.get("total_dc_energy_cost_usd", 0.0))
        tx_cost_usd += float(info.get("transmission_cost_total_usd", 0.0))

        step_pending = 0
        for dc_name, dc_info in info.get("datacenter_infos", {}).items():
            common = dc_info.get("__common__", {})
            agent_dc = dc_info.get("agent_dc", {})
            sla = common.get("__sla__", {})
            sla_met += int(sla.get("met", 0))
            sla_violated += int(sla.get("violated", 0))
            cpu_utils.append(float(common.get("cpu_util_percent", 0.0)))
            g_u = float(common.get("gpu_util_percent", 0.0))
            gpu_utils.append(g_u)
            if g_u > max_gpu_util:
                max_gpu_util = g_u
            step_pending += int(common.get("pending_tasks", 0))
            water_m3 += float(agent_dc.get("dc_water_usage", 0.0)) / 1000.0
            total_it_kwh += float(agent_dc.get("dc_ITE_total_power_kW", 0.0)) * 0.25
            routed = common.get("routed_tasks_this_step", [])
            routed_n = len(routed) if isinstance(routed, (list, tuple)) else int(routed)
            dc_routed_counts[dc_name] = dc_routed_counts.get(dc_name, 0) + routed_n
        pending_totals.append(step_pending)

        if done or truncated:
            break

    total_energy_mwh = (dc_energy_kwh + tx_energy_kwh) / 1000.0
    total_co2_t = (dc_co2_kg + tx_co2_kg) / 1000.0
    total_op_cost_usd = dc_elec_cost_usd + tx_cost_usd
    total_finished = sla_met + sla_violated
    sla_viol_pct = (sla_violated / total_finished * 100.0) if total_finished > 0 else 0.0
    avg_pue = (dc_energy_kwh / total_it_kwh) if total_it_kwh > 0 else np.nan
    total_routed = sum(dc_routed_counts.values())
    elapsed_s = time.perf_counter() - t0

    row = {
        "Scale": workload_scale,
        "Strategy": name,
        "Steps": steps_run,
        "Total_Cost_USD": round(total_op_cost_usd, 2),
        "Elec_Cost_USD": round(dc_elec_cost_usd, 2),
        "TX_Cost_USD": round(tx_cost_usd, 2),
        "Total_CO2_t": round(total_co2_t, 2),
        "DC_CO2_t": round(dc_co2_kg / 1000.0, 2),
        "TX_CO2_t": round(tx_co2_kg / 1000.0, 2),
        "Total_Energy_MWh": round(total_energy_mwh, 2),
        "DC_Energy_MWh": round(dc_energy_kwh / 1000.0, 2),
        "TX_Energy_MWh": round(tx_energy_kwh / 1000.0, 2),
        "Water_m3": round(water_m3, 1),
        "Avg_PUE": round(float(avg_pue), 3),
        "SLA_Viol_Pct": round(sla_viol_pct, 2),
        "SLA_Met": sla_met,
        "SLA_Violated": sla_violated,
        "Avg_Pending": round(float(np.mean(pending_totals)), 1),
        "Max_Pending": int(np.max(pending_totals)),
        "Avg_CPU_Pct": round(float(np.mean(cpu_utils)), 2),
        "Avg_GPU_Pct": round(float(np.mean(gpu_utils)), 2),
        "Peak_GPU_Pct": round(float(max_gpu_util), 1),
        "Elapsed_s": round(elapsed_s, 1),
    }
    for i in range(1, len(dc_cfg) + 1):
        dn = f"DC{i}"
        share = (dc_routed_counts[dn] / total_routed * 100.0) if total_routed > 0 else 0.0
        row[f"{dn}_Share_Pct"] = round(share, 1)

    print(
        f"[scale={workload_scale}x] {name:15s} | Cost=${row['Total_Cost_USD']:10,.2f} (TX=${row['TX_Cost_USD']:8,.2f}) "
        f"| CO2={row['Total_CO2_t']:6.2f}t | E={row['Total_Energy_MWh']:7.2f}MWh | PUE={row['Avg_PUE']:.3f} "
        f"| SLA={row['SLA_Viol_Pct']:5.2f}% | GPU={row['Avg_GPU_Pct']:5.2f}% (pk {row['Peak_GPU_Pct']:5.1f}%) "
        f"| Pend={row['Avg_Pending']:6.1f} | {elapsed_s:.1f}s",
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description="Run 5 RBC baselines across workload scales.")
    parser.add_argument("--days", type=int, default=7, help="Evaluation duration in days (default: 7)")
    parser.add_argument("--seed", type=int, default=123, help="Random seed (default: 123)")
    parser.add_argument("--scales", type=int, nargs="+", default=[1], help="Workload scale factors (e.g. 1 3 5)")
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--month", type=int, default=8)
    parser.add_argument("--day", type=int, default=1)
    parser.add_argument("--hour", type=int, default=5)
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    sim_cfg = load_yaml("configs/env/sim_config.yaml")["simulation"]
    dc_cfg = load_yaml("configs/env/datacenters.yaml")["datacenters"]
    reward_cfg = load_yaml("configs/env/reward_config.yaml")["reward"]["components"]

    start_ts = pd.Timestamp(
        datetime.datetime(args.year, args.month, args.day, args.hour, 0, tzinfo=datetime.timezone.utc)
    )
    print("=== Repaired SustainCluster RBC Multi-Scale Benchmark ===")
    print(f"Window: {start_ts} -> {start_ts + datetime.timedelta(days=args.days)} ({args.days} days, seed={args.seed})")
    print(f"Scales: {args.scales}")
    print(f"DCs: {[(d['dc_id'], d['location'], d['timezone_shift']) for d in dc_cfg]}\n", flush=True)

    rows = []
    for sc in args.scales:
        print(f"--- Workload Scale = {sc}x ---", flush=True)
        for name, strategy in STRATEGIES:
            rows.append(run_strategy(name, strategy, sim_cfg, dc_cfg, reward_cfg, start_ts, args.days, args.seed, sc))

    df = pd.DataFrame(rows)
    out_dir = REPO_ROOT / "experiment_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    scale_tag = "_".join(f"{s}x" for s in args.scales)
    csv_path = out_dir / f"rbc_multiscale_{scale_tag}_{args.year}{args.month:02d}{args.day:02d}_{args.days}d_seed{args.seed}_{ts_tag}.csv"
    df.to_csv(csv_path, index=False)

    print("\n=== Summary Table ===")
    cols = [
        "Scale", "Strategy", "Total_Cost_USD", "Elec_Cost_USD", "TX_Cost_USD",
        "Total_CO2_t", "Total_Energy_MWh", "Water_m3", "Avg_PUE",
        "SLA_Viol_Pct", "Avg_Pending", "Avg_CPU_Pct", "Avg_GPU_Pct",
        "DC1_Share_Pct", "DC2_Share_Pct", "DC3_Share_Pct", "DC4_Share_Pct", "DC5_Share_Pct",
    ]
    print(df[cols].to_string(index=False))
    print(f"\nSaved CSV to: {csv_path}")


if __name__ == "__main__":
    main()
