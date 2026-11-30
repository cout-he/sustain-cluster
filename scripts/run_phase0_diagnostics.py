"""Phase 0 Diagnostic & Attribution Benchmark (P1-P4).

Quantifies:
  - P1: Same-step unreserved herding vs. step-reserved / queue-reserved / capped routing
  - P2: Exact per-task timing breakdown (transit wait vs. queue wait) & SLA violation root-cause attribution
  - P3: 5-way energy & controllable carbon decomposition (Idle IT, Dyn IT, Idle HVAC, Dyn HVAC, TX)
  - P4: Cross-checks workload_scale vs. capacity_scale, Summer vs. Winter, and sla_multiplier sensitivity

Usage:
    python scripts/run_phase0_diagnostics.py --days 7 --seed 123
"""

import argparse
import copy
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
    ("LC (Unreserved)", "lowest_carbon"),
    ("LC (Step-Res)", "lowest_carbon_reserved"),
    ("LC (Q+Step-Res)", "lowest_carbon_qreserved"),
    ("LC (Cap80)", "lowest_carbon_cap80"),
]


def _scale_dc_cfg(dc_cfg, capacity_scale: float):
    scaled = []
    for d in dc_cfg:
        item = copy.deepcopy(d)
        if capacity_scale != 1.0:
            item["total_cores"] = max(100, int(round(item["total_cores"] * capacity_scale)))
            item["total_gpus"] = max(10, int(round(item["total_gpus"] * capacity_scale)))
            item["total_mem"] = max(100, int(round(item["total_mem"] * capacity_scale)))
        scaled.append(item)
    return scaled


def _build_env(strategy, sim_cfg, dc_cfg, reward_cfg, start_ts, duration_days,
               workload_scale=1, capacity_scale=1.0, sla_multiplier=1.5, zero_load=False):
    end_ts = start_ts + datetime.timedelta(days=duration_days)
    run_sim_cfg = dict(sim_cfg)
    run_sim_cfg["strategy"] = strategy
    run_sim_cfg["duration_days"] = duration_days
    run_sim_cfg["shuffle_datacenters"] = False
    run_sim_cfg["randomize_start"] = False
    run_sim_cfg["weather_noise"] = False
    run_sim_cfg["disable_defer_action"] = True
    run_sim_cfg["workload_scale"] = workload_scale

    cfg_list = _scale_dc_cfg(dc_cfg, capacity_scale)
    cluster = DatacenterClusterManager(
        config_list=cfg_list,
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
        sla_multiplier=sla_multiplier,
    )
    if zero_load:
        cluster.tasks = None

    reward_fn = CompositeReward(components=reward_cfg, normalize=False)
    env = TaskSchedulingEnv(
        cluster_manager=cluster,
        start_time=start_ts,
        end_time=end_ts,
        reward_fn=reward_fn,
        writer=None,
        sim_config=run_sim_cfg,
    )
    return env, int((end_ts - start_ts).total_seconds() // (sim_cfg["timestep_minutes"] * 60))


def run_idle_baseline(sim_cfg, dc_cfg, reward_cfg, start_ts, duration_days, seed, capacity_scale=1.0):
    env, num_steps = _build_env(
        "local_only", sim_cfg, dc_cfg, reward_cfg, start_ts, duration_days,
        workload_scale=1, capacity_scale=capacity_scale, sla_multiplier=1.5, zero_load=True
    )
    env.reset(seed=seed)

    idle_it_kwh = 0.0
    idle_hvac_kwh = 0.0
    idle_total_kwh = 0.0
    idle_co2_kg = 0.0
    idle_cost_usd = 0.0
    idle_water_m3 = 0.0

    for _ in range(num_steps):
        _, _, done, truncated, info = env.step([])
        idle_total_kwh += float(info.get("total_dc_energy_kwh", 0.0))
        idle_co2_kg += float(info.get("total_dc_emissions_kg", 0.0))
        idle_cost_usd += float(info.get("total_dc_energy_cost_usd", 0.0))
        for dc_info in info.get("datacenter_infos", {}).values():
            agent_dc = dc_info.get("agent_dc", {})
            idle_it_kwh += float(agent_dc.get("dc_ITE_total_power_kW", 0.0)) * 0.25
            idle_hvac_kwh += float(agent_dc.get("dc_HVAC_total_power_kW", 0.0)) * 0.25
            idle_water_m3 += float(agent_dc.get("dc_water_usage", 0.0)) / 1000.0
        if done or truncated:
            break

    return {
        "idle_it_mwh": idle_it_kwh / 1000.0,
        "idle_hvac_mwh": idle_hvac_kwh / 1000.0,
        "idle_total_mwh": idle_total_kwh / 1000.0,
        "idle_co2_t": idle_co2_kg / 1000.0,
        "idle_cost_usd": idle_cost_usd,
        "idle_water_m3": idle_water_m3,
    }


def run_diagnostic_episode(
    scenario_label, name, strategy, sim_cfg, dc_cfg, reward_cfg, start_ts,
    duration_days, seed, workload_scale, capacity_scale, sla_multiplier, idle_ref
):
    t0 = time.perf_counter()
    env, num_steps = _build_env(
        strategy, sim_cfg, dc_cfg, reward_cfg, start_ts, duration_days,
        workload_scale=workload_scale, capacity_scale=capacity_scale,
        sla_multiplier=sla_multiplier, zero_load=False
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
    total_hvac_kwh = 0.0

    # P1: Concentration, overcommit & preferred-CI deviation
    step_hhis = []
    overcommit_steps = 0
    active_routing_steps = 0
    total_routed_tasks = 0
    non_min_ci_tasks = 0
    extra_ci_sum = 0.0
    dc_routed_counts = {f"DC{i}": 0 for i in range(1, len(dc_cfg) + 1)}

    # P2: Per-task timing & SLA violation root-cause attribution
    sla_met = 0
    sla_viol = 0
    viol_causes = {
        "transit_only": 0,
        "queue_only": 0,
        "transit_dom_mixed": 0,
        "queue_dom_mixed": 0,
        "joint_compound": 0,
    }
    transit_waits = []
    queue_waits = []
    in_transit_task_count = 0
    remote_task_count = 0

    cpu_utils = []
    gpu_utils = []
    pending_totals = []

    for _ in range(num_steps):
        # Capture pre-step available resources and CI before env.step() routes arriving tasks
        pre_avail = {
            dn: (dc.available_cores, dc.available_gpus, dc.available_mem)
            for dn, dc in env.cluster_manager.datacenters.items()
        }
        pre_ci = {
            dn: float(dc.get_current_carbon_intensity(norm=False))
            for dn, dc in env.cluster_manager.datacenters.items()
        }
        min_ci_step = min(pre_ci.values())

        _, _, done, truncated, info = env.step([])

        dc_energy_kwh += float(info.get("total_dc_energy_kwh", 0.0))
        tx_energy_kwh += float(info.get("transmission_energy_total_kwh", 0.0))
        dc_co2_kg += float(info.get("total_dc_emissions_kg", 0.0))
        tx_co2_kg += float(info.get("transmission_emissions_total_kg", 0.0))
        dc_elec_cost_usd += float(info.get("total_dc_energy_cost_usd", 0.0))
        tx_cost_usd += float(info.get("transmission_cost_total_usd", 0.0))

        # Analyze routing decisions made in this step
        dist = info.get("task_distribution", {})
        step_n = sum(len(v) for v in dist.values())
        if step_n > 0:
            active_routing_steps += 1
            shares = [len(dist.get(dn, [])) / step_n for dn in pre_avail]
            step_hhis.append(sum(s * s for s in shares))

            step_overcommitted = False
            for dn, tlist in dist.items():
                if not tlist:
                    continue
                dc_routed_counts[dn] = dc_routed_counts.get(dn, 0) + len(tlist)
                total_routed_tasks += len(tlist)
                req_c = sum(t.cores_req for t in tlist)
                req_g = sum(t.gpu_req for t in tlist)
                req_m = sum(t.mem_req for t in tlist)
                av_c, av_g, av_m = pre_avail[dn]
                if req_c > av_c + 1e-6 or req_g > av_g + 1e-6 or req_m > av_m + 1e-6:
                    step_overcommitted = True

                ci_gap = pre_ci[dn] - min_ci_step
                if ci_gap > 1e-6:
                    non_min_ci_tasks += len(tlist)
                    extra_ci_sum += ci_gap * len(tlist)

                for t in tlist:
                    if t.origin_dc_id != t.dest_dc_id:
                        remote_task_count += 1
                    if getattr(t, "transmission_delay_s", 0.0) >= 900.0:
                        in_transit_task_count += 1

            if step_overcommitted:
                overcommit_steps += 1

        step_pending = 0
        for dn, dc_info in info.get("datacenter_infos", {}).items():
            common = dc_info.get("__common__", {})
            agent_dc = dc_info.get("agent_dc", {})
            cpu_utils.append(float(common.get("cpu_util_percent", 0.0)))
            gpu_utils.append(float(common.get("gpu_util_percent", 0.0)))
            step_pending += int(common.get("pending_tasks", 0))
            water_m3 += float(agent_dc.get("dc_water_usage", 0.0)) / 1000.0
            total_it_kwh += float(agent_dc.get("dc_ITE_total_power_kW", 0.0)) * 0.25
            total_hvac_kwh += float(agent_dc.get("dc_HVAC_total_power_kW", 0.0)) * 0.25

            for task in common.get("tasks_finished_this_step_objects", []):
                q_arr = getattr(task, "queue_arrival_time", None) or task.arrival_time
                t_wait = max(0.0, (q_arr - task.arrival_time).total_seconds() / 60.0)
                q_wait = max(0.0, (task.start_time - q_arr).total_seconds() / 60.0)
                slack = max(0.0, (task.sla_deadline - task.arrival_time).total_seconds() / 60.0 - task.duration)
                transit_waits.append(t_wait)
                queue_waits.append(q_wait)

                if task.sla_met:
                    sla_met += 1
                else:
                    sla_viol += 1
                    if t_wait > 1e-6 and q_wait <= 1e-6:
                        viol_causes["transit_only"] += 1
                    elif q_wait > 1e-6 and t_wait <= 1e-6:
                        viol_causes["queue_only"] += 1
                    elif t_wait > slack + 1e-6:
                        viol_causes["transit_dom_mixed"] += 1
                    elif q_wait > slack + 1e-6:
                        viol_causes["queue_dom_mixed"] += 1
                    else:
                        viol_causes["joint_compound"] += 1

        pending_totals.append(step_pending)
        if done or truncated:
            break

    total_finished = sla_met + sla_viol
    sla_viol_pct = (sla_viol / total_finished * 100.0) if total_finished > 0 else 0.0
    total_energy_mwh = (dc_energy_kwh + tx_energy_kwh) / 1000.0
    total_it_mwh = total_it_kwh / 1000.0
    total_hvac_mwh = total_hvac_kwh / 1000.0
    tx_mwh = tx_energy_kwh / 1000.0
    total_co2_t = (dc_co2_kg + tx_co2_kg) / 1000.0
    ctrl_co2_t = total_co2_t - idle_ref["idle_co2_t"]
    ctrl_energy_mwh = total_energy_mwh - idle_ref["idle_total_mwh"]
    dyn_it_mwh = total_it_mwh - idle_ref["idle_it_mwh"]
    dyn_hvac_mwh = total_hvac_mwh - idle_ref["idle_hvac_mwh"]
    avg_pue = (dc_energy_kwh / total_it_kwh) if total_it_kwh > 0 else np.nan
    elapsed_s = time.perf_counter() - t0

    def _v_pct(key):
        return round(viol_causes[key] / total_finished * 100.0, 2) if total_finished > 0 else 0.0

    row = {
        "Scenario": scenario_label,
        "Strategy": name,
        "Workload_Scale": workload_scale,
        "Cap_Scale": round(capacity_scale, 3),
        "SLA_Mult": sla_multiplier,
        "Total_Cost_USD": round(dc_elec_cost_usd + tx_cost_usd, 1),
        "TX_Cost_USD": round(tx_cost_usd, 1),
        "Total_CO2_t": round(total_co2_t, 2),
        "Idle_CO2_t": round(idle_ref["idle_co2_t"], 2),
        "Ctrl_CO2_t": round(ctrl_co2_t, 2),
        "TX_CO2_t": round(tx_co2_kg / 1000.0, 2),
        "Total_E_MWh": round(total_energy_mwh, 2),
        "Idle_IT_MWh": round(idle_ref["idle_it_mwh"], 2),
        "Dyn_IT_MWh": round(dyn_it_mwh, 2),
        "Idle_HVAC_MWh": round(idle_ref["idle_hvac_mwh"], 2),
        "Dyn_HVAC_MWh": round(dyn_hvac_mwh, 2),
        "TX_E_MWh": round(tx_mwh, 2),
        "Ctrl_E_Share_Pct": round(ctrl_energy_mwh / total_energy_mwh * 100.0, 1) if total_energy_mwh > 0 else 0.0,
        "Avg_PUE": round(float(avg_pue), 3),
        "SLA_Viol_Pct": round(sla_viol_pct, 2),
        "Viol_TransitOnly_Pct": _v_pct("transit_only"),
        "Viol_QueueOnly_Pct": _v_pct("queue_only"),
        "Viol_TransitDomMix_Pct": _v_pct("transit_dom_mixed"),
        "Viol_QueueDomMix_Pct": _v_pct("queue_dom_mixed"),
        "Viol_Joint_Pct": _v_pct("joint_compound"),
        "Avg_Transit_Min": round(float(np.mean(transit_waits)), 2) if transit_waits else 0.0,
        "Avg_Queue_Min": round(float(np.mean(queue_waits)), 2) if queue_waits else 0.0,
        "InTransit_Task_Pct": round(in_transit_task_count / total_routed_tasks * 100.0, 2) if total_routed_tasks > 0 else 0.0,
        "Remote_Task_Pct": round(remote_task_count / total_routed_tasks * 100.0, 1) if total_routed_tasks > 0 else 0.0,
        "Avg_Step_HHI": round(float(np.mean(step_hhis)), 3) if step_hhis else 0.0,
        "Overcommit_Steps_Pct": round(overcommit_steps / active_routing_steps * 100.0, 1) if active_routing_steps > 0 else 0.0,
        "NonMinCI_Task_Pct": round(non_min_ci_tasks / total_routed_tasks * 100.0, 1) if total_routed_tasks > 0 else 0.0,
        "Avg_Extra_CI_g": round(extra_ci_sum / total_routed_tasks, 2) if total_routed_tasks > 0 else 0.0,
        "Avg_Pending": round(float(np.mean(pending_totals)), 1),
        "Avg_GPU_Pct": round(float(np.mean(gpu_utils)), 1),
        "Elapsed_s": round(elapsed_s, 1),
    }

    print(
        f"[{scenario_label}] {name:16s} | CO2={row['Total_CO2_t']:6.2f}t (Ctrl={row['Ctrl_CO2_t']:5.2f}t) "
        f"| PUE={row['Avg_PUE']:.3f} | SLA={row['SLA_Viol_Pct']:5.2f}% "
        f"[Tr={row['Viol_TransitOnly_Pct']:4.2f} Q={row['Viol_QueueOnly_Pct']:4.2f} "
        f"TrM={row['Viol_TransitDomMix_Pct']:4.2f} QM={row['Viol_QueueDomMix_Pct']:4.2f} J={row['Viol_Joint_Pct']:4.2f}] "
        f"| HHI={row['Avg_Step_HHI']:.3f} OverC={row['Overcommit_Steps_Pct']:4.1f}% "
        f"| Pend={row['Avg_Pending']:5.1f} | {elapsed_s:.1f}s",
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description="Run Phase 0 P1-P4 Diagnostic Benchmark.")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    sim_cfg = load_yaml("configs/env/sim_config.yaml")["simulation"]
    dc_cfg = load_yaml("configs/env/datacenters.yaml")["datacenters"]
    reward_cfg = load_yaml("configs/env/reward_config.yaml")["reward"]["components"]

    # Core diagnostic matrix:
    # 1. Summer 2023: 1x baseline, 3x workload_scale vs 1/3 capacity_scale (cross-check!), 5x vs 1/5 capacity_scale, and SLA=2.5 sensitivity
    # 2. Winter 2023: 1/3 capacity_scale & 1/5 capacity_scale (seasonal check)
    scenarios = [
        ("Sum23_1x_SLA1.5",     pd.Timestamp("2023-08-01 05:00:00+00:00"), 1, 1.0,   1.5),
        ("Sum23_3xW_SLA1.5",    pd.Timestamp("2023-08-01 05:00:00+00:00"), 3, 1.0,   1.5),
        ("Sum23_1_3Cap_SLA1.5", pd.Timestamp("2023-08-01 05:00:00+00:00"), 1, 1/3.0, 1.5),
        ("Sum23_5xW_SLA1.5",    pd.Timestamp("2023-08-01 05:00:00+00:00"), 5, 1.0,   1.5),
        ("Sum23_1_5Cap_SLA1.5", pd.Timestamp("2023-08-01 05:00:00+00:00"), 1, 0.2,   1.5),
        ("Sum23_1_5Cap_SLA2.5", pd.Timestamp("2023-08-01 05:00:00+00:00"), 1, 0.2,   2.5),
        ("Win23_1_5Cap_SLA1.5", pd.Timestamp("2023-01-15 05:00:00+00:00"), 1, 0.2,   1.5),
    ]

    print(f"=== Phase 0 Diagnostic Benchmark ({args.days} days, seed={args.seed}) ===\n", flush=True)

    idle_cache = {}
    rows = []
    for label, start_ts, w_scale, c_scale, sla_mult in scenarios:
        idle_key = (str(start_ts), round(c_scale, 4))
        if idle_key not in idle_cache:
            idle_ref = run_idle_baseline(sim_cfg, dc_cfg, reward_cfg, start_ts, args.days, args.seed, c_scale)
            idle_cache[idle_key] = idle_ref
            print(
                f"--- Idle Baseline {idle_key}: Total={idle_ref['idle_total_mwh']:.2f} MWh "
                f"(IT={idle_ref['idle_it_mwh']:.2f}, HVAC={idle_ref['idle_hvac_mwh']:.2f}), "
                f"CO2={idle_ref['idle_co2_t']:.2f} t ---",
                flush=True,
            )
        idle_ref = idle_cache[idle_key]

        for strat_name, strat_key in STRATEGIES:
            row = run_diagnostic_episode(
                label, strat_name, strat_key, sim_cfg, dc_cfg, reward_cfg,
                start_ts, args.days, args.seed, w_scale, c_scale, sla_mult, idle_ref
            )
            rows.append(row)

    df = pd.DataFrame(rows)
    # Compute controllable CO2 delta (%) vs Local Only within each scenario
    local_ctrl_map = (
        df[df["Strategy"] == "Local Only"]
        .set_index("Scenario")["Ctrl_CO2_t"]
        .to_dict()
    )
    local_tot_map = (
        df[df["Strategy"] == "Local Only"]
        .set_index("Scenario")["Total_CO2_t"]
        .to_dict()
    )
    df["Tot_CO2_Delta_Pct"] = df.apply(
        lambda r: round((r["Total_CO2_t"] - local_tot_map[r["Scenario"]]) / local_tot_map[r["Scenario"]] * 100.0, 2),
        axis=1,
    )
    df["Ctrl_CO2_Delta_Pct"] = df.apply(
        lambda r: round((r["Ctrl_CO2_t"] - local_ctrl_map[r["Scenario"]]) / max(local_ctrl_map[r["Scenario"]], 1e-6) * 100.0, 2),
        axis=1,
    )

    out_dir = REPO_ROOT / "experiment_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"phase0_p1_p4_diagnostics_{args.days}d_seed{args.seed}_{ts_tag}.csv"
    df.to_csv(csv_path, index=False)

    print(f"\nSaved full diagnostic CSV to: {csv_path}")


if __name__ == "__main__":
    main()
