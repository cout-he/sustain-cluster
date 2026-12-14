"""Unified 5-group deterministic evaluation for HRL-MPC v1 at aligned carbon price."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.hrl_mpc_ppo import HRLMPCPPOAgent
from envs.hierarchical_cluster_env import HierarchicalClusterEnv, SLA_CAUSES, classify_sla_cause
from envs.sustaindc.continuous_battery import ThermalModel
from simulation.cluster_manager import DatacenterClusterManager
from utils.config_loader import load_yaml


def run_rbc_baseline(
    scenario: str,
    strategy: str,
    use_mpc: bool,
    sim_config: dict,
    sites: list,
    *,
    start_utc: str,
    duration_days: int,
    seed: int,
    carbon_price: float,
    sla_penalty: float,
) -> dict:
    start_ts = pd.Timestamp(start_utc, tz="UTC")
    step_delta = pd.Timedelta(minutes=int(sim_config["timestep_minutes"]))
    dt_h = step_delta.total_seconds() / 3600.0
    steps = int(duration_days) * 24 * 60 // int(sim_config["timestep_minutes"])

    cluster = DatacenterClusterManager(
        config_list=[
            dict(site, use_mpc_control=use_mpc, use_rl_hvac=False, mpc_carbon_price=carbon_price)
            for site in sites
        ],
        simulation_year=start_ts.year,
        init_day=start_ts.day_of_year - 1,
        init_hour=start_ts.hour,
        strategy=strategy,
        tasks_file_path=str(ROOT / sim_config["workload_path"]),
        shuffle_datacenter_order=bool(sim_config["shuffle_datacenters"]),
        cloud_provider=sim_config["cloud_provider"],
        randomize_start=False,
        weather_noise=bool(sim_config["weather_noise"]),
        workload_scale=int(sim_config["workload_scale"]),
        task_scale=int(sim_config["task_scale"]),
        sla_multiplier=float(sim_config["sla_multiplier"]),
        physics_mode=str(sim_config["physics_mode"]),
        capacity_scale=float(sim_config["capacity_scale"]),
    )
    cluster.reset(seed=seed)

    thermal = ThermalModel()
    zone = dict.fromkeys(cluster.datacenters, thermal.initial_c)
    totals = Counter()
    sla_causes = Counter()
    zone_temperatures, setpoints, soc_values = [], [], []
    step_times, mpc_times, solve_times, temp_errors, eff_prices = [], [], [], [], []
    init_stored = (
        sum(dc.continuous_battery.capacity_kwh * dc.continuous_battery.initial_soc for dc in cluster.datacenters.values())
        if use_mpc
        else 0.0
    )

    for step in range(steps):
        now = start_ts + step * step_delta
        t0 = perf_counter()
        result = cluster.step(now)
        step_times.append(1000.0 * (perf_counter() - t0))
        totals["tx_usd"] += result["transmission_cost_total_usd"]
        totals["tx_co2_kg"] += result["transmission_emissions_total_kg"]
        totals["tx_kwh"] += result["transmission_energy_total_kwh"]
        routed_now = sum(map(len, result["task_distribution"].values()))
        totals["routed"] += routed_now
        totals["arrived"] += routed_now

        site_mpc_ms = site_solve_ms = 0.0
        for name, info in result["datacenter_infos"].items():
            dc = info["agent_dc"]
            common = info["__common__"]
            bat = info["agent_bat"]
            sp = float(dc["dc_crac_setpoint"])
            it_kw = float(dc["dc_ITE_total_power_kW"])
            fac_kw = float(dc["dc_total_power_kW"])
            totals["grid_kwh"] += float(common["energy_consumption_kwh"])
            totals["elec_usd"] += float(common["energy_cost_USD"])
            totals["dc_co2_kg"] += float(common["carbon_emissions_kg"])
            totals["facility_kwh"] += fac_kw * dt_h
            totals["it_kwh"] += it_kw * dt_h
            totals["water_m3"] += float(dc["dc_water_usage"]) / 1000.0
            eff_prices.append(float(common["price_USD_kwh"]) + carbon_price * float(common["ci"]) / 1000.0)
            setpoints.append(sp)

            if use_mpc:
                zone[name] = float(dc["dc_zone_temperature_c"])
                temp_errors.append(abs(zone[name] - float(dc["dc_mpc_predicted_zone_c"])))
                site_mpc_ms += float(dc["dc_mpc_control_ms"])
                site_solve_ms += float(dc["dc_mpc_solve_ms"])
                totals["tight_limit_slack"] += int(float(dc["dc_mpc_thermal_slack_c"]) > 1e-7)
                totals["thermal_dual_active"] += int(float(dc["dc_mpc_thermal_sensitivity"]) > 1e-7)
                totals["wear_usd"] += float(bat["bat_degradation_usd"])
                chg, dis = float(bat["bat_charge_kw"]), float(bat["bat_discharge_kw"])
                totals["charge_kwh"] += chg * dt_h
                totals["discharge_kwh"] += dis * dt_h
                totals["charge_steps"] += int(chg > 1e-7)
                totals["discharge_steps"] += int(dis > 1e-7)
                totals["simultaneous_steps"] += int(chg > 1e-7 and dis > 1e-7)
                soc_values.append(float(bat["bat_soc"]))
            else:
                rated_it_kw = cluster.datacenters[name].dc_env._it_rated_w / 1000.0
                zone[name] = thermal.advance(zone[name], sp, it_kw, rated_it_kw)

            zone_temperatures.append(zone[name])
            for task in common["tasks_finished_this_step_objects"]:
                totals["finished"] += 1
                if not task.sla_met:
                    sla_causes[classify_sla_cause(task)] += 1

        if use_mpc:
            mpc_times.append(site_mpc_ms)
            solve_times.append(site_solve_ms)

    end_time = start_ts + steps * step_delta
    all_unfinished = (
        [t for _, t, _ in cluster.in_transit_tasks]
        + [t for dc in cluster.datacenters.values() for t in dc.pending_tasks]
        + [t for dc in cluster.datacenters.values() for t in dc.running_tasks]
    )
    end_overdue = sum(
        1
        for t in all_unfinished
        if (t.finish_time is not None and t.finish_time > t.sla_deadline) or (end_time > t.sla_deadline)
    )

    finished_viols = sum(sla_causes.values())
    total_viols = finished_viols + end_overdue
    co2_kg = totals["dc_co2_kg"] + totals["tx_co2_kg"]
    carbon_usd = carbon_price * co2_kg
    operating_usd = totals["elec_usd"] + totals["wear_usd"] + totals["tx_usd"] + carbon_usd
    sla_usd = sla_penalty * total_viols
    total_combined_usd = operating_usd + sla_usd
    final_stored = (
        sum(dc.continuous_battery.energy_kwh for dc in cluster.datacenters.values()) if use_mpc else 0.0
    )
    soc_adj_cost = total_combined_usd + (
        (init_stored - final_stored) * float(np.mean(eff_prices)) if use_mpc else 0.0
    )

    overshoot = np.asarray(zone_temperatures, dtype=np.float64) - thermal.maximum_c
    overshoot = overshoot[overshoot > 1e-7]
    quartiles = np.quantile(overshoot, [0.25, 0.5, 0.75]) if overshoot.size else [None, None, None]

    return {
        "Scenario": scenario,
        "Upper_Strategy": strategy,
        "Carbon_Price_USD_per_kg": carbon_price,
        "Steps": steps,
        "Seed": seed,
        "Start_UTC": start_ts.isoformat(),
        "Total_Combined_Cost_USD": total_combined_usd,
        "SoC_Adjusted_Cost_USD": soc_adj_cost,
        "Operating_Cost_Incl_Carbon_USD": operating_usd,
        "Electricity_Cost_USD": totals["elec_usd"],
        "Battery_Degradation_USD": totals["wear_usd"],
        "TX_Cost_USD": totals["tx_usd"],
        "Carbon_Cost_USD": carbon_usd,
        "SLA_Penalty_USD": sla_usd,
        "Total_CO2_t": co2_kg / 1000.0,
        "DC_CO2_t": totals["dc_co2_kg"] / 1000.0,
        "TX_CO2_t": totals["tx_co2_kg"] / 1000.0,
        "Total_Energy_MWh": (totals["grid_kwh"] + totals["tx_kwh"]) / 1000.0,
        "DC_Grid_Energy_MWh": totals["grid_kwh"] / 1000.0,
        "TX_Energy_MWh": totals["tx_kwh"] / 1000.0,
        "Facility_Energy_MWh": totals["facility_kwh"] / 1000.0,
        "IT_Energy_MWh": totals["it_kwh"] / 1000.0,
        "Average_PUE": totals["facility_kwh"] / max(totals["it_kwh"], 1e-9),
        "Water_m3": totals["water_m3"],
        "Thermal_Violation_Count": int(overshoot.size),
        "Max_Zone_Temp_C": max(zone_temperatures),
        "Thermal_Exceedance_Q1_C": float(quartiles[0]) if quartiles[0] is not None else None,
        "Thermal_Exceedance_Q2_C": float(quartiles[1]) if quartiles[1] is not None else None,
        "Thermal_Exceedance_Q3_C": float(quartiles[2]) if quartiles[2] is not None else None,
        "MPC_Tight_Limit_Slack_Site_Steps": int(totals["tight_limit_slack"]),
        "MPC_Active_Thermal_Dual_Site_Steps": int(totals["thermal_dual_active"]),
        "MPC_Max_Zone_Prediction_Error_C": max(temp_errors, default=0.0) if use_mpc else None,
        "Min_Setpoint_C": min(setpoints),
        "Average_Setpoint_C": float(np.mean(setpoints)),
        "Max_Setpoint_C": max(setpoints),
        "SLA_Violation_All_Pct": 100.0 * total_viols / max(1, totals["arrived"]),
        "SLA_Violation_Finished_Pct": 100.0 * finished_viols / max(1, totals["finished"]),
        "SLA_Violation_Count": total_viols,
        "SLA_Finished_Violation_Count": finished_viols,
        "SLA_End_Overdue_Unfinished_Count": end_overdue,
        **{f"SLA_{cause}_Count": int(sla_causes[cause]) for cause in SLA_CAUSES},
        "SLA_explicit_defer_Count": 0,
        "Explicit_Defer_Decisions": 0,
        "Explicit_Defer_Unique_Tasks": 0,
        "Arrived_Tasks": int(totals["arrived"]),
        "Routed_Tasks": int(totals["routed"]),
        "Finished_Tasks": int(totals["finished"]),
        "Unfinished_Running": sum(len(dc.running_tasks) for dc in cluster.datacenters.values()),
        "Unfinished_Pending": sum(len(dc.pending_tasks) for dc in cluster.datacenters.values()),
        "Unfinished_In_Transit": len(cluster.in_transit_tasks),
        "Unfinished_Deferred": 0,
        "Battery_Charge_kWh": totals["charge_kwh"],
        "Battery_Discharge_kWh": totals["discharge_kwh"],
        "Battery_Charge_Site_Steps": int(totals["charge_steps"]),
        "Battery_Discharge_Site_Steps": int(totals["discharge_steps"]),
        "Battery_Simultaneous_Site_Steps": int(totals["simultaneous_steps"]),
        "Battery_Min_SoC": min(soc_values) if soc_values else None,
        "Battery_Max_SoC": max(soc_values) if soc_values else None,
        "Battery_Initial_Stored_kWh": init_stored if use_mpc else None,
        "Battery_Final_Stored_kWh": final_stored if use_mpc else None,
        "Average_Step_ms": float(np.mean(step_times)),
        "Average_5_Site_MPC_ms": float(np.mean(mpc_times)) if use_mpc else None,
        "Average_5_Site_MPC_Solve_ms": float(np.mean(solve_times)) if use_mpc else None,
    }


def run_shadow_price_greedy(
    scenario: str,
    *,
    start_utc: str,
    duration_days: int,
    seed: int,
    carbon_price: float,
    sla_penalty: float,
) -> dict:
    """Strong myopic heuristic: pick feasible DC minimizing exact TX + KKT shadow compute cost."""
    env = HierarchicalClusterEnv(
        start_utc=start_utc,
        duration_days=duration_days,
        use_lower_mpc=True,
        use_shadow_price=True,
        use_feasibility_mask=True,
        carbon_price_usd_per_kg=carbon_price,
        sla_penalty_usd=sla_penalty,
        disable_defer_action=True,
        seed=seed,
    )
    ctx = env.reset(seed=seed)
    done = False
    while not done:
        actions = []
        for task in ctx["decision_tasks"]:
            dc_costs, _, tx_delay_s = env.estimate_task_dc_costs(task, ctx)
            dc_mask, _ = env.compute_task_action_mask(task, ctx, tx_delay_s=tx_delay_s)
            masked_costs = np.where(dc_mask, dc_costs, np.inf)
            act = int(np.argmin(masked_costs))
            env.apply_virtual_reservation(task, act, ctx)
            actions.append(act)
        ctx, _, done, _ = env.step(actions, ctx)
    return env.get_episode_summary(scenario=scenario, upper_strategy="shadow_price_greedy", seed=seed)


def run_lookahead_defer_sp_heuristic(
    scenario: str,
    *,
    start_utc: str,
    duration_days: int,
    seed: int,
    carbon_price: float,
    sla_penalty: float,
) -> dict:
    """
    Strong spatiotemporal heuristic baseline: combines Lower-MPC KKT shadow prices,
    capacity/deadline feasibility, local overflow deferral, and 4h price+CI lookahead.
    """
    env = HierarchicalClusterEnv(
        start_utc=start_utc,
        duration_days=duration_days,
        use_lower_mpc=True,
        use_shadow_price=True,
        use_feasibility_mask=True,
        carbon_price_usd_per_kg=carbon_price,
        sla_penalty_usd=sla_penalty,
        disable_defer_action=False,
        seed=seed,
    )
    offsets = np.arange(1, 17)
    ctx = env.reset(seed=seed)
    done = False
    while not done:
        # Compute future 4h minimum nominal effective price at each DC
        future_min_eff = np.zeros(env.num_dcs, dtype=np.float64)
        for idx, dc in enumerate(env.dcs):
            pm, cm = dc.price_manager, dc.ci_manager
            p_fut = pm.prices[(pm.index + offsets) % len(pm.prices)] / 1000.0
            c_fut = cm.carbon_smooth[(cm.time_step + offsets) % len(cm.carbon_smooth)] / 1000.0
            future_min_eff[idx] = float(np.min(p_fut + carbon_price * c_fut))

        actions = []
        for task in ctx["decision_tasks"]:
            origin_idx = env.dc_id_to_idx[task.origin_dc_id]
            dc_costs, tx_cost, tx_delay_s = env.estimate_task_dc_costs(task, ctx)
            action_mask, can_fit = env.compute_task_action_mask(task, ctx, tx_delay_s=tx_delay_s)
            dc_mask = action_mask[1:]
            best_dc_idx = int(np.argmin(np.where(dc_mask, dc_costs, np.inf)))

            can_defer = bool(action_mask[0])
            should_defer = False
            if can_defer:
                # 1. Local overflow protection: wait for local capacity rather than paying remote TX
                if (not can_fit[origin_idx]) and (tx_cost[best_dc_idx] > 0.05):
                    should_defer = True
                # 2. Forecast valley arbitrage: wait if future 4h local effective price is >=5% cheaper
                elif future_min_eff[origin_idx] < 0.95 * ctx["nominal_price"][origin_idx]:
                    should_defer = True

            act = 0 if should_defer else (best_dc_idx + 1)
            env.apply_virtual_reservation(task, act, ctx)
            actions.append(act)
        ctx, _, done, _ = env.step(actions, ctx)
    return env.get_episode_summary(scenario=scenario, upper_strategy="lookahead_defer_sp", seed=seed)


def run_ppo_checkpoint(
    scenario: str,
    ckpt_path: Path,
    *,
    use_lower_mpc: bool,
    use_shadow_price: bool,
    use_feasibility_mask: bool,
    start_utc: str,
    duration_days: int,
    seed: int,
    carbon_price: float,
    sla_penalty: float,
    device: str,
) -> dict:
    env = HierarchicalClusterEnv(
        start_utc=start_utc,
        duration_days=duration_days,
        use_lower_mpc=use_lower_mpc,
        use_shadow_price=use_shadow_price,
        use_feasibility_mask=use_feasibility_mask,
        carbon_price_usd_per_kg=carbon_price,
        sla_penalty_usd=sla_penalty,
        seed=seed,
    )
    agent = HRLMPCPPOAgent.load(ckpt_path, device=device, seed=seed)
    agent.rollout_episode(env, seed=seed, deterministic=True, collect_buffer=False)
    return env.get_episode_summary(scenario=scenario, upper_strategy="hrl_mpc_ppo", seed=seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate unified HRL-MPC & literature baselines comparison.")
    parser.add_argument("--pure-rl-ckpt", type=str, default=None, help="Optional checkpoint for Pure RL (w/o Lower MPC).")
    parser.add_argument("--mask-only-ckpt", type=str, default=None, help="Optional checkpoint for HRL-MPC Mask-Only (credit_w=0).")
    parser.add_argument("--nosp-ckpt", type=str, default=None, help="Optional checkpoint for HRL-MPC w/o Shadow Price.")
    parser.add_argument("--full-ckpt", type=str, default=None, help="Optional checkpoint for HRL-MPC Full (v2).")
    parser.add_argument("--start-utc", type=str, default="2023-08-01 05:00:00")
    parser.add_argument("--duration-days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--carbon-price", type=float, default=0.30)
    parser.add_argument("--sla-penalty", type=float, default=10.0)
    parser.add_argument("--use-feasibility-mask", type=lambda v: str(v).lower() in ("1", "true", "yes", "y"), default=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-csv", type=str, default="experiment_reports/v2_hrl_mpc_results.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    sim_config = load_yaml(ROOT / "configs/env/sim_config_paper.yaml")["simulation"]
    sites = load_yaml(ROOT / "configs/env/datacenters.yaml")["datacenters"]

    rows = []
    for scenario, strategy, use_mpc in (
        ("RBC (Local Only)", "local_only", False),
        ("RBC (Lowest Price)", "lowest_price", False),
        ("RBC (LC Step-Res)", "lowest_carbon_reserved", False),
        ("MPC-only", "lowest_carbon_reserved", True),
    ):
        print(f"[Eval] Running {scenario} ...", flush=True)
        rows.append(
            run_rbc_baseline(
                scenario, strategy, use_mpc, sim_config, sites,
                start_utc=args.start_utc, duration_days=args.duration_days,
                seed=args.seed, carbon_price=args.carbon_price, sla_penalty=args.sla_penalty,
            )
        )

    print("[Eval] Running Shadow-Price Greedy + MPC ...", flush=True)
    rows.append(
        run_shadow_price_greedy(
            "Shadow-Price Greedy + MPC",
            start_utc=args.start_utc,
            duration_days=args.duration_days,
            seed=args.seed,
            carbon_price=args.carbon_price,
            sla_penalty=args.sla_penalty,
        )
    )

    print("[Eval] Running Lookahead-Defer SP + MPC ...", flush=True)
    rows.append(
        run_lookahead_defer_sp_heuristic(
            "Lookahead-Defer SP + MPC",
            start_utc=args.start_utc,
            duration_days=args.duration_days,
            seed=args.seed,
            carbon_price=args.carbon_price,
            sla_penalty=args.sla_penalty,
        )
    )

    if args.pure_rl_ckpt:
        print("[Eval] Running Pure RL (w/o Lower MPC) ...", flush=True)
        rows.append(
            run_ppo_checkpoint(
                "Pure RL (w/o Lower MPC)",
                Path(args.pure_rl_ckpt),
                use_lower_mpc=False,
                use_shadow_price=False,
                use_feasibility_mask=args.use_feasibility_mask,
                start_utc=args.start_utc,
                duration_days=args.duration_days,
                seed=args.seed,
                carbon_price=args.carbon_price,
                sla_penalty=args.sla_penalty,
                device=args.device,
            )
        )

    if args.mask_only_ckpt:
        print("[Eval] Running HRL-MPC Mask-Only (w/o Credit) ...", flush=True)
        rows.append(
            run_ppo_checkpoint(
                "HRL-MPC Mask-Only (w/o Credit)",
                Path(args.mask_only_ckpt),
                use_lower_mpc=True,
                use_shadow_price=True,
                use_feasibility_mask=True,
                start_utc=args.start_utc,
                duration_days=args.duration_days,
                seed=args.seed,
                carbon_price=args.carbon_price,
                sla_penalty=args.sla_penalty,
                device=args.device,
            )
        )

    if args.nosp_ckpt:
        print("[Eval] Running HRL-MPC w/o Shadow Price ...", flush=True)
        rows.append(
            run_ppo_checkpoint(
                "HRL-MPC w/o Shadow Price",
                Path(args.nosp_ckpt),
                use_lower_mpc=True,
                use_shadow_price=False,
                use_feasibility_mask=args.use_feasibility_mask,
                start_utc=args.start_utc,
                duration_days=args.duration_days,
                seed=args.seed,
                carbon_price=args.carbon_price,
                sla_penalty=args.sla_penalty,
                device=args.device,
            )
        )

    if args.full_ckpt:
        print("[Eval] Running HRL-MPC Full (v2) ...", flush=True)
        rows.append(
            run_ppo_checkpoint(
                "HRL-MPC Full (v2)",
                Path(args.full_ckpt),
                use_lower_mpc=True,
                use_shadow_price=True,
                use_feasibility_mask=args.use_feasibility_mask,
                start_utc=args.start_utc,
                duration_days=args.duration_days,
                seed=args.seed,
                carbon_price=args.carbon_price,
                sla_penalty=args.sla_penalty,
                device=args.device,
            )
        )

    out_path = Path(args.output_csv)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, float_format="%.6f")
    print(f"\nSaved unified {len(rows)}-group results to: {out_path}\n", flush=True)

    cols = [
        "Scenario", "Total_Combined_Cost_USD", "SoC_Adjusted_Cost_USD",
        "Electricity_Cost_USD", "TX_Cost_USD", "Total_CO2_t",
        "SLA_Violation_All_Pct", "Thermal_Violation_Count", "Max_Zone_Temp_C",
        "Explicit_Defer_Decisions", "Average_Step_ms",
    ]
    print(df[cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
