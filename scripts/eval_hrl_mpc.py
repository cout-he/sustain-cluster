"""Unified deterministic evaluation for HRL-MPC (v1/v2/v3), orthogonal SP ablations, and literature baselines."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter
from typing import List, Optional

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.hrl_mpc_ppo import HRLMPCPPOAgent
from envs.hierarchical_cluster_env import HierarchicalClusterEnv, SLA_CAUSES, TX_KWH_PER_GB, classify_sla_cause
from envs.sustaindc.continuous_battery import ThermalModel
from simulation.cluster_manager import DatacenterClusterManager
from utils.config_loader import load_yaml


def _compute_rbc_remaining_backlog_it_kwh(cluster: DatacenterClusterManager, end_time: pd.Timestamp) -> float:
    """Estimate committed remaining IT kWh of all unfinished tasks (running + pending + in-transit) at episode boundary."""
    rem_kwh = 0.0
    task_kw_fns = {}
    for dc_name, dc in cluster.datacenters.items():
        dc_model = dc.dc_env.dc
        n_racks = dc.dc_env.DC_Config.NUM_RACKS
        has_gpus = bool(dc.dc_env.has_gpus)
        z = [0.0] * n_racks
        f = [100.0] * n_racks

        def _p_kw(c_l, g_l, m_l, _dc=dc, _dc_model=dc_model, _has_gpus=has_gpus):
            if _dc.dc_env.physics_mode == "cooling_v3":
                return _dc.dc_env.cooling.components(np.array([c_l[0], m_l[0], g_l[0]]) / 100, 22.0)
            res = _dc_model.compute_datacenter_IT_load_outlet_temp(
                ITE_load_pct_list=c_l,
                CRAC_setpoint=22.0,
                GPU_load_pct_list=g_l if _has_gpus else None,
                MEMORY_load_pct_list=m_l,
            )
            if len(res) == 5:
                cp, fp, mp, gp, _ = res
            else:
                cp, fp, mp, _ = res
                gp = [0.0]
            return (sum(cp) / 1000.0, sum(fp) / 1000.0, sum(mp) / 1000.0, sum(gp) / 1000.0)

        c0, f0, m0, g0 = _p_kw(z, z, z)
        c1, f1c, _, _ = _p_kw(f, z, z)
        _, f1g, _, g1 = _p_kw(z, f, z)
        _, _, m1, _ = _p_kw(z, z, f)
        kc = max(0.0, c1 - c0) / max(dc.total_cores, 1.0)
        kg = max(0.0, g1 - g0) / max(dc.total_gpus, 1.0)
        km = max(0.0, m1 - m0) / max(dc.total_mem_GB, 1.0)
        kf = max(0.0, max(f1c, f1g) - f0)

        def _task_kw(t, _dc=dc, _kc=kc, _kg=kg, _km=km, _kf=kf):
            ef = max(t.cores_req / max(_dc.total_cores, 1.0), t.gpu_req / max(_dc.total_gpus, 1.0))
            return t.cores_req * _kc + t.gpu_req * _kg + t.mem_req * _km + ef * _kf

        task_kw_fns[dc_name] = _task_kw
        for t in dc.running_tasks:
            if t.finish_time is not None and t.finish_time > end_time:
                rem_kwh += _task_kw(t) * ((t.finish_time - end_time).total_seconds() / 3600.0)
        for t in dc.pending_tasks:
            rem_kwh += _task_kw(t) * (float(t.duration) / 60.0)

    # Match HierarchicalClusterEnv._compute_remaining_backlog_it_kwh by including in-transit tasks
    for _, t, dc_name in cluster.in_transit_tasks:
        fn = task_kw_fns.get(dc_name)
        if fn is not None:
            rem_kwh += fn(t) * (float(t.duration) / 60.0)
    return rem_kwh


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
    if sim_config["physics_mode"] == "cooling_v3":
        first = next(iter(cluster.datacenters.values()))
        thermal = ThermalModel(maximum_c=27.0 - first.dc_env.cooling.p.hotspot_k)
    zone = dict.fromkeys(cluster.datacenters, thermal.initial_c)
    totals = Counter()
    sla_causes = Counter()
    zone_temperatures, setpoints, soc_values = [], [], []
    minima, maxima = [], []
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
            elif "dc_zone_temperature_c" in dc:
                zone[name] = float(dc["dc_zone_temperature_c"])
            else:
                rated_it_kw = cluster.datacenters[name].dc_env._it_rated_w / 1000.0
                zone[name] = thermal.advance(zone[name], sp, it_kw, rated_it_kw)

            zone_temperatures.append(zone[name])
            minima.append(dc.get("dc_min_inlet_c", zone[name]))
            maxima.append(dc.get("dc_max_inlet_c", zone[name]))
            if "dc_mpc_predicted_hvac_kw" in dc:
                totals["hvac_kwh"] += dc["dc_HVAC_total_power_kW"] * dt_h
                totals["hvac_abs_err_kwh"] += abs(
                    dc["dc_mpc_predicted_hvac_kw"] - dc["dc_HVAC_total_power_kW"]) * dt_h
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
    mean_eff_p = float(np.mean(eff_prices)) if eff_prices else 0.0
    soc_adj_cost = total_combined_usd + ((init_stored - final_stored) * mean_eff_p if use_mpc else 0.0)
    avg_pue = totals["facility_kwh"] / max(totals["it_kwh"], 1e-9)
    rem_backlog_kwh = _compute_rbc_remaining_backlog_it_kwh(cluster, end_time)
    work_soc_adj_cost = soc_adj_cost + rem_backlog_kwh * avg_pue * mean_eff_p

    overshoot = np.asarray(maxima, dtype=np.float64) - thermal.maximum_c
    overshoot = overshoot[overshoot > 1e-7]
    quartiles = np.quantile(overshoot, [0.25, 0.5, 0.75]) if overshoot.size else [None, None, None]

    return {
        "Scenario": scenario,
        "Physics_Mode": sim_config["physics_mode"],
        "Zone_Upper_Limit_C": thermal.maximum_c,
        "Cold_Violation_Count": int(np.sum(np.asarray(minima) < 18 - 1e-7)),
        "Min_Inlet_Sample_C": min(minima),
        "Max_Inlet_Sample_C": max(maxima),
        "MPC_HVAC_WAPE_Pct": (100 * totals["hvac_abs_err_kwh"] / totals["hvac_kwh"]
                              if totals["hvac_kwh"] else None),
        "Upper_Strategy": strategy,
        "Carbon_Price_USD_per_kg": carbon_price,
        "Steps": steps,
        "Seed": seed,
        "Start_UTC": start_ts.isoformat(),
        "Total_Combined_Cost_USD": total_combined_usd,
        "SoC_Adjusted_Cost_USD": soc_adj_cost,
        "Work_And_SoC_Adjusted_Cost_USD": work_soc_adj_cost,
        "Remaining_Backlog_IT_MWh": rem_backlog_kwh / 1000.0,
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
        "Average_PUE": avg_pue,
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
        "SLA_defer_phys_transit_Count": 0,
        "SLA_defer_phys_queue_Count": 0,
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
    use_shadow_price: bool = True,
    use_multi_period_sp: bool = False,
    nominal_pue: float = 1.0,
    forecast_noise: float = 0.0,
    physics_mode: str = "calibrated",
) -> dict:
    """Myopic cost-minimizing heuristic under nominal, single-step KKT, or 16-step KKT pricing."""
    env = HierarchicalClusterEnv(
        physics_mode=physics_mode,
        start_utc=start_utc,
        duration_days=duration_days,
        use_lower_mpc=True,
        use_shadow_price=use_shadow_price,
        use_multi_period_sp=use_multi_period_sp,
        align_single_step_sp=True,
        nominal_pue=nominal_pue,
        use_dynamic_sla_mask=True,
        use_feasibility_mask=True,
        carbon_price_usd_per_kg=carbon_price,
        sla_penalty_usd=sla_penalty,
        disable_defer_action=True,
        forecast_noise_std=forecast_noise,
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
    strat_tag = (
        "multi_period_sp_greedy"
        if (use_shadow_price and use_multi_period_sp)
        else ("shadow_price_greedy" if use_shadow_price else "nominal_price_greedy")
    )
    return env.get_episode_summary(scenario=scenario, upper_strategy=strat_tag, seed=seed)


def run_lookahead_defer_sp_heuristic(
    scenario: str,
    *,
    start_utc: str,
    duration_days: int,
    seed: int,
    carbon_price: float,
    sla_penalty: float,
    forecast_noise: float = 0.0,
    physics_mode: str = "calibrated",
) -> dict:
    """
    Strong spatiotemporal heuristic baseline: combines Lower-MPC KKT shadow prices,
    capacity/deadline feasibility, local overflow deferral, and 4h price+CI lookahead.
    """
    env = HierarchicalClusterEnv(
        physics_mode=physics_mode,
        start_utc=start_utc,
        duration_days=duration_days,
        use_lower_mpc=True,
        use_shadow_price=True,
        use_feasibility_mask=True,
        carbon_price_usd_per_kg=carbon_price,
        sla_penalty_usd=sla_penalty,
        disable_defer_action=False,
        forecast_noise_std=forecast_noise,
        seed=seed,
    )
    offsets = np.arange(1, 17)
    ctx = env.reset(seed=seed)
    done = False
    while not done:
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
                if (not can_fit[origin_idx]) and (tx_cost[best_dc_idx] > 0.05):
                    should_defer = True
                elif future_min_eff[origin_idx] < 0.95 * ctx["nominal_price"][origin_idx]:
                    should_defer = True

            act = 0 if should_defer else (best_dc_idx + 1)
            env.apply_virtual_reservation(task, act, ctx)
            actions.append(act)
        ctx, _, done, _ = env.step(actions, ctx)
    return env.get_episode_summary(scenario=scenario, upper_strategy="lookahead_defer_sp", seed=seed)


def run_csco_carbon_threshold_heuristic(
    scenario: str,
    *,
    start_utc: str,
    duration_days: int,
    seed: int,
    carbon_price: float,
    sla_penalty: float,
    ci_threshold_kg_per_kwh: float = 0.05,
    min_job_minutes_for_shift: float = 30.0,
    csco_pue: Optional[float] = None,
    forecast_noise: float = 0.0,
    physics_mode: str = "calibrated",
) -> dict:
    """
    Project-specific threshold rule. Retain the legacy function name for callers.
    It uses net carbon value in dollars, not Hanafy et al.'s CS(%)/CO(%) ratio.
    """
    pue_nom = float(csco_pue) if csco_pue is not None else (1.42 if physics_mode == "cooling_v3" else 1.23)
    env = HierarchicalClusterEnv(
        physics_mode=physics_mode,
        start_utc=start_utc,
        duration_days=duration_days,
        use_lower_mpc=True,
        use_shadow_price=False,
        nominal_pue=pue_nom,
        use_dynamic_sla_mask=True,
        use_feasibility_mask=True,
        carbon_price_usd_per_kg=carbon_price,
        sla_penalty_usd=sla_penalty,
        disable_defer_action=False,
        forecast_noise_std=forecast_noise,
        seed=seed,
    )
    ctx = env.reset(seed=seed)
    done = False

    while not done:
        nom_traj = ctx["nominal_price_traj"]
        ci_now = ctx["ci_kg"]
        elec_now = ctx["nominal_price"] - carbon_price * ci_now

        actions = []
        for task in ctx["decision_tasks"]:
            origin_idx = env.dc_id_to_idx[task.origin_dc_id]
            bw = float(task.bandwidth_gb)
            tx_cost = env.tx_cost_per_gb[origin_idx] * bw
            tx_delay_s = env.tx_delay_slope[origin_idx] * bw + env.tx_delay_intercept[origin_idx]
            action_mask, can_fit = env.compute_task_action_mask(task, ctx, tx_delay_s=tx_delay_s)
            dc_mask = action_mask[1:]
            can_defer = bool(action_mask[0])

            it_kwh = env.task_it_power_kw(task) * (float(task.duration) / 60.0) * pue_nom
            elec_dollars = elec_now * it_kwh + tx_cost
            co2_kg = ci_now * it_kwh + (bw * TX_KWH_PER_GB * ci_now[origin_idx])
            co2_kg[origin_idx] = ci_now[origin_idx] * it_kwh[origin_idx]

            # Project rule: keep short tasks local if local fits.
            if float(task.duration) < min_job_minutes_for_shift and dc_mask[origin_idx]:
                act = origin_idx + 1
            else:
                # Temporal check: defer if local future nominal carbon-adjusted price drops >= 12%
                fut_min = float(np.min(nom_traj[origin_idx, 1:]))
                if can_defer and (
                    (not can_fit[origin_idx] and np.min(tx_cost[dc_mask]) > 0.10)
                    or (float(task.duration) >= min_job_minutes_for_shift and fut_min < 0.88 * nom_traj[origin_idx, 0])
                ):
                    act = 0
                elif dc_mask[origin_idx]:
                    # Require a CI improvement and positive net carbon value.
                    best_j = origin_idx
                    best_score = 0.0
                    base_elec = elec_dollars[origin_idx]
                    base_co2 = co2_kg[origin_idx]
                    for j in np.flatnonzero(dc_mask):
                        if j == origin_idx:
                            continue
                        if (ci_now[origin_idx] - ci_now[j]) < ci_threshold_kg_per_kwh:
                            continue
                        co2_saved = base_co2 - co2_kg[j]
                        if co2_saved <= 1e-6:
                            continue
                        extra_dollar = elec_dollars[j] - base_elec
                        net_val = carbon_price * co2_saved - extra_dollar
                        if net_val > best_score:
                            best_score = net_val
                            best_j = int(j)
                    act = best_j + 1
                else:
                    combined = elec_dollars + carbon_price * co2_kg
                    act = int(np.argmin(np.where(dc_mask, combined, np.inf))) + 1

            env.apply_virtual_reservation(task, act, ctx)
            actions.append(act)
        ctx, _, done, _ = env.step(actions, ctx)

    return env.get_episode_summary(scenario=scenario, upper_strategy="project_net_carbon_threshold", seed=seed)


def run_ppo_checkpoint(
    scenario: str,
    ckpt_path: Path,
    *,
    use_lower_mpc: Optional[bool] = None,
    use_shadow_price: Optional[bool] = None,
    use_feasibility_mask: Optional[bool] = None,
    start_utc: str,
    duration_days: int,
    seed: int,
    carbon_price: float,
    sla_penalty: float,
    device: str,
    forecast_noise: float = 0.0,
    physics_mode: str = "calibrated",
) -> dict:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved_flags = dict((payload.get("extra") or {}).get("env_flags") or {})

    if saved_flags.get("physics_mode", "calibrated") != physics_mode:
        raise ValueError("Checkpoint physics differs from --physics-mode")
    env_kwargs = {
        "use_lower_mpc": saved_flags.get("use_lower_mpc", True if use_lower_mpc is None else use_lower_mpc),
        "use_shadow_price": saved_flags.get("use_shadow_price", True if use_shadow_price is None else use_shadow_price),
        "use_state_sp": saved_flags.get("use_state_sp", use_shadow_price),
        "use_credit_sp": saved_flags.get("use_credit_sp", use_shadow_price),
        "keep_phys_state_without_sp": saved_flags.get("keep_phys_state_without_sp", False),
        "use_multi_period_sp": saved_flags.get("use_multi_period_sp", False),
        "use_credit_multi_period": saved_flags.get("use_credit_multi_period", None),
        "unified_obs_dim": saved_flags.get("unified_obs_dim", False),
        "expose_future_env": saved_flags.get("expose_future_env", None),
        "align_single_step_sp": saved_flags.get("align_single_step_sp", False),
        "nominal_pue": saved_flags.get("nominal_pue", None),
        "credit_mode": saved_flags.get("credit_mode", "lifecycle"),
        "use_dynamic_sla_mask": saved_flags.get("use_dynamic_sla_mask", False),
        "use_feasibility_mask": saved_flags.get(
            "use_feasibility_mask", True if use_feasibility_mask is None else use_feasibility_mask
        ),
        "defer_congestion_coef": saved_flags.get("defer_congestion_coef", 0.0),
        "disable_defer_action": saved_flags.get("disable_defer_action", False),
    }
    # Allow explicit caller overrides when saved_flags is absent (v1/v2 checkpoints)
    if not saved_flags:
        if use_lower_mpc is not None:
            env_kwargs["use_lower_mpc"] = bool(use_lower_mpc)
        if use_shadow_price is not None:
            env_kwargs["use_shadow_price"] = bool(use_shadow_price)
            env_kwargs["use_state_sp"] = bool(use_shadow_price)
            env_kwargs["use_credit_sp"] = bool(use_shadow_price)
        if use_feasibility_mask is not None:
            env_kwargs["use_feasibility_mask"] = bool(use_feasibility_mask)

    env = HierarchicalClusterEnv(
        physics_mode=physics_mode,
        start_utc=start_utc,
        duration_days=duration_days,
        carbon_price_usd_per_kg=carbon_price,
        sla_penalty_usd=sla_penalty,
        forecast_noise_std=forecast_noise,
        seed=seed,
        **env_kwargs,
    )
    agent = HRLMPCPPOAgent.load(ckpt_path, device=device, seed=seed)
    agent.rollout_episode(env, seed=seed, start_utc=start_utc, deterministic=True, collect_buffer=False)
    return env.get_episode_summary(scenario=scenario, upper_strategy="hrl_mpc_ppo", seed=seed)


def evaluate_single_window(
    args,
    sim_config: dict,
    sites: list,
    start_utc: str,
    named_ckpts: List[tuple],
) -> List[dict]:
    rows = []
    if not args.skip_baselines:
        for scenario, strategy, use_mpc in (
            ("RBC (Local Only)", "local_only", False),
            ("RBC (Lowest Price)", "lowest_price", False),
            ("RBC (LC Step-Res)", "lowest_carbon_reserved", False),
            ("MPC-only", "lowest_carbon_reserved", True),
        ):
            print(f"[Eval {start_utc[:10]}] Running {scenario} ...", flush=True)
            rows.append(
                run_rbc_baseline(
                    scenario, strategy, use_mpc, sim_config, sites,
                    start_utc=start_utc, duration_days=args.duration_days,
                    seed=args.seed, carbon_price=args.carbon_price, sla_penalty=args.sla_penalty,
                )
            )

        print(f"[Eval {start_utc[:10]}] Running project net-carbon threshold + MPC ...", flush=True)
        rows.append(
            run_csco_carbon_threshold_heuristic(
                "Net-carbon threshold + MPC (project heuristic)",
                start_utc=start_utc, duration_days=args.duration_days,
                seed=args.seed, carbon_price=args.carbon_price, sla_penalty=args.sla_penalty,
                csco_pue=args.csco_pue, forecast_noise=args.forecast_noise, physics_mode=args.physics_mode,
            )
        )

        print(f"[Eval {start_utc[:10]}] Running Nominal-Price Greedy + MPC (PUE={args.nominal_pue:.2f}) ...", flush=True)
        rows.append(
            run_shadow_price_greedy(
                "Nominal-Price Greedy + MPC",
                start_utc=start_utc, duration_days=args.duration_days,
                seed=args.seed, carbon_price=args.carbon_price, sla_penalty=args.sla_penalty,
                use_shadow_price=False, use_multi_period_sp=False, nominal_pue=args.nominal_pue,
                forecast_noise=args.forecast_noise, physics_mode=args.physics_mode,
            )
        )

        print(f"[Eval {start_utc[:10]}] Running Shadow-Price Greedy + MPC ...", flush=True)
        rows.append(
            run_shadow_price_greedy(
                "Shadow-Price Greedy + MPC",
                start_utc=start_utc, duration_days=args.duration_days,
                seed=args.seed, carbon_price=args.carbon_price, sla_penalty=args.sla_penalty,
                use_shadow_price=True, use_multi_period_sp=False, nominal_pue=args.nominal_pue,
                forecast_noise=args.forecast_noise, physics_mode=args.physics_mode,
            )
        )

        print(f"[Eval {start_utc[:10]}] Running Multi-Period SP Greedy + MPC ...", flush=True)
        rows.append(
            run_shadow_price_greedy(
                "Multi-Period SP Greedy + MPC",
                start_utc=start_utc, duration_days=args.duration_days,
                seed=args.seed, carbon_price=args.carbon_price, sla_penalty=args.sla_penalty,
                use_shadow_price=True, use_multi_period_sp=True, nominal_pue=args.nominal_pue,
                forecast_noise=args.forecast_noise, physics_mode=args.physics_mode,
            )
        )

        print(f"[Eval {start_utc[:10]}] Running Lookahead-Defer SP + MPC ...", flush=True)
        rows.append(
            run_lookahead_defer_sp_heuristic(
                "Lookahead-Defer SP + MPC",
                start_utc=start_utc, duration_days=args.duration_days,
                seed=args.seed, carbon_price=args.carbon_price, sla_penalty=args.sla_penalty,
                forecast_noise=args.forecast_noise, physics_mode=args.physics_mode,
            )
        )

    for label, cpath, legacy_flags in named_ckpts:
        print(f"[Eval {start_utc[:10]}] Running {label} ...", flush=True)
        rows.append(
            run_ppo_checkpoint(
                label,
                Path(cpath),
                use_lower_mpc=legacy_flags.get("use_lower_mpc"),
                use_shadow_price=legacy_flags.get("use_shadow_price"),
                use_feasibility_mask=legacy_flags.get("use_feasibility_mask"),
                start_utc=start_utc,
                duration_days=args.duration_days,
                seed=args.seed,
                carbon_price=args.carbon_price,
                sla_penalty=args.sla_penalty,
                device=args.device,
                forecast_noise=args.forecast_noise, physics_mode=args.physics_mode,
            )
        )

    return rows


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate unified HRL-MPC (v2/v3) & literature baselines.")
    parser.add_argument("--pure-rl-ckpt", type=str, default=None)
    parser.add_argument("--mask-only-ckpt", type=str, default=None)
    parser.add_argument("--nosp-ckpt", type=str, default=None)
    parser.add_argument("--full-ckpt", type=str, default=None)
    parser.add_argument(
        "--ckpt",
        action="append",
        default=[],
        help="Repeatable 'Scenario Label=path/to/best_checkpoint.pt' (auto-loads saved V3 env flags).",
    )
    parser.add_argument("--start-utc", type=str, default="2023-08-01 05:00:00")
    parser.add_argument("--eval-windows-utc", type=str, default=None, help="Optional comma-separated held-out test window UTCs.")
    parser.add_argument("--duration-days", type=int, default=7)
    parser.add_argument("--physics-mode", choices=["calibrated", "cooling_v3"], default="calibrated")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--carbon-price", type=float, default=0.30)
    parser.add_argument("--sla-penalty", type=float, default=10.0)
    parser.add_argument("--nominal-pue", type=float, default=1.0, help="Explicit PUE factor for Nominal-Price Greedy baseline (matches A0/A1 default 1.0).")
    parser.add_argument("--csco-pue", type=float, default=None, help="Facility PUE for the project threshold rule (legacy flag).")
    parser.add_argument("--forecast-noise", type=float, default=0.0)
    parser.add_argument("--skip-baselines", type=lambda v: str(v).lower() in ("1", "true", "yes", "y"), default=False)
    parser.add_argument("--use-feasibility-mask", type=lambda v: str(v).lower() in ("1", "true", "yes", "y"), default=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-csv", type=str, default="experiment_reports/v3_hrl_mpc_results.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.physics_mode == "cooling_v3" and args.output_csv == "experiment_reports/v3_hrl_mpc_results.csv":
        args.output_csv = "experiment_reports/cooling_v3_eval.csv"
    sim_config = load_yaml(ROOT / "configs/env/sim_config_paper.yaml")["simulation"]
    sim_config["physics_mode"] = args.physics_mode
    sites = load_yaml(ROOT / "configs/env/datacenters.yaml")["datacenters"]

    named_ckpts = []
    if args.pure_rl_ckpt:
        named_ckpts.append(("Pure RL (w/o Lower MPC)", args.pure_rl_ckpt, {"use_lower_mpc": False, "use_shadow_price": False, "use_feasibility_mask": args.use_feasibility_mask}))
    if args.mask_only_ckpt:
        named_ckpts.append(("HRL-MPC Mask-Only (w/o Credit)", args.mask_only_ckpt, {"use_lower_mpc": True, "use_shadow_price": True, "use_feasibility_mask": True}))
    if args.nosp_ckpt:
        named_ckpts.append(("HRL-MPC w/o Shadow Price", args.nosp_ckpt, {"use_lower_mpc": True, "use_shadow_price": False, "use_feasibility_mask": args.use_feasibility_mask}))
    if args.full_ckpt:
        named_ckpts.append(("HRL-MPC Full", args.full_ckpt, {"use_lower_mpc": True, "use_shadow_price": True, "use_feasibility_mask": args.use_feasibility_mask}))
    for spec in args.ckpt:
        if "=" not in spec:
            raise ValueError(f"Expected 'Label=path' in --ckpt, got: {spec}")
        lbl, pth = spec.split("=", 1)
        named_ckpts.append((lbl.strip(), pth.strip(), {}))

    windows = (
        [w.strip() for w in args.eval_windows_utc.split(",") if w.strip()]
        if args.eval_windows_utc
        else [args.start_utc]
    )

    all_rows = []
    for win in windows:
        all_rows.extend(evaluate_single_window(args, sim_config, sites, win, named_ckpts))

    out_path = Path(args.output_csv)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(out_path, index=False, float_format="%.6f")
    print(f"\nSaved unified results ({len(df)} rows across {len(windows)} window(s)) to: {out_path}\n", flush=True)

    cols = [
        "Start_UTC", "Scenario", "Total_Combined_Cost_USD", "Work_And_SoC_Adjusted_Cost_USD",
        "Electricity_Cost_USD", "TX_Cost_USD", "Total_CO2_t",
        "SLA_Violation_All_Pct", "Thermal_Violation_Count",
        "Explicit_Defer_Decisions", "Average_Step_ms",
    ]
    print(df[cols].to_string(index=False), flush=True)

    if len(windows) > 1:
        agg_cols = [
            "Total_Combined_Cost_USD", "SoC_Adjusted_Cost_USD", "Work_And_SoC_Adjusted_Cost_USD",
            "Electricity_Cost_USD", "TX_Cost_USD", "Total_CO2_t",
            "SLA_Violation_All_Pct", "Thermal_Violation_Count", "Explicit_Defer_Decisions",
        ]
        summary_df = df.groupby("Scenario", sort=False)[agg_cols].mean().reset_index()
        agg_path = out_path.with_name(out_path.stem + "_mean_across_windows.csv")
        summary_df.to_csv(agg_path, index=False, float_format="%.6f")
        print(f"\n=== Mean Across {len(windows)} Held-Out Windows (saved to {agg_path}) ===", flush=True)
        print(summary_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
