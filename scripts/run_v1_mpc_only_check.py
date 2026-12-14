"""Run the three locked HRL-MPC Phase A scenarios from the repository root."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from algorithms.lower_convex_mpc import CARBON_PRICE_USD_PER_KG
from envs.sustaindc.continuous_battery import ThermalModel
from simulation.cluster_manager import DatacenterClusterManager
from utils.config_loader import load_yaml


ROOT = Path(__file__).resolve().parents[1]
START_UTC = pd.Timestamp("2023-08-01 05:00:00", tz="UTC")
SEED = 123
SLA_COST_USD_PER_TASK = 10.0
SCENARIOS = (
    ("RBC (Local Only)", "local_only", False),
    ("RBC (LC Step-Res)", "lowest_carbon_reserved", False),
    ("MPC-only", "lowest_carbon_reserved", True),
)
SLA_CAUSES = ("transit_only", "queue_only", "transit_dom_mixed", "queue_dom_mixed", "joint_compound")


def sla_cause(task):
    transit_min = (task.queue_arrival_time - task.arrival_time).total_seconds() / 60
    queue_min = (task.start_time - task.queue_arrival_time).total_seconds() / 60
    slack_min = (task.sla_deadline - task.arrival_time).total_seconds() / 60 - task.duration
    if transit_min > 0 and queue_min <= 0:
        return "transit_only"
    if queue_min > 0 and transit_min <= 0:
        return "queue_only"
    if transit_min > slack_min + 1e-6:
        return "transit_dom_mixed"
    if queue_min > slack_min + 1e-6:
        return "queue_dom_mixed"
    return "joint_compound"


def run_case(scenario, strategy, use_mpc, config, sites, *, steps):
    cluster = DatacenterClusterManager(
        config_list=[dict(site, use_mpc_control=use_mpc, use_rl_hvac=False) for site in sites],
        simulation_year=START_UTC.year,
        init_day=START_UTC.dayofyear - 1,
        init_hour=START_UTC.hour,
        strategy=strategy,
        tasks_file_path=str(ROOT / config["workload_path"]),
        shuffle_datacenter_order=config["shuffle_datacenters"],
        cloud_provider=config["cloud_provider"],
        randomize_start=config["randomize_start"],
        weather_noise=config["weather_noise"],
        workload_scale=config["workload_scale"],
        task_scale=config["task_scale"],
        sla_multiplier=config["sla_multiplier"],
        physics_mode=config["physics_mode"],
        capacity_scale=config["capacity_scale"],
    )
    cluster.reset(seed=SEED)

    step_delta = pd.Timedelta(minutes=config["timestep_minutes"])
    dt = step_delta.total_seconds() / 3600
    thermal = ThermalModel()
    zone = dict.fromkeys(cluster.datacenters, thermal.initial_c)
    totals = Counter()
    sla = Counter()
    zone_temperatures, setpoints, soc_values = [], [], []
    step_times, mpc_times, solve_times, temperature_errors = [], [], [], []
    for step in range(steps):
        start = perf_counter()
        result = cluster.step(START_UTC + step * step_delta)
        step_times.append(1000.0 * (perf_counter() - start))
        totals["tx_usd"] += result["transmission_cost_total_usd"]
        totals["tx_co2_kg"] += result["transmission_emissions_total_kg"]
        totals["tx_kwh"] += result["transmission_energy_total_kwh"]
        totals["routed"] += sum(map(len, result["task_distribution"].values()))

        site_mpc_ms = site_solve_ms = 0.0
        for name, info in result["datacenter_infos"].items():
            dc = info["agent_dc"]
            common = info["__common__"]
            battery = info["agent_bat"]
            setpoint = dc["dc_crac_setpoint"]
            it_kw = dc["dc_ITE_total_power_kW"]
            facility_kw = dc["dc_total_power_kW"]
            totals["grid_kwh"] += common["energy_consumption_kwh"]
            totals["elec_usd"] += common["energy_cost_USD"]
            totals["dc_co2_kg"] += common["carbon_emissions_kg"]
            totals["facility_kwh"] += facility_kw * dt
            totals["it_kwh"] += it_kw * dt
            totals["water_m3"] += dc["dc_water_usage"] / 1000.0
            setpoints.append(setpoint)

            if use_mpc:
                zone[name] = dc["dc_zone_temperature_c"]
                temperature_errors.append(abs(zone[name] - dc["dc_mpc_predicted_zone_c"]))
                site_mpc_ms += dc["dc_mpc_control_ms"]
                site_solve_ms += dc["dc_mpc_solve_ms"]
                totals["tight_limit_slack"] += dc["dc_mpc_thermal_slack_c"] > 1e-7
                totals["thermal_dual_active"] += dc["dc_mpc_thermal_sensitivity"] > 1e-7
                totals["wear_usd"] += battery["bat_degradation_usd"]
                charge, discharge = battery["bat_charge_kw"], battery["bat_discharge_kw"]
                totals["charge_kwh"] += charge * dt
                totals["discharge_kwh"] += discharge * dt
                totals["charge_steps"] += charge > 1e-7
                totals["discharge_steps"] += discharge > 1e-7
                totals["simultaneous_steps"] += charge > 1e-7 and discharge > 1e-7
                soc_values.append(battery["bat_soc"])
            else:
                if setpoint != 22.0 or abs(common["energy_consumption_kwh"] - facility_kw * dt) > 1e-7:
                    raise RuntimeError("RBC baseline must use fixed 22 C and no storage dispatch")
                rated_it_kw = cluster.datacenters[name].dc_env._it_rated_w / 1000
                zone[name] = thermal.advance(zone[name], setpoint, it_kw, rated_it_kw)

            zone_temperatures.append(zone[name])
            for task in common["tasks_finished_this_step_objects"]:
                totals["finished"] += 1
                if not task.sla_met:
                    sla[sla_cause(task)] += 1

        mpc_times.append(site_mpc_ms)
        solve_times.append(site_solve_ms)
        if (step + 1) % 96 == 0:
            print(f"{scenario}: {step + 1}/{steps} steps", flush=True)

    unfinished_running = sum(len(dc.running_tasks) for dc in cluster.datacenters.values())
    unfinished_pending = sum(len(dc.pending_tasks) for dc in cluster.datacenters.values())
    unfinished_transit = len(cluster.in_transit_tasks)
    accounted = totals["finished"] + unfinished_running + unfinished_pending + unfinished_transit
    if accounted != totals["routed"]:
        raise RuntimeError(f"Task accounting mismatch: {accounted} accounted, {totals['routed']} routed")
    if use_mpc and (totals["simultaneous_steps"] or min(soc_values) < 0.1 - 1e-9 or max(soc_values) > 0.9 + 1e-9):
        raise RuntimeError("Closed-loop battery violated its physical limits")

    violations = sum(sla.values())
    co2_kg = totals["dc_co2_kg"] + totals["tx_co2_kg"]
    carbon_usd = CARBON_PRICE_USD_PER_KG * co2_kg
    operating_usd = totals["elec_usd"] + totals["wear_usd"] + totals["tx_usd"] + carbon_usd
    sla_usd = SLA_COST_USD_PER_TASK * violations
    overshoot = np.asarray(zone_temperatures) - thermal.maximum_c
    overshoot = overshoot[overshoot > 1e-7]
    quartiles = np.quantile(overshoot, [0.25, 0.5, 0.75]) if overshoot.size else [None] * 3

    row = {
        "Scenario": scenario, "Upper_Strategy": strategy, "Steps": steps, "Seed": SEED,
        "Start_UTC": START_UTC.isoformat(),
        "Total_Combined_Cost_USD": operating_usd + sla_usd,
        "Operating_Cost_Incl_Carbon_USD": operating_usd,
        "Electricity_Cost_USD": totals["elec_usd"], "Battery_Degradation_USD": totals["wear_usd"],
        "TX_Cost_USD": totals["tx_usd"], "Carbon_Cost_USD": carbon_usd, "SLA_Penalty_USD": sla_usd,
        "Total_CO2_t": co2_kg / 1000, "DC_CO2_t": totals["dc_co2_kg"] / 1000,
        "TX_CO2_t": totals["tx_co2_kg"] / 1000,
        "Total_Energy_MWh": (totals["grid_kwh"] + totals["tx_kwh"]) / 1000,
        "DC_Grid_Energy_MWh": totals["grid_kwh"] / 1000,
        "TX_Energy_MWh": totals["tx_kwh"] / 1000,
        "Facility_Energy_MWh": totals["facility_kwh"] / 1000,
        "IT_Energy_MWh": totals["it_kwh"] / 1000,
        "Average_PUE": totals["facility_kwh"] / totals["it_kwh"], "Water_m3": totals["water_m3"],
        "Thermal_Violation_Count": int(overshoot.size), "Max_Zone_Temp_C": max(zone_temperatures),
        "Thermal_Exceedance_Q1_C": quartiles[0], "Thermal_Exceedance_Q2_C": quartiles[1],
        "Thermal_Exceedance_Q3_C": quartiles[2],
        "MPC_Tight_Limit_Slack_Site_Steps": totals["tight_limit_slack"],
        "MPC_Active_Thermal_Dual_Site_Steps": totals["thermal_dual_active"],
        "MPC_Max_Zone_Prediction_Error_C": max(temperature_errors, default=0.0) if use_mpc else None,
        "Min_Setpoint_C": min(setpoints), "Average_Setpoint_C": np.mean(setpoints), "Max_Setpoint_C": max(setpoints),
        "SLA_Violation_Pct": 100 * violations / max(1, totals["finished"]),
        "SLA_Violation_Count": violations,
        **{f"SLA_{cause}_Count": sla[cause] for cause in SLA_CAUSES},
        "SLA_explicit_defer_Count": 0,
        "Routed_Tasks": totals["routed"], "Finished_Tasks": totals["finished"],
        "Unfinished_Running": unfinished_running, "Unfinished_Pending": unfinished_pending,
        "Unfinished_In_Transit": unfinished_transit,
        "Battery_Charge_kWh": totals["charge_kwh"], "Battery_Discharge_kWh": totals["discharge_kwh"],
        "Battery_Charge_Site_Steps": totals["charge_steps"], "Battery_Discharge_Site_Steps": totals["discharge_steps"],
        "Battery_Simultaneous_Site_Steps": totals["simultaneous_steps"],
        "Battery_Min_SoC": min(soc_values) if soc_values else None,
        "Battery_Max_SoC": max(soc_values) if soc_values else None,
        "Battery_Initial_Stored_kWh": sum(dc.continuous_battery.capacity_kwh * dc.continuous_battery.initial_soc
                                          for dc in cluster.datacenters.values()) if use_mpc else None,
        "Battery_Final_Stored_kWh": sum(dc.continuous_battery.energy_kwh
                                        for dc in cluster.datacenters.values()) if use_mpc else None,
        "Average_Step_ms": np.mean(step_times), "Average_5_Site_MPC_ms": np.mean(mpc_times) if use_mpc else None,
        "Average_5_Site_MPC_Solve_ms": np.mean(solve_times) if use_mpc else None,
    }
    return row


def main():
    config = load_yaml(ROOT / "configs/env/sim_config_paper.yaml")["simulation"]
    sites = load_yaml(ROOT / "configs/env/datacenters.yaml")["datacenters"]
    steps = config["duration_days"] * 24 * 60 // config["timestep_minutes"]
    rows = [run_case(*case, config, sites, steps=steps) for case in SCENARIOS]

    # The two LC runs must have the same routing, completed work and SLA breakdown.
    routing_fields = ["Routed_Tasks", "Finished_Tasks", "SLA_Violation_Count",
                      "Unfinished_Running", "Unfinished_Pending", "Unfinished_In_Transit",
                      *(f"SLA_{cause}_Count" for cause in SLA_CAUSES)]
    if any(rows[1][field] != rows[2][field] for field in routing_fields):
        raise RuntimeError("LC baseline and MPC runs did not receive matching workload outcomes")

    path = ROOT / "experiment_reports/v1_mpc_only_check.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.9f")
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
