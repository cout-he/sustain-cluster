"""Replay the two Phase 0 rules and export comparable task and energy ledgers."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envs.task_scheduling_env import TaskSchedulingEnv
from simulation.cluster_manager import DatacenterClusterManager
from utils.config_loader import load_yaml
from utils.experiment_accounting import classify_tasks, summarize_tasks
from utils.transmission_cost_loader import calculate_transmission_usage
from utils.transmission_region_mapper import map_location_to_region


STRATEGIES = ("local_only", "lowest_carbon_reserved")


class BaselineCluster(DatacenterClusterManager):
    """Keep the platform's RBC execution and observe the tasks it actually releases."""

    def __init__(self, release_end, **kwargs):
        super().__init__(**kwargs)
        self.release_end = release_end
        self.released = []

    def reset(self, *args, **kwargs):
        self.released.clear()
        super().reset(*args, **kwargs)

    def get_tasks_for_timestep(self, current_time):
        if current_time >= self.release_end:
            return []
        tasks = super().get_tasks_for_timestep(current_time)
        self.released.extend(tasks)
        return tasks


def build_env(strategy, sim_config, sites, start, release_end, end, sla_multiplier):
    cluster = BaselineCluster(
        release_end,
        config_list=[dict(site) for site in sites],
        simulation_year=start.year,
        init_day=start.dayofyear - 1,
        init_hour=start.hour,
        strategy=strategy,
        tasks_file_path=str(REPO_ROOT / sim_config["workload_path"]),
        cloud_provider=sim_config["cloud_provider"],
        workload_scale=sim_config["workload_scale"],
        sla_multiplier=sla_multiplier,
    )
    return TaskSchedulingEnv(
        cluster_manager=cluster,
        start_time=start,
        end_time=end,
        reward_fn=None,
        writer=None,
        sim_config={**sim_config, "strategy": strategy, "randomize_start": False},
    )


def require_close(label, actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError(f"{label}: recorded {actual}, expected {expected}")


def account_step(info, hours, ci_by_site, rates, transfers, dispatched_at):
    it_kwh = hvac_kwh = dc_kwh = dc_kg = dc_usd = 0.0
    for dc_info in info["datacenter_infos"].values():
        common, power, battery = dc_info["__common__"], dc_info["agent_dc"], dc_info["agent_bat"]
        it = power["dc_ITE_total_power_kW"] * hours
        hvac = power["dc_HVAC_total_power_kW"] * hours
        grid = common["energy_consumption_kwh"]
        carbon = common["carbon_emissions_kg"]
        require_close("IT + HVAC energy", grid, it + hvac)
        require_close("datacenter carbon", carbon, grid * battery["bat_avg_CI"] / 1000.0)
        it_kwh += it
        hvac_kwh += hvac
        dc_kwh += grid
        dc_kg += carbon
        dc_usd += common["energy_cost_USD"]

    legacy_carbon = info["transmission_emissions_total_kg"]
    legacy_energy = info["transmission_energy_total_kwh"]
    require_close("platform datacenter energy", info["total_dc_energy_kwh"], dc_kwh)
    require_close("platform combined carbon", info["total_emissions_kg_this_step"], dc_kg + legacy_carbon)
    require_close("platform combined energy", info["total_energy_kwh_this_step"], dc_kwh + legacy_energy)

    remote = 0
    tx_usd = tx_kwh = tx_kg = 0.0
    for tasks in info["task_distribution"].values():
        for task in tasks:
            task_id = id(task)
            if task_id in transfers:
                raise ValueError("A task was dispatched more than once")
            origin, destination = task.origin_dc_id, task.dest_dc_id
            cost, energy, carbon = 0.0, 0.0, 0.0
            if origin != destination:
                remote += 1
                cost, energy, carbon = calculate_transmission_usage(
                    task.bandwidth_gb, rates[origin, destination], ci_by_site[origin]
                )
            transfers[task_id] = (dispatched_at, cost, energy, carbon)
            tx_usd += cost
            tx_kwh += energy
            tx_kg += carbon

    return {
        "it_energy_kwh": it_kwh,
        "hvac_energy_kwh": hvac_kwh,
        "dc_energy_kwh": dc_kwh,
        "network_energy_kwh": tx_kwh,
        "total_energy_kwh": dc_kwh + tx_kwh,
        "dc_carbon_kg": dc_kg,
        "network_carbon_kg": tx_kg,
        "total_carbon_kg": dc_kg + tx_kg,
        "dc_electricity_cost_usd": dc_usd,
        "network_cost_usd": tx_usd,
        "operating_cost_usd": dc_usd + tx_usd,
        "remote_dispatches": remote,
        "legacy_execution_network_energy_kwh": legacy_energy,
        "legacy_execution_network_carbon_kg": legacy_carbon,
    }


def snapshot(env, finished, cutoff):
    cluster = env.cluster_manager
    return classify_tasks(
        cluster.released,
        cutoff=cutoff,
        finished=finished,
        running=(task for dc in cluster.datacenters.values() for task in dc.running_tasks),
        queued=(task for dc in cluster.datacenters.values() for task in dc.pending_tasks),
        in_transit=(task for _, task, _ in cluster.in_transit_tasks),
        unassigned=env.current_tasks,
    )


def task_records(released, states, transfers):
    records, workload = [], hashlib.sha256()
    for index, (task, status) in enumerate(zip(released, states), start=1):
        dispatch, cost, energy, carbon = transfers.get(id(task), (None, 0.0, 0.0, 0.0))
        inputs = {
            "release_id": index,
            "job_name": task.job_name,
            "arrival_utc": task.arrival_time.isoformat(),
            "sla_deadline_utc": task.sla_deadline.isoformat(),
            "origin_dc": task.origin_dc_id,
            "cpu_cores": float(task.cores_req),
            "gpus": float(task.gpu_req),
            "memory_gb": float(task.mem_req),
            "duration_minutes": float(task.duration),
            "bandwidth_gb": float(task.bandwidth_gb),
        }
        workload.update((json.dumps(inputs, ensure_ascii=False) + "\n").encode("utf-8"))
        records.append({
            **inputs,
            "dispatched_utc": dispatch,
            "destination_dc": task.dest_dc_id,
            "queue_arrival_utc": task.queue_arrival_time,
            "start_utc": task.start_time,
            "scheduled_finish_utc": task.finish_time,
            "network_energy_kwh": energy,
            "network_carbon_kg": carbon,
            "network_cost_usd": cost,
            "terminal_state": status,
        })
    return records, workload.hexdigest()


def total_steps(steps):
    totals = {
        key: math.fsum(step[key] for step in steps)
        for key in steps[0]
        if key not in ("time_utc", "releasing_tasks")
    }
    totals["steps"] = len(steps)
    for key in ("released", "remote_dispatches"):
        totals[key] = int(totals[key])
    require_close("total carbon", totals["total_carbon_kg"], totals["dc_carbon_kg"] + totals["network_carbon_kg"])
    return totals


def run_baseline(strategy, sim_config, sites, start, release_end, end, seed, sla_multiplier):
    began = time.perf_counter()
    env = build_env(strategy, sim_config, sites, start, release_end, end, sla_multiplier)
    env.reset(seed=seed)
    cluster = env.cluster_manager
    minutes = sim_config["timestep_minutes"]
    timestep = pd.Timedelta(minutes=minutes)
    dc_ids = {name: dc.dc_id for name, dc in cluster.datacenters.items()}
    regions = {
        dc.dc_id: map_location_to_region(dc.location, cluster.cloud_provider)
        for dc in cluster.datacenters.values()
    }
    rates = {
        (src, dst): float(cluster.transmission_matrix.loc[origin, destination])
        for src, origin in regions.items()
        for dst, destination in regions.items()
        if src != dst
    }
    steps, finished, transfers = [], [], {}
    release_snapshot = None
    for t in pd.date_range(start, end, freq=timestep, inclusive="left"):
        if env.current_time != t:
            raise ValueError(f"Simulator clock {env.current_time} does not match ledger time {t}")
        released_before = len(cluster.released)
        _, _, terminated, truncated, info = env.step([])
        if (terminated or truncated) != (t + timestep == end):
            raise ValueError(f"Unexpected simulator termination flag at {t}")
        ci_by_site = {
            dc_ids[name]: dc_info["__common__"]["ci"]
            for name, dc_info in info["datacenter_infos"].items()
        }
        for dc_info in info["datacenter_infos"].values():
            finished.extend(dc_info["__common__"]["tasks_finished_this_step_objects"])
        metrics = account_step(info, minutes / 60.0, ci_by_site, rates, transfers, t)
        steps.append({
            "time_utc": t,
            "releasing_tasks": t < release_end,
            "released": len(cluster.released) - released_before,
            **metrics,
        })
        if t + timestep == release_end:
            release_snapshot = {**total_steps(steps), **summarize_tasks(snapshot(env, finished, release_end))}
        if len(steps) % (24 * 60 // minutes) == 0:
            print(f"{strategy}: {len(steps)} steps, {len(cluster.released)} tasks", flush=True)

    states = snapshot(env, finished, end)
    tasks, workload_sha256 = task_records(cluster.released, states, transfers)
    totals = total_steps(steps)
    if totals["released"] != len(tasks) or len(tasks) != release_snapshot["released"]:
        raise ValueError("Task totals disagree across the step ledger and settlement snapshots")
    for key in ("network_energy_kwh", "network_carbon_kg", "network_cost_usd"):
        require_close(f"per-task vs per-step {key}", math.fsum(row[key] for row in tasks), totals[key])
    return {
        "strategy": strategy,
        "workload_sha256": workload_sha256,
        "at_release_end": release_snapshot,
        "at_settlement_end": {**totals, **summarize_tasks(states)},
        "elapsed_seconds": time.perf_counter() - began,
    }, steps, tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-steps", type=int, help="Default: seven days from the simulation config")
    parser.add_argument("--tail-steps", type=int, default=96, help="Settlement-only steps after the release window")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/phase0/baselines")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    os.chdir(REPO_ROOT)
    config = load_yaml("configs/env/sim_config.yaml")["simulation"]
    sites = load_yaml("configs/env/datacenters.yaml")["datacenters"]
    minutes = config["timestep_minutes"]
    if minutes != 15:
        parser.error("Phase 0 requires the original 15-minute platform timestep")
    release_steps = args.release_steps if args.release_steps is not None else config["duration_days"] * 24 * 60 // minutes
    if release_steps < 1 or args.tail_steps < 0:
        parser.error("release-steps must be positive and tail-steps must be nonnegative")
    if not 0 < args.seed < 2**32:
        parser.error("seed must be between 1 and 4294967295 for the platform RNG")
    start = pd.Timestamp(year=config["year"], month=config["month"], day=config["init_day"], hour=config["init_hour"], tz="UTC")
    release_end = start + pd.Timedelta(minutes=minutes * release_steps)
    end = release_end + pd.Timedelta(minutes=minutes * args.tail_steps)
    # Standard multiplier in the original cluster manager (b1a11c4).
    sla_multiplier = 1.5
    runs = [run_baseline(s, config, sites, start, release_end, end, args.seed, sla_multiplier) for s in STRATEGIES]
    summaries = [summary for summary, _, _ in runs]
    if len({summary["workload_sha256"] for summary in summaries}) != 1:
        raise ValueError("The compared policies received different task inputs")

    output_dir.mkdir(parents=True, exist_ok=True)
    for summary, steps, tasks in runs:
        strategy = summary["strategy"]
        pd.DataFrame(steps).to_csv(output_dir / f"{strategy}_steps.csv", index=False)
        pd.DataFrame(tasks).to_csv(output_dir / f"{strategy}_tasks.csv", index=False)
    output = {
        "start_utc": start.isoformat(),
        "release_end_utc": release_end.isoformat(),
        "settlement_end_utc": end.isoformat(),
        "minutes_per_step": minutes,
        "release_steps": release_steps,
        "tail_steps": args.tail_steps,
        "seed": args.seed,
        "sla_multiplier": sla_multiplier,
        "workload_scale": config["workload_scale"],
        "sites": [site["location"] for site in sites],
        "strategies": summaries,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary_path, flush=True)


if __name__ == "__main__":
    main()
