"""Compare immediate fixed-energy ILP with the two Phase 0 rules."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envs.task_scheduling_env import TaskSchedulingEnv
from scripts.run_phase0_baselines import (
    STRATEGIES,
    BaselineCluster,
    account_step,
    require_close,
    run_baseline,
    snapshot,
    task_records,
    total_steps,
)
from utils.config_loader import load_yaml
from utils.experiment_accounting import summarize_tasks
from utils.transmission_region_mapper import map_location_to_region


IMMEDIATE = "immediate_fixed_ilp"
PHASE0_WORKLOAD = "c30c545aefdcd1e79a800cc5c8b88efcbf043118ef43ba1c4a8948cdc309c4c9"


class ManualCluster(BaselineCluster):
    """Observe dispatches through the original manual action path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observed_releases = 0
        self.dispatches = {}

    def reset(self, *args, **kwargs):
        self.observed_releases = 0
        self.dispatches.clear()
        super().reset(*args, **kwargs)

    def route_task(self, task, dest_dc_name, current_time, logger=None):
        delay_s = super().route_task(task, dest_dc_name, current_time, logger)
        self.dispatches.setdefault(dest_dc_name, []).append(task)
        return delay_s


def build_manual_env(sim_config, sites, start, release_end, end, sla_multiplier):
    cluster = ManualCluster(
        release_end,
        config_list=[dict(site) for site in sites],
        simulation_year=start.year,
        init_day=start.dayofyear - 1,
        init_hour=start.hour,
        strategy="manual_rl",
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
        sim_config={
            **sim_config,
            "strategy": "manual_rl",
            "randomize_start": False,
            "single_action_mode": False,
            "disable_defer_action": False,
        },
    )


def step_manual(env, actions, now):
    if env.current_time != now:
        raise ValueError(f"Simulator clock {env.current_time} differs from ledger clock {now}")
    cluster = env.cluster_manager
    batch = tuple(env.current_tasks)
    preloaded = cluster.released[cluster.observed_releases:]
    if tuple(map(id, batch)) != tuple(map(id, preloaded)) or (now >= cluster.release_end and batch):
        raise ValueError("Manual step did not expose exactly this step's new arrivals")
    if len(batch) != len(actions) or any(not 1 <= action <= env.num_dcs for action in actions):
        raise ValueError("Every new task requires one immediate site action")

    cluster.observed_releases += len(batch)
    cluster.dispatches = {}
    _, _, terminated, truncated, info = env.step(actions)
    dispatched = [id(task) for tasks in cluster.dispatches.values() for task in tasks]
    if len(dispatched) != len(batch) or set(dispatched) != {id(task) for task in batch}:
        raise ValueError("Manual actions did not dispatch every current task once")
    return len(batch), terminated or truncated, {**info, "task_distribution": cluster.dispatches}


def _series_stats(values):
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    series = pd.Series(values)
    return {
        "count": len(values),
        "mean": float(series.mean()),
        "p50": float(series.quantile(0.50)),
        "p95": float(series.quantile(0.95)),
        "max": float(series.max()),
    }


def _decision_rows(now, batch, decision, timestep, predictions, batches, attempts):
    has_incumbent = any(attempt.selection is not None for attempt in decision.attempts)
    batches.append({
        "time_utc": now,
        "task_count": len(batch),
        "decision_elapsed_s": decision.elapsed_s,
        "validation_rounds": decision.validation_rounds,
        "predicted_late": decision.predicted_late,
        "fallback_reason": decision.fallback_reason,
        "has_solver_incumbent": has_incumbent,
        "attempt_count": len(decision.attempts),
    })
    for number, attempt in enumerate(decision.attempts, 1):
        attempts.append({
            "time_utc": now,
            "attempt": number,
            "backend": attempt.backend,
            "status": attempt.status,
            "variables": attempt.n_variables,
            "constraints": attempt.n_constraints,
            "solve_elapsed_s": attempt.elapsed_s,
            "mip_gap": attempt.mip_gap,
            "reason": attempt.reason,
            "has_incumbent": attempt.selection is not None,
        })
    for task, window, network, compute in zip(
        batch, decision.windows, decision.predicted_network_carbon_kg,
        decision.predicted_compute_carbon_kg, strict=True,
    ):
        predicted_start = now + window.start_tick * timestep if window else None
        predicted_finish = pd.Timestamp(window.finish_ns, unit="ns", tz="UTC") if window else None
        predictions[id(task)] = {
            "predicted_start_utc": predicted_start,
            "predicted_finish_utc": predicted_finish,
            "predicted_sla": (
                "no_window" if window is None else "late" if predicted_finish > task.sla_deadline else "on_time"
            ),
            "predicted_network_carbon_kg": network,
            "predicted_compute_carbon_kg": compute,
            "fallback_reason": decision.fallback_reason,
        }


def _finish_task_rows(tasks, released, predictions):
    one_minute = pd.Timedelta(minutes=1)
    for task, row in zip(released, tasks, strict=True):
        row.update(predictions[id(task)])
        predicted_start = row["predicted_start_utc"]
        predicted_finish = row["predicted_finish_utc"]
        row["actual_minus_predicted_start_minutes"] = (
            (row["start_utc"] - predicted_start) / one_minute
            if row["start_utc"] is not None and predicted_start is not None else None
        )
        row["actual_minus_predicted_finish_minutes"] = (
            (row["scheduled_finish_utc"] - predicted_finish) / one_minute
            if row["terminal_state"].startswith("completed") and predicted_finish is not None else None
        )
        predicted_network = row["predicted_network_carbon_kg"]
        row["actual_minus_predicted_network_carbon_kg"] = (
            row["network_carbon_kg"] - predicted_network if predicted_network is not None else None
        )


def _diagnostics(tasks, batches, attempts):
    fallbacks = [batch for batch in batches if batch["fallback_reason"] is not None]
    fallback_tasks = sum(batch["task_count"] for batch in fallbacks)
    return {
        "nonempty_batches": len(batches),
        "attempts_by_backend": dict(Counter(row["backend"] for row in attempts)),
        "attempts_by_status": dict(Counter(row["status"] for row in attempts)),
        "decision_elapsed_s": _series_stats([row["decision_elapsed_s"] for row in batches]),
        "solve_elapsed_s": _series_stats([row["solve_elapsed_s"] for row in attempts]),
        "fallback_batches": len(fallbacks),
        "fallback_batch_rate": len(fallbacks) / len(batches) if batches else 0.0,
        "fallback_batches_without_solver_incumbent": sum(not batch["has_solver_incumbent"] for batch in fallbacks),
        "fallback_tasks": fallback_tasks,
        "fallback_task_rate": fallback_tasks / len(tasks) if tasks else 0.0,
        "fallback_reasons": dict(Counter(batch["fallback_reason"] for batch in fallbacks)),
        "predicted_sla_counts": dict(Counter(row["predicted_sla"] for row in tasks)),
        "sla_comparison": dict(Counter(f'{row["predicted_sla"]}/{row["terminal_state"]}' for row in tasks)),
        **{
            key: {
                "signed": _series_stats([row[key] for row in tasks if row[key] is not None]),
                "absolute": _series_stats([abs(row[key]) for row in tasks if row[key] is not None]),
            }
            for key in (
                "actual_minus_predicted_start_minutes",
                "actual_minus_predicted_finish_minutes",
                "actual_minus_predicted_network_carbon_kg",
            )
        },
    }


def run_immediate(sim_config, sites, start, release_end, end, seed, sla_multiplier, scheduler):
    from schedulers.state_snapshot import HourlyCarbon, take_snapshot

    began = time.perf_counter()
    env = build_manual_env(sim_config, sites, start, release_end, end, sla_multiplier)
    env.reset(seed=seed)
    cluster = env.cluster_manager
    timestep = env.time_step
    dc_ids = {name: dc.dc_id for name, dc in cluster.datacenters.items()}
    locations = {dc.dc_id: dc.location for dc in cluster.datacenters.values()}
    regions = {site: map_location_to_region(loc, cluster.cloud_provider) for site, loc in locations.items()}
    rates = {
        (src, dst): float(cluster.transmission_matrix.loc[origin, destination])
        for src, origin in regions.items()
        for dst, destination in regions.items()
        if src != dst
    }
    steps, finished, transfers = [], [], {}
    predictions, batches, attempts = {}, [], []
    release_snapshot = None
    with HourlyCarbon(REPO_ROOT / "data", locations, start.year) as carbon:
        for now in pd.date_range(start, end, freq=timestep, inclusive="left"):
            actions = ()
            if env.current_tasks:
                decision = scheduler.decide(take_snapshot(env), carbon.as_of(env.current_time))
                actions = decision.actions
                _decision_rows(now, env.current_tasks, decision, timestep, predictions, batches, attempts)
            released, done, info = step_manual(env, actions, now)
            if done != (now + timestep == end):
                raise ValueError(f"Unexpected simulator termination flag at {now}")
            ci_by_site = {
                dc_ids[name]: dc_info["__common__"]["ci"] for name, dc_info in info["datacenter_infos"].items()
            }
            for dc_info in info["datacenter_infos"].values():
                finished.extend(dc_info["__common__"]["tasks_finished_this_step_objects"])
            metrics = account_step(info, timestep / pd.Timedelta(hours=1), ci_by_site, rates, transfers, now)
            steps.append({"time_utc": now, "releasing_tasks": now < release_end, "released": released, **metrics})
            if now + timestep == release_end:
                release_snapshot = {**total_steps(steps), **summarize_tasks(snapshot(env, finished, release_end))}
            if len(steps) % 96 == 0:
                print(f"{IMMEDIATE}: {len(steps)} steps, {cluster.observed_releases} tasks", flush=True)

    states = snapshot(env, finished, end)
    tasks, workload_sha256 = task_records(cluster.released, states, transfers)
    totals = total_steps(steps)
    if totals["released"] != len(tasks) or len(tasks) != release_snapshot["released"] or len(tasks) != len(transfers):
        raise ValueError("Manual releases disagree across the step ledger, task ledger, and settlement snapshots")
    for key in ("network_energy_kwh", "network_carbon_kg", "network_cost_usd"):
        require_close(f"per-task vs per-step {key}", math.fsum(row[key] for row in tasks), totals[key])
    _finish_task_rows(tasks, cluster.released, predictions)
    return {
        "strategy": IMMEDIATE,
        "workload_sha256": workload_sha256,
        "at_release_end": release_snapshot,
        "at_settlement_end": {**totals, **summarize_tasks(states)},
        "elapsed_seconds": time.perf_counter() - began,
        "optimizer": _diagnostics(tasks, batches, attempts),
    }, steps, tasks, batches, attempts


def main():
    from schedulers.fixed_energy_model import FixedEnergyModel
    from schedulers.immediate_scheduler import ImmediateScheduler

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-steps", type=int, help="Default: 672 steps from the simulation config")
    parser.add_argument("--tail-steps", type=int, default=96)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/phase1/full")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/env/immediate_milp_config.yaml")
    parser.add_argument("--calibration", type=Path, help="Override the calibrated coefficients path")
    args = parser.parse_args()
    output_dir, settings_path = args.output_dir.resolve(), args.config.resolve()
    calibration = args.calibration.resolve() if args.calibration is not None else None
    os.chdir(REPO_ROOT)
    sim_config = load_yaml("configs/env/sim_config.yaml")["simulation"]
    sites = load_yaml("configs/env/datacenters.yaml")["datacenters"]
    settings = load_yaml(settings_path)["immediate_milp"]
    calibration = calibration or REPO_ROOT / settings["calibration_path"]
    if sim_config["timestep_minutes"] != 15:
        parser.error("Phase 1 requires the original 15-minute platform timestep")
    release_steps = args.release_steps if args.release_steps is not None else sim_config["duration_days"] * 96
    if release_steps < 1 or args.tail_steps < 0 or not 0 < args.seed < 2**32:
        parser.error("Expected a positive release window, nonnegative tail and seed between 1 and 4294967295")
    start = pd.Timestamp(
        year=sim_config["year"], month=sim_config["month"], day=sim_config["init_day"],
        hour=sim_config["init_hour"], tz="UTC",
    )
    release_end = start + pd.Timedelta(minutes=15 * release_steps)
    end = release_end + pd.Timedelta(minutes=15 * args.tail_steps)
    sla_multiplier = 1.5
    solver_settings = {key: value for key, value in settings.items() if key != "calibration_path"}
    calibration_sha256 = hashlib.sha256(calibration.read_bytes()).hexdigest()
    scheduler = ImmediateScheduler(FixedEnergyModel.load(calibration), **solver_settings)
    common_args = (sim_config, sites, start, release_end, end, args.seed, sla_multiplier)
    runs = [run_baseline(strategy, *common_args) for strategy in STRATEGIES]
    summary, steps, tasks, batches, attempts = run_immediate(*common_args, scheduler)
    runs.append((summary, steps, tasks))
    fingerprints = {run[0]["workload_sha256"] for run in runs}
    if len(fingerprints) != 1:
        raise ValueError(f"Compared policies received different workload inputs: {fingerprints}")
    if (start, release_steps, args.seed, sim_config["workload_scale"]) == (
        pd.Timestamp("2023-08-01T05:00Z"), 672, 123, 1,
    ) and (fingerprints != {PHASE0_WORKLOAD} or len(tasks) != 18802):
        raise ValueError("Full-week workload does not match the verified Phase 0 input")

    output_dir.mkdir(parents=True, exist_ok=True)
    for summary, steps, tasks in runs:
        strategy = summary["strategy"]
        summary["site_dispatch_counts"] = {
            site["location"]: sum(row["destination_dc"] == site["dc_id"] for row in tasks) for site in sites
        }
        pd.DataFrame(steps).to_csv(output_dir / f"{strategy}_steps.csv", index=False)
        pd.DataFrame(tasks).to_csv(output_dir / f"{strategy}_tasks.csv", index=False)
    pd.DataFrame(batches).to_csv(output_dir / "optimizer_batches.csv", index=False)
    pd.DataFrame(attempts).to_csv(output_dir / "solver_attempts.csv", index=False)
    output = {
        "start_utc": start.isoformat(),
        "release_end_utc": release_end.isoformat(),
        "settlement_end_utc": end.isoformat(),
        "minutes_per_step": 15,
        "release_steps": release_steps,
        "tail_steps": args.tail_steps,
        "seed": args.seed,
        "sla_multiplier": sla_multiplier,
        "workload_scale": sim_config["workload_scale"],
        "calibration_sha256": calibration_sha256,
        "solver_settings": solver_settings,
        "sites": [site["location"] for site in sites],
        "strategies": [run[0] for run in runs],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary_path, flush=True)


if __name__ == "__main__":
    main()
