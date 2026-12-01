"""Replay the four Phase 2 groups using the original DCcluster physics."""

import argparse
from collections import Counter
import hashlib
import json
import math
from operator import index
import os
from pathlib import Path
import sys
import time

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_phase0_baselines import account_step, require_close, snapshot, task_records, total_steps
from scripts.run_phase1_immediate_milp import (
    PHASE0_WORKLOAD,
    _decision_rows,
    _diagnostics,
    _finish_task_rows,
    _series_stats,
    build_manual_env,
)
from utils.config_loader import load_yaml
from utils.experiment_accounting import summarize_tasks
from utils.transmission_region_mapper import map_location_to_region


GROUPS = {
    "A": ("Immediate-Fixed-Persistence", "persistence"),
    "B": ("Rolling-Fixed-Persistence", "persistence"),
    "C": ("Immediate-Fixed-Forecast", "historical"),
    "D": ("Rolling-Fixed-Forecast", "historical"),
    "O": ("Rolling-Fixed-Oracle", "oracle"),
}
MAIN_GROUPS = ("A", "B", "C", "D")
PHASE1_CALIBRATION = "b7b2423bd0febedfe72d786793cc2c6826d390c0f7f6d7c6ab084e55267522f4"
CI_COLUMN = "Carbon Intensity gCO₂eq/kWh (direct)"


class RollingLedger:
    """Keep new arrivals and previously deferred jobs distinct at each step."""

    def __init__(self, env):
        self.env = env
        self.deferred = ()
        self.release_ids = {}
        self.defer_steps = Counter()

    def step(self, actions, now):
        env = self.env
        if env.current_time != now:
            raise ValueError(f"Simulator time {env.current_time} differs from ledger time {now}")
        cluster = env.cluster_manager
        new = tuple(cluster.released[cluster.observed_releases:])
        batch = self.deferred + new
        if tuple(map(id, env.current_tasks)) != tuple(map(id, batch)):
            raise ValueError("The platform must present deferred tasks before current new arrivals")
        if now >= cluster.release_end and new:
            raise ValueError("New tasks were released after the release window")
        for ordinal, task in enumerate(new, cluster.observed_releases + 1):
            task_id = id(task)
            if task_id in self.release_ids:
                raise ValueError("A task was released more than once")
            self.release_ids[task_id] = ordinal

        actions = tuple(map(index, actions))
        ordered_sites = tuple(dc.dc_id for dc in cluster.datacenters.values())
        if len(actions) != len(batch) or any(not 0 <= action <= len(ordered_sites) for action in actions):
            raise ValueError("Every waiting task needs one valid site or defer action")
        deferred = []
        expected = {}
        for task, action in zip(batch, actions):
            task_id = id(task)
            if now > task.sla_deadline:  # Original manual action override.
                expected[task_id] = task.origin_dc_id
            elif action == 0:
                deferred.append(task)
                self.defer_steps[task_id] += 1
            else:
                expected[task_id] = ordered_sites[action - 1]

        self.deferred = tuple(deferred)
        cluster.observed_releases += len(new)
        cluster.dispatches = {}
        _, _, terminated, truncated, info = env.step(actions)
        dispatched = [task for tasks in cluster.dispatches.values() for task in tasks]
        actual = {id(task): task.dest_dc_id for task in dispatched}
        if len(dispatched) != len(expected) or actual != expected:
            raise ValueError("The actual routing does not match the dispatched task partition")
        next_batch = self.deferred + tuple(cluster.released[cluster.observed_releases:])
        if tuple(map(id, env.current_tasks)) != tuple(map(id, next_batch)):
            raise ValueError("The platform lost or re-ordered waiting tasks")
        return len(new), terminated or truncated, {**info, "task_distribution": cluster.dispatches}


def site_context(cluster):
    dc_ids = {name: site.dc_id for name, site in cluster.datacenters.items()}
    locations = {site.dc_id: site.location for site in cluster.datacenters.values()}
    regions = {site: map_location_to_region(loc, cluster.cloud_provider) for site, loc in locations.items()}
    rates = {
        (src, dst): float(cluster.transmission_matrix.loc[origin, destination])
        for src, origin in regions.items()
        for dst, destination in regions.items()
        if src != dst
    }
    return dc_ids, locations, rates


def record_plan(now, batch, decision, timestep, ledger, locations, first, latest, batches, attempts, plans):
    prediction = {}
    attempt_start = len(attempts)
    _decision_rows(now, batch, decision, timestep, prediction, batches, attempts)
    for row, phase in zip(attempts[attempt_start:], decision.attempt_phases, strict=True):
        row["phase"] = phase
    site_ids = tuple(locations)
    for task, action, planned_site, planned_tick in zip(
        batch, decision.actions, decision.planned_actions, decision.planned_dispatch_ticks, strict=True
    ):
        task_id = id(task)
        task_plan = {
            **prediction[task_id],
            "release_id": ledger.release_ids[task_id],
            "decision_utc": now,
            "sent_action": action,
            "planned_action": planned_site,
            "planned_dc_id": site_ids[planned_site - 1],
            "planned_dispatch_tick": planned_tick,
            "planned_dispatch_utc": now + planned_tick * timestep,
            "forced_origin": now > task.sla_deadline,
            "actual_dispatched": task.dest_dc_id is not None,
            "actual_destination_dc": task.dest_dc_id,
        }
        first.setdefault(task_id, task_plan)
        latest[task_id] = task_plan
        plans.append(task_plan)


def add_task_diagnostics(tasks, released, ledger, first, latest):
    timing_keys = ("predicted_start_utc", "predicted_finish_utc", "predicted_sla",
                   "predicted_network_carbon_kg", "predicted_compute_carbon_kg", "fallback_reason")
    _finish_task_rows(tasks, released, {key: {k: plan[k] for k in timing_keys} for key, plan in latest.items()})
    for task, row in zip(released, tasks, strict=True):
        task_id = id(task)
        initial, final = first[task_id], latest[task_id]
        row.update({
            "active_defer_steps": ledger.defer_steps[task_id],
            "active_defer_minutes": ledger.defer_steps[task_id] * 15,
            "initial_planned_dispatch_utc": initial["planned_dispatch_utc"],
            "initial_planned_dc_id": initial["planned_dc_id"],
            "initial_predicted_start_utc": initial["predicted_start_utc"],
            "initial_predicted_finish_utc": initial["predicted_finish_utc"],
            "final_plan_utc": final["decision_utc"],
            "final_sent_action": final["sent_action"],
            "final_planned_dc_id": final["planned_dc_id"],
            "forced_origin": final["forced_origin"],
        })


def run_group(group, config, sites, start, release_end, end, seed, scheduler, horizon, history_days):
    from schedulers.carbon_forecaster import CarbonForecaster
    from schedulers.state_snapshot import take_snapshot

    began = time.perf_counter()
    strategy, mode = GROUPS[group]
    env = build_manual_env(config, sites, start, release_end, end, 1.5)
    env.reset(seed=seed)
    cluster = env.cluster_manager
    timestep = env.time_step
    ledger = RollingLedger(env)
    dc_ids, locations, rates = site_context(cluster)
    steps, finished, batches, attempts, plans, forecast_rows = [], [], [], [], [], []
    transfers, first, latest = {}, {}, {}
    release_snapshot = None
    with CarbonForecaster(REPO_ROOT / "data", locations, start.year, mode, history_days=history_days) as forecaster:
        for now in pd.date_range(start, end, freq=timestep, inclusive="left"):
            batch = tuple(env.current_tasks)
            forecast = forecaster.as_of(now) if batch or now < release_end else None
            if now < release_end:
                # Report identical exogenous forecast leads for all four groups.
                for site_id in locations:
                    for lead in range(8):
                        forecast_rows.append((now, site_id, lead, forecast.intensity(site_id, lead)))
            actions = ()
            if batch:
                effective_horizon = min(horizon, (end - now) // timestep)
                decision = scheduler.decide(take_snapshot(env), forecast, effective_horizon)
                actions = decision.actions
            released, done, info = ledger.step(actions, now)
            if batch:
                record_plan(now, batch, decision, timestep, ledger, locations, first, latest, batches, attempts, plans)
                batches[-1]["horizon_steps"] = effective_horizon
                batches[-1]["new_tasks"] = released
                batches[-1]["deferred_from_previous"] = len(batch) - released
                batches[-1]["actual_dispatched"] = len(batch) - len(ledger.deferred)
                batches[-1]["deferred_to_next"] = len(ledger.deferred)
            if done != (now + timestep == end):
                raise ValueError(f"Unexpected simulator termination flag at {now}")
            ci_by_site = {
                dc_ids[name]: row["__common__"]["ci"] for name, row in info["datacenter_infos"].items()
            }
            for dc_info in info["datacenter_infos"].values():
                finished.extend(dc_info["__common__"]["tasks_finished_this_step_objects"])
            metrics = account_step(info, timestep / pd.Timedelta(hours=1), ci_by_site, rates, transfers, now)
            steps.append({
                "time_utc": now,
                "releasing_tasks": now < release_end,
                "released": released,
                **metrics,
                "deferred_in": len(batch) - released,
                "deferred_out": len(ledger.deferred),
                "dispatched": len(batch) - len(ledger.deferred),
            })
            if now + timestep == release_end:
                release_snapshot = {**total_steps(steps), **summarize_tasks(snapshot(env, finished, release_end))}
            if len(steps) % 96 == 0:
                print(f"{group} {strategy}: {len(steps)} steps, {cluster.observed_releases} releases", flush=True)

    states = snapshot(env, finished, end)
    tasks, fingerprint = task_records(cluster.released, states, transfers)
    totals = total_steps(steps)
    if totals["released"] != len(tasks) or len(tasks) != release_snapshot["released"]:
        raise ValueError("Task releases disagree between step and task ledgers")
    if len(transfers) + len(ledger.deferred) != len(tasks) or totals["dispatched"] != len(transfers):
        raise ValueError("Dispatches and terminal waiting do not partition the released tasks")
    for key in ("network_energy_kwh", "network_carbon_kg", "network_cost_usd"):
        require_close(f"task vs step {key}", math.fsum(row[key] for row in tasks), totals[key])
    add_task_diagnostics(tasks, cluster.released, ledger, first, latest)
    optim = _diagnostics(tasks, batches, attempts)
    fallback_ids = {row["release_id"] for row in plans if row["fallback_reason"] is not None}
    optim.update({
        "fallback_task_decisions": optim["fallback_tasks"],
        "fallback_tasks": len(fallback_ids),
        "fallback_task_rate": len(fallback_ids) / len(tasks) if tasks else 0.0,
        **{
            key: _series_stats([row[key] for row in attempts if row[key] is not None])
            for key in ("variables", "constraints", "mip_gap")
        },
    })
    deferred_minutes = [row["active_defer_minutes"] for row in tasks if row["active_defer_steps"]]
    distribution = Counter((row["origin_dc"], row["destination_dc"]) for row in tasks)
    summary = {
        "group": group,
        "strategy": strategy,
        "mode": mode,
        "horizon_steps": horizon,
        "workload_sha256": fingerprint,
        "at_release_end": release_snapshot,
        "at_settlement_end": {**totals, **summarize_tasks(states)},
        "elapsed_seconds": time.perf_counter() - began,
        "optimizer": optim,
        "deferred_tasks": len(deferred_minutes),
        "deferred_task_rate": len(deferred_minutes) / len(tasks) if tasks else 0.0,
        "defer_minutes_deferred_tasks": _series_stats(deferred_minutes),
        "defer_minutes_all_tasks": _series_stats([row["active_defer_minutes"] for row in tasks]),
        "forced_origin_dispatches": sum(row["forced_origin"] for row in tasks),
        "site_dispatch_counts": {
            location: sum(count for (_, dest), count in distribution.items() if dest == site)
            for site, location in locations.items()
        },
        "origin_destination_counts": {
            location: {
                target: distribution[site, dest] for dest, target in locations.items()
            }
            for site, location in locations.items()
        },
    }
    return summary, steps, tasks, batches, attempts, plans, forecast_rows


def evaluate_forecasts(rows, locations, year, target):
    """Join archived truth only after the policies have completed all decisions."""
    frame = pd.DataFrame(rows, columns=["decision_utc", "site_id", "lead_ticks", "prediction_g_per_kwh"])
    frame["target_utc"] = frame["decision_utc"] + pd.to_timedelta(frame["lead_ticks"] * 15, unit="min")
    frame["actual_g_per_kwh"] = math.nan
    for site_id, location in locations.items():
        filename = REPO_ROOT / "data/carbon_intensity" / location / str(year) / f"{location}_{year}_hourly.csv"
        table = pd.read_csv(filename, usecols=["Datetime (UTC)", CI_COLUMN])
        truth = pd.Series(table[CI_COLUMN].to_numpy(), index=pd.to_datetime(table["Datetime (UTC)"], utc=True))
        mask = frame["site_id"] == site_id
        target_hours = frame.loc[mask, "target_utc"].dt.floor("h")
        frame.loc[mask, "actual_g_per_kwh"] = truth.reindex(target_hours).to_numpy()
    frame["error_g_per_kwh"] = frame["prediction_g_per_kwh"] - frame["actual_g_per_kwh"]
    frame.to_csv(target, index=False)

    def metrics(sample):
        errors = sample["error_g_per_kwh"].dropna()
        if errors.empty:
            return {"count": 0, "bias": None, "mae": None, "rmse": None}
        return {
            "count": len(errors),
            "bias": float(errors.mean()),
            "mae": float(errors.abs().mean()),
            "rmse": float((errors.pow(2).mean()) ** 0.5),
        }

    return {
        "unit": "g CO2e/kWh",
        "reference": "raw UTC hourly archive, joined after simulation",
        "common_release_window": metrics(frame),
        "by_lead_tick": {str(int(lead)): metrics(sample) for lead, sample in frame.groupby("lead_ticks")},
    }


def phase1_reference(output, reference_dir):
    if reference_dir is not None:
        candidates = [reference_dir]
    else:
        candidates = [REPO_ROOT / "results/phase1" / case for case in ("full", "day", "smoke")]
    fields = ("start_utc", "release_end_utc", "settlement_end_utc", "seed", "workload_scale", "calibration_sha256")
    for directory in candidates:
        source = directory / "summary.json"
        if source.is_file():
            saved = json.loads(source.read_text(encoding="utf-8"))
            if all(saved.get(field) == output[field] for field in fields):
                return directory, saved
    if reference_dir is not None:
        raise ValueError(f"No Phase 1 reference matching this experiment at {reference_dir}")
    return None, None


def compare_phase1(output_dir, reference_dir, previous, group_a, sites):
    group = next(item for item in previous["strategies"] if item["strategy"] == "immediate_fixed_ilp")
    if group["workload_sha256"] != group_a["workload_sha256"]:
        raise ValueError("Group A has a different workload fingerprint from Phase 1")
    for source_name in ("at_release_end", "at_settlement_end"):
        if {key: group_a[source_name][key] for key in group[source_name]} != group[source_name]:
            raise ValueError(f"Group A and Phase 1 differ in {source_name} metrics")
    for ledger in ("tasks", "steps"):
        current = pd.read_csv(output_dir / f"A_{ledger}.csv", float_precision="round_trip")
        source = pd.read_csv(reference_dir / f"immediate_fixed_ilp_{ledger}.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(current[source.columns], source, check_exact=True)
        if ledger == "tasks":
            positions = {site["dc_id"]: idx for idx, site in enumerate(sites, 1)}
            if not current["final_sent_action"].equals(source["destination_dc"].map(positions)):
                raise ValueError("Group A sent different positional immediate actions from Phase 1 destinations")
    return {
        "reference": str(reference_dir),
        "workload_sha256": group["workload_sha256"],
        "shared_task_and_step_columns_exact": True,
        "dispatch_actions_match_phase1_positional_destinations": True,
        "aggregate_metrics_exact": True,
    }


def compare_groups(output_dir, summaries):
    rows = {}
    for reference, rolling in (("A", "B"), ("C", "D")):
        if reference not in summaries or rolling not in summaries:
            continue
        fields = ["release_id", "job_name", "destination_dc", "dispatched_utc", "start_utc",
                  "scheduled_finish_utc", "terminal_state", "active_defer_minutes", "network_carbon_kg"]
        left = pd.read_csv(output_dir / f"{reference}_tasks.csv", usecols=fields)
        right = pd.read_csv(output_dir / f"{rolling}_tasks.csv", usecols=fields)
        paired = left.merge(right, on=["release_id", "job_name"], suffixes=("_immediate", "_rolling"), validate="one_to_one")
        if len(paired) != len(left) or len(paired) != len(right):
            raise ValueError(f"Unpaired tasks in {reference}/{rolling}")
        for field in ("destination_dc", "dispatched_utc", "terminal_state"):
            old, new = paired[f"{field}_immediate"], paired[f"{field}_rolling"]
            paired[f"{field}_changed"] = (old != new) & ~(old.isna() & new.isna())
        changed = paired["destination_dc_changed"] | paired["dispatched_utc_changed"]
        paired.loc[changed | paired["terminal_state_changed"]].to_csv(
            output_dir / f"{rolling}_vs_{reference}_changed_tasks.csv", index=False
        )
        zero, active = (summaries[g]["at_settlement_end"] for g in (reference, rolling))
        rows[f"{rolling}_vs_{reference}"] = {
            "tasks_with_site_or_dispatch_changed": int(changed.sum()),
            "tasks_with_site_changed": int(paired["destination_dc_changed"].sum()),
            "tasks_with_dispatch_time_changed": int(paired["dispatched_utc_changed"].sum()),
            "tasks_with_terminal_state_changed": int(paired["terminal_state_changed"].sum()),
            "actual_total_carbon_delta_kg": active["total_carbon_kg"] - zero["total_carbon_kg"],
            "actual_sla_not_met_rate_delta": active["sla_not_met_rate"] - zero["sla_not_met_rate"],
        }
    return rows


def main():
    from schedulers.fixed_energy_model import FixedEnergyModel
    from schedulers.rolling_scheduler import RollingScheduler

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-steps", type=int, help="Default: 672 steps from the simulation config")
    parser.add_argument("--tail-steps", type=int, default=96)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--horizon-steps", type=int)
    parser.add_argument("--groups", nargs="+", choices=tuple(GROUPS), default=list(MAIN_GROUPS))
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/env/rolling_ilp_config.yaml")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/phase2/full")
    parser.add_argument("--calibration", type=Path, help="Use a copy of the verified Phase 1 calibration file")
    parser.add_argument("--phase1-reference", type=Path)
    args = parser.parse_args()
    output_dir, config_path = args.output_dir.resolve(), args.config.resolve()
    reference = args.phase1_reference.resolve() if args.phase1_reference else None
    calibration = args.calibration.resolve() if args.calibration else None
    os.chdir(REPO_ROOT)
    sim_config = load_yaml("configs/env/sim_config.yaml")["simulation"]
    sites = load_yaml("configs/env/datacenters.yaml")["datacenters"]
    settings = load_yaml(config_path)["rolling_ilp"]
    calibration = calibration or REPO_ROOT / settings["calibration_path"]
    if sim_config["timestep_minutes"] != 15:
        parser.error("Phase 2 requires the original platform timestep of 15 minutes")
    release_steps = args.release_steps if args.release_steps is not None else sim_config["duration_days"] * 96
    horizon = args.horizon_steps if args.horizon_steps is not None else settings["horizon_steps"]
    if min(release_steps, horizon) < 1 or args.tail_steps < 0 or not 0 < args.seed < 2**32:
        parser.error("Release and dispatch horizons must be positive, tail nonnegative and seed in RNG range")
    if len(set(args.groups)) != len(args.groups):
        parser.error("Each experiment group may be selected once")
    main_output_dirs = {(REPO_ROOT / "results/phase2" / name).resolve() for name in ("full", "day", "smoke")}
    if "O" in args.groups and (len(args.groups) != 1 or output_dir in main_output_dirs):
        parser.error("Run oracle by itself and choose a separate output directory")

    calibration_sha256 = hashlib.sha256(calibration.read_bytes()).hexdigest()
    if calibration_sha256 != PHASE1_CALIBRATION:
        raise ValueError("The calibration file differs from the verified Phase 1 coefficients and PUE")
    start = pd.Timestamp(
        year=sim_config["year"], month=sim_config["month"], day=sim_config["init_day"],
        hour=sim_config["init_hour"], tz="UTC",
    )
    release_end = start + pd.Timedelta(minutes=15 * release_steps)
    end = release_end + pd.Timedelta(minutes=15 * args.tail_steps)
    solver = {key: settings[key] for key in (
        "backend", "fallback_backend", "time_limit_s", "mip_rel_gap", "max_refinements", "carbon_tolerance_kg",
    )}
    energy = FixedEnergyModel.load(calibration)
    output = {
        "start_utc": start.isoformat(),
        "release_end_utc": release_end.isoformat(),
        "settlement_end_utc": end.isoformat(),
        "minutes_per_step": 15,
        "release_steps": release_steps,
        "tail_steps": args.tail_steps,
        "seed": args.seed,
        "sla_multiplier": 1.5,
        "workload_scale": sim_config["workload_scale"],
        "calibration_sha256": calibration_sha256,
        "history_days": settings["history_days"],
        "solver_settings": solver,
        "sites": [site["location"] for site in sites],
    }
    reference_dir, previous = phase1_reference(output, reference)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries, forecasts = {}, {}
    for group in args.groups:
        controller = RollingScheduler(energy, **solver)
        group_horizon = horizon if group in ("B", "D", "O") else 1
        summary, steps, tasks, batches, attempts, plans, forecasts[group] = run_group(
            group, sim_config, sites, start, release_end, end, args.seed,
            controller, group_horizon, settings["history_days"],
        )
        summaries[group] = summary
        for label, rows in (
            ("steps", steps), ("tasks", tasks), ("optimizer_batches", batches),
            ("solver_attempts", attempts), ("plans", plans),
        ):
            pd.DataFrame(rows).to_csv(output_dir / f"{group}_{label}.csv", index=False)
        if group == "A" and reference_dir is not None:
            output["phase1_regression"] = compare_phase1(output_dir, reference_dir, previous, summary, sites)

    fingerprints = {item["workload_sha256"] for item in summaries.values()}
    if len(fingerprints) != 1:
        raise ValueError("The groups received different workload input fingerprints")
    if (start, release_steps, args.seed, sim_config["workload_scale"]) == (
        pd.Timestamp("2023-08-01T05:00Z"), 672, 123, 1,
    ):
        if fingerprints != {PHASE0_WORKLOAD} or any(
            item["at_settlement_end"]["released"] != 18802 for item in summaries.values()
        ):
            raise ValueError("The full-week workload differs from the verified Phase 1 input")
    for group, rows in forecasts.items():
        summaries[group]["forecast_error"] = evaluate_forecasts(
            rows, {site["dc_id"]: site["location"] for site in sites},
            start.year, output_dir / f"{group}_forecast_errors.csv",
        )
    output["strategies"] = list(summaries.values())
    output["comparisons"] = compare_groups(output_dir, summaries)
    output["auxiliary_phase1_rules"] = (
        [item for item in previous["strategies"] if item["strategy"] in ("local_only", "lowest_carbon_reserved")]
        if previous else []
    )
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary_path, flush=True)


if __name__ == "__main__":
    main()
