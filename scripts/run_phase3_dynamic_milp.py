"""Compare fixed and dynamic rolling objectives under the same physical replay."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.config_loader import load_yaml


GROUPS = {
    "F": "Rolling-Fixed",
    "L": "Rolling-Facility-Linear",
    "N": "Rolling-Nonlinear-IT",
    "D": "Rolling-Dynamic",
}
DAY_STEPS = 96
PHASE1_CALIBRATION = "b7b2423bd0febedfe72d786793cc2c6826d390c0f7f6d7c6ab084e55267522f4"
WORKLOAD_SHA = "c30c545aefdcd1e79a800cc5c8b88efcbf043118ef43ba1c4a8948cdc309c4c9"


def verify_fixed_regression(output_dir, reference_dir, current, previous):
    if current["workload_sha256"] != previous["workload_sha256"]:
        raise ValueError("F does not match the Phase 2 D workload fingerprint")
    for field in ("at_release_end", "at_settlement_end"):
        if current[field] != previous[field]:
            raise ValueError(f"F differs from Phase 2 D in {field}")
    identical = []
    for label in ("steps", "tasks", "plans"):
        if (output_dir / f"F_{label}.csv").read_bytes() != (reference_dir / f"D_{label}.csv").read_bytes():
            raise ValueError(f"F differs from Phase 2 D in the {label} ledger")
        identical.append(label)
    return {
        "reference": str(reference_dir),
        "identical_ledgers": identical,
        "unrounded_cutoff_metrics_exact": True,
        "total_carbon_kg": current["at_settlement_end"]["total_carbon_kg"],
        "workload_sha256": current["workload_sha256"],
    }


def phase2_reference(metadata, reference_path):
    candidates = [reference_path] if reference_path else [REPO_ROOT / "results/phase2" / n for n in ("smoke", "day", "full")]
    fields = ("start_utc", "release_end_utc", "settlement_end_utc", "seed", "sla_multiplier",
              "workload_scale", "history_days", "solver_settings", "calibration_sha256")
    for candidate in candidates:
        path = candidate / "summary.json"
        if not path.is_file():
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        if all(metadata[field] == document.get(field) for field in fields):
            group = next((item for item in document["strategies"] if item["group"] == "D"), None)
            if group and group["horizon_steps"] == metadata["horizon_steps"]:
                return candidate, group
    if reference_path is not None:
        raise ValueError(f"No matching Phase 2 D benchmark in {reference_path}")
    return None, None


def compare_runs(output_dir, summaries):
    metrics = ("total_carbon_kg", "dc_carbon_kg", "network_carbon_kg", "it_energy_kwh",
               "hvac_energy_kwh", "network_energy_kwh", "sla_not_met_rate", "completion_rate")
    fields = ("release_id", "job_name", "destination_dc", "dispatched_utc", "start_utc",
              "scheduled_finish_utc", "terminal_state", "active_defer_minutes", "network_carbon_kg")
    comparisons = {}
    for new, base in (("D", "F"), ("D", "L"), ("N", "F"), ("D", "N")):
        if new not in summaries or base not in summaries:
            continue
        original = pd.read_csv(output_dir / f"{base}_tasks.csv", usecols=list(fields))
        changed = pd.read_csv(output_dir / f"{new}_tasks.csv", usecols=list(fields))
        paired = original.merge(changed, on=["release_id", "job_name"], suffixes=("_baseline", "_comparison"),
                                validate="one_to_one")
        if len(paired) != len(original) or len(paired) != len(changed):
            raise ValueError(f"Unpaired tasks in {new}/{base}")
        changes = {}
        for field in ("destination_dc", "dispatched_utc", "terminal_state"):
            old, current = paired[f"{field}_baseline"], paired[f"{field}_comparison"]
            changes[f"{field}_changed"] = (old != current) & ~(old.isna() & current.isna())
        paired = paired.assign(**changes)
        route_changed = changes["destination_dc_changed"] | changes["dispatched_utc_changed"]
        paired.loc[route_changed | changes["terminal_state_changed"]].to_csv(
            output_dir / f"{new}_vs_{base}_changed_tasks.csv", index=False
        )
        start, end = (summaries[g]["at_settlement_end"] for g in (base, new))
        comparisons[f"{new}_vs_{base}"] = {
            "tasks_with_changed_site_or_dispatch": int(route_changed.sum()),
            **{f"tasks_with_{key}": int(mask.sum()) for key, mask in changes.items()},
            "actual_settlement_deltas": {
                key: end[key] - start[key] if start[key] is not None and end[key] is not None else None
                for key in metrics
            },
        }
    return comparisons


def weather_error_grid(start, end, locations, elapsed_truth_limit, target):
    from schedulers.weather_forecaster import WeatherForecaster

    data_dir = REPO_ROOT / "data"
    # This joins archived truth after simulation, independently from policies.
    actual_dry = {}
    for site, location in locations.items():
        archive = json.loads((data_dir / "weather" / location / f"{start.year}.json").read_text(encoding="utf-8"))
        offset = pd.Timedelta(seconds=archive["utc_offset_seconds"])
        raw_time = pd.to_datetime(archive["hourly"]["time"], utc=True) - offset
        actual_dry[site] = dict(zip(raw_time, archive["hourly"]["temperature_2m"], strict=True))
    rows = []
    tick = pd.Timedelta(minutes=15)
    with WeatherForecaster(data_dir, locations, start.year) as source:
        for now in pd.date_range(start, end, freq=tick, inclusive="left"):
            forecast = source.as_of(now)
            for site in locations:
                for lead in range(8):
                    target_time = now + lead * tick
                    if target_time >= elapsed_truth_limit:
                        break
                    observed = actual_dry[site].get(target_time.floor("h"))
                    if observed is None or not math.isfinite(observed):
                        continue
                    dry, wet = forecast.conditions(site, lead)
                    actual_dry_c = min(45.0, max(0.0, observed))
                    actual_wet_c = min(45.0, max(0.0, 0.9 * observed))
                    rows.append({
                        "site": locations[site],
                        "decision_utc": now,
                        "target_utc": target_time,
                        "lead_ticks": lead,
                        "predicted_dry_c": dry,
                        "actual_hourly_dry_c": actual_dry_c,
                        "predicted_wet_c": wet,
                        "actual_hourly_wet_c": actual_wet_c,
                        "dry_error_c": dry - actual_dry_c,
                        "wet_error_c": wet - actual_wet_c,
                    })
    errors = pd.DataFrame(rows)
    errors.to_csv(target, index=False)

    def stats(values):
        return {
            "count": len(values),
            "mean_bias_c": float(values.mean()),
            "mae_c": float(values.abs().mean()),
            "rmse_c": float((values.pow(2).mean()) ** 0.5),
        }

    def scores(table):
        return {quantity: stats(table[f"{quantity}_error_c"]) for quantity in ("dry", "wet")}

    return {
        "reference": "observed UTC hourly archive after platform clipping; wet-bulb is the original proxy",
        "overall": scores(errors),
        "by_lead": {str(int(lead)): scores(part) for lead, part in errors.groupby("lead_ticks")},
        "by_site": {site: scores(part) for site, part in errors.groupby("site")},
    }


def main():
    from schedulers.dynamic_energy_model import DynamicEnergyModel
    from schedulers.dynamic_rolling_scheduler import DynamicRollingScheduler, FacilityLinear
    from schedulers.fixed_energy_model import FixedEnergyModel
    from schedulers.rolling_scheduler import RollingScheduler
    from schedulers.weather_forecaster import WeatherForecaster
    from scripts.run_phase2_rolling_ilp import evaluate_forecasts, run_group

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-steps", type=int, default=672)
    parser.add_argument("--tail-steps", type=int, default=96)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--groups", nargs="+", choices=tuple(GROUPS), default=list(GROUPS))
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/env/dynamic_milp_config.yaml")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/phase3/full")
    parser.add_argument("--phase2-reference", type=Path)
    parser.add_argument("--dynamic-calibration", type=Path)
    args = parser.parse_args()
    config_path, output_dir = args.config.resolve(), args.output_dir.resolve()
    phase2_path = args.phase2_reference.resolve() if args.phase2_reference else None
    supplied_calibration = args.dynamic_calibration.resolve() if args.dynamic_calibration else None
    if args.release_steps < 1 or args.tail_steps < 0 or not 0 < args.seed < 2**32:
        parser.error("Expected a positive release window, nonnegative tail, and seed in RNG range")
    if len(set(args.groups)) != len(args.groups):
        parser.error("Each group may be selected once")
    os.chdir(REPO_ROOT)
    settings = load_yaml(config_path)["dynamic_milp"]
    rolling = load_yaml(REPO_ROOT / settings["rolling_config_path"])["rolling_ilp"]
    sim_config = load_yaml("configs/env/sim_config.yaml")["simulation"]
    sites = load_yaml("configs/env/datacenters.yaml")["datacenters"]
    if sim_config["timestep_minutes"] != 15 or (rolling["horizon_steps"], rolling["history_days"]) != (8, 1):
        raise ValueError("Expected the original 15-minute cadence, 8-step dispatch window and 24-hour carbon forecast")
    start = pd.Timestamp(year=sim_config["year"], month=sim_config["month"], day=sim_config["init_day"],
                         hour=sim_config["init_hour"], tz="UTC")
    release_end = start + pd.Timedelta(minutes=15 * args.release_steps)
    end = release_end + pd.Timedelta(minutes=15 * args.tail_steps)
    solver = {key: rolling[key] for key in (
        "backend", "fallback_backend", "time_limit_s", "mip_rel_gap", "max_refinements", "carbon_tolerance_kg",
    )}
    fixed_file = REPO_ROOT / rolling["calibration_path"]
    fixed_sha = hashlib.sha256(fixed_file.read_bytes()).hexdigest()
    if fixed_sha != PHASE1_CALIBRATION:
        raise ValueError("The original Phase 1 fixed calibration fingerprint changed")
    fixed = FixedEnergyModel.load(fixed_file)
    uses_dynamic = any(g != "F" for g in args.groups)
    dynamic_path = supplied_calibration or REPO_ROOT / settings["dynamic_calibration_path"]
    dynamic_sha = hashlib.sha256(dynamic_path.read_bytes()).hexdigest() if uses_dynamic else None
    dynamic = DynamicEnergyModel.load(dynamic_path) if uses_dynamic else None
    locations = {site["dc_id"]: site["location"] for site in sites}
    metadata = {
        "start_utc": start.isoformat(),
        "release_end_utc": release_end.isoformat(),
        "settlement_end_utc": end.isoformat(),
        "minutes_per_step": 15,
        "release_steps": args.release_steps,
        "tail_steps": args.tail_steps,
        "seed": args.seed,
        "sla_multiplier": 1.5,
        "workload_scale": sim_config["workload_scale"],
        "horizon_steps": rolling["horizon_steps"],
        "history_days": rolling["history_days"],
        "solver_settings": solver,
        "calibration_sha256": fixed_sha,
        "dynamic_calibration_sha256": dynamic_sha,
        "sites": list(locations.values()),
    }
    canonical = (start, args.release_steps, args.tail_steps, args.seed, sim_config["workload_scale"]) == (
        pd.Timestamp("2023-08-01T05:00Z"), 672, 96, 123, 1,
    )
    reference_dir, reference_group = phase2_reference(metadata, phase2_path)
    if canonical and "F" in args.groups and reference_group is None:
        raise ValueError("The canonical experiment requires the full Phase 2 D replay for exact regression")
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    common_forecasts = None
    for group in args.groups:
        weather = WeatherForecaster(REPO_ROOT / "data", locations, start.year) if group in ("N", "D") else nullcontext()
        with weather as source:
            if group == "F":
                controller = RollingScheduler(fixed, **solver)
            elif group == "L":
                controller = RollingScheduler(FacilityLinear(dynamic, sites), **solver)
            else:
                def weather_at(ns):
                    return source.as_of(pd.Timestamp(ns, tz="UTC", unit="ns"))
                controller = DynamicRollingScheduler(fixed, dynamic, weather_at, group, **solver)
            print(f"Starting {group} {GROUPS[group]}", flush=True)
            summary, steps, tasks, batches, attempts, plans, forecasts = run_group(
                "D", sim_config, sites, start, release_end, end, args.seed, controller,
                rolling["horizon_steps"], rolling["history_days"],
            )
        summary.update(group=group, strategy=GROUPS[group])
        summaries[group] = summary
        if common_forecasts is not None and common_forecasts != forecasts:
            raise ValueError("Core groups used different carbon predictions")
        common_forecasts = forecasts
        for name, rows in (
            ("steps", steps), ("tasks", tasks), ("optimizer_batches", batches),
            ("solver_attempts", attempts), ("plans", plans),
        ):
            pd.DataFrame(rows).to_csv(output_dir / f"{group}_{name}.csv", index=False)
        if group == "F" and reference_group is not None:
            metadata["phase2_regression"] = verify_fixed_regression(output_dir, reference_dir, summary, reference_group)

    fingerprints = {group["workload_sha256"] for group in summaries.values()}
    if len(fingerprints) != 1:
        raise ValueError("Core groups used different task inputs")
    if canonical and (fingerprints != {WORKLOAD_SHA} or any(
        group["at_settlement_end"]["released"] != 18802 for group in summaries.values()
    )):
        raise ValueError("The canonical task workload must match all 18,802 Phase 2 jobs")
    metadata["carbon_forecast_error"] = evaluate_forecasts(
        common_forecasts, locations, start.year, output_dir / "carbon_forecast_errors.csv"
    )
    holdout_end = start.normalize()
    metadata["weather_forecast_error"] = {
        "formal_release_window": weather_error_grid(
            start, release_end, locations, end, output_dir / "weather_forecast_errors.csv"
        ),
        "pretest_holdout": weather_error_grid(
            holdout_end - pd.Timedelta(days=settings["weather_holdout_days"]), holdout_end, locations, holdout_end,
            output_dir / "weather_holdout_errors.csv",
        ),
    }
    metadata["strategies"] = list(summaries.values())
    metadata["comparisons"] = compare_runs(output_dir, summaries)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary_path, flush=True)


if __name__ == "__main__":
    main()
