"""Validate Phase 3 power approximations before the August dispatch experiments."""

import argparse
import hashlib
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schedulers.dynamic_energy_model import DynamicEnergyModel
from schedulers.fixed_energy_model import FixedEnergyModel
from schedulers.physical_energy_model import PhysicalEnergyModel, Power
from scripts.calibrate_phase3_energy import (
    FIT_DRY_BULB_C, FIT_FRACTIONS, HOLDOUT_DRY_BULB_C, HOLDOUT_FRACTIONS,
    SITE_PAIRS, VALID_PERIOD, VALID_SEED, paired_conditions, weather_reference,
)
from utils.config_loader import load_yaml
from utils.transmission_cost_loader import calculate_transmission_usage


MODES = ("F", "L", "N", "D")
POWER_FIELDS = ("it_kw", "hvac_kw", "total_kw")


def _subtract(a, b):
    return Power(a.it_kw - b.it_kw, a.hvac_kw - b.hvac_kw, a.total_kw - b.total_kw)


def _fixed_power(fixed, site_id, cap, pue, load, idle_it=0.0):
    demand = tuple(allocated * limit for allocated, limit in zip(load, cap, strict=True))
    it_kw = fixed.compute_kwh(site_id, demand, 1) * 4 / pue + idle_it
    return Power(it_kw, it_kw * (pue - 1), pue * it_kw)


def _predict_pair(fixed, model, site, before, after, dry):
    site_id = site["dc_id"]
    d = model.sites[site_id]
    capacities = site["total_cores"], site["total_gpus"], site["total_mem"]
    diff = tuple(a - b for a, b in zip(after, before, strict=True))
    predictions = {mode: d.delta(before, after, dry, mode) for mode in ("L", "N", "D")}
    predictions["F"] = _fixed_power(fixed, site_id, capacities, d.fixed_pue, diff)
    return predictions


def _metrics(rows, modes=MODES):
    actual = np.asarray([[getattr(row[0], field) for field in POWER_FIELDS] for row in rows])
    reference_rms = np.sqrt(np.mean(actual ** 2, axis=0))
    report = {}
    for mode in modes:
        values = np.asarray([[getattr(row[1][mode], field) for field in POWER_FIELDS] for row in rows])
        error = values - actual
        mae, rmse, bias = np.mean(np.abs(error), axis=0), np.sqrt(np.mean(error ** 2, axis=0)), np.mean(error, axis=0)
        report[mode] = {
            field: {
                "mae_kw": float(mae[i]), "rmse_kw": float(rmse[i]), "mean_signed_bias_kw": float(bias[i]),
                "nrmse": float(rmse[i] / reference_rms[i]) if reference_rms[i] > 0 else None,
            }
            for i, field in enumerate(POWER_FIELDS)
        }
    return {"count": len(rows), "models": report}


def _legacy_sites(physical, fixed, model, sites, fractions, temperatures):
    result = {}
    for site in sites:
        site_id = site["dc_id"]
        absolute, paired = [], []
        cap = site["total_cores"], site["total_gpus"], site["total_mem"]
        parameters = model.sites[site_id]
        zero = (0.0, 0.0, 0.0)
        for dry in temperatures:
            wet = dry - 5
            baseline = physical.power(site_id, *zero, dry, wet)
            for load in itertools.product(fractions, repeat=3):
                target = physical.power(site_id, *load, dry, wet)
                absolute_estimates = {mode: parameters.power(load, dry, mode) for mode in ("L", "N", "D")}
                absolute_estimates["F"] = _fixed_power(fixed, site_id, cap, parameters.fixed_pue, load, baseline.it_kw)
                absolute.append((target, absolute_estimates))
                increments = _predict_pair(fixed, model, site, zero, load, dry)
                exact_it = target.it_kw - baseline.it_kw
                increments["exact_it_fixed_pue"] = Power(exact_it, exact_it * (parameters.fixed_pue - 1),
                                                        exact_it * parameters.fixed_pue)
                paired.append((_subtract(target, baseline), increments))
        result[site["location"]] = {
            "absolute": _metrics(absolute), "idle_increment": _metrics(paired, (*MODES, "exact_it_fixed_pue")),
        }
    return result


def _independent_pairs(physical, fixed, model, sites):
    by_site, by_band, by_temperature, all_rows = {}, {}, {}, []
    absolute_sites, all_absolute = {}, []
    negative_examples = []
    for site in sites:
        site_id = site["dc_id"]
        location = site["location"]
        cap = site["total_cores"], site["total_gpus"], site["total_mem"]
        parameter = model.sites[site_id]
        weather = weather_reference(location, VALID_PERIOD)
        for band, before, after, dry, wet in paired_conditions(weather, SITE_PAIRS, VALID_SEED + site_id):
            base = physical.power(site_id, *before, dry, wet)
            target = physical.power(site_id, *after, dry, wet)
            row = (_subtract(target, base), _predict_pair(fixed, model, site, before, after, dry))
            if row[0].total_kw < -1e-8:
                negative_examples.append({
                    "site": location, "load_band": band, "dry_c": dry, "wet_c": wet,
                    "before": [float(value) for value in before], "after": [float(value) for value in after],
                    "changed_axes": "+".join(axis for axis, old, new in zip(
                        ("cpu", "gpu", "memory"), before, after, strict=True,
                    ) if new > old),
                    "physical_delta_kw": {field: getattr(row[0], field) for field in POWER_FIELDS},
                })
            by_site.setdefault(location, []).append(row)
            by_band.setdefault(band, []).append(row)
            bucket = "<10" if dry < 10 else "10–<20" if dry < 20 else "20–<30" if dry < 30 else ">=30"
            by_temperature.setdefault(bucket, []).append(row)
            all_rows.append(row)
            absolute = {mode: parameter.power(after, dry, mode) for mode in ("L", "N", "D")}
            absolute["F"] = _fixed_power(fixed, site_id, cap, parameter.fixed_pue, after, parameter.it_base_kw)
            absolute_sites.setdefault(location, []).append((target, absolute))
            all_absolute.append((target, absolute))
    return {
        "all_paired_increments": _metrics(all_rows),
        "all_absolute": _metrics(all_absolute),
        "paired_by_site": {name: _metrics(rows) for name, rows in by_site.items()},
        "absolute_by_site": {name: _metrics(rows) for name, rows in absolute_sites.items()},
        "paired_by_background_band": {name: _metrics(rows) for name, rows in by_band.items()},
        "paired_by_dry_bulb_c": {name: _metrics(rows) for name, rows in by_temperature.items()},
        "negative_facility_increments": {
            "physical": len(negative_examples),
            **{mode: int(sum(values[mode].total_kw < -1e-8 for _, values in all_rows)) for mode in MODES},
        },
        "negative_physical_increments_by_changed_axes": dict(Counter(row["changed_axes"] for row in negative_examples)),
        "most_negative_physical_increments": sorted(
            negative_examples, key=lambda row: row["physical_delta_kw"]["total_kw"],
        )[:5],
    }


def _ranking(physical, fixed, model, sites):
    weather = {
        s["location"]: weather_reference(s["location"], VALID_PERIOD) for s in sites
    }
    carbon = {}
    for loc in weather:
        csv = REPO_ROOT / f"data/carbon_intensity/{loc}/2023/{loc}_2023_hourly.csv"
        frame = pd.read_csv(csv)
        frame.index = pd.to_datetime(frame["Datetime (UTC)"], utc=True)
        carbon[loc] = frame.loc[weather[loc].index, "Carbon Intensity gCO₂eq/kWh (direct)"]
    hours = next(iter(weather.values())).index
    rng = np.random.default_rng(VALID_SEED + 1000)
    results = {mode: [] for mode in MODES}
    for i, now in enumerate(rng.choice(hours, size=300, replace=False)):
        # Common allocated resource demand and data volume across the five site alternatives.
        demand = rng.uniform((40, 1, 40), (1800, 22, 1500))
        origin = sites[i % len(sites)]["location"]
        volume = float(rng.uniform(0.2, 40.0))
        actual, estimated = [], {mode: [] for mode in MODES}
        for s in sites:
            site_id, loc = s["dc_id"], s["location"]
            cap = s["total_cores"], s["total_gpus"], s["total_mem"]
            dry = float(weather[loc][now])
            base = tuple(rng.uniform(0.02, 0.76, 3))
            after = tuple(a + b for a, b in zip(base, demand / cap, strict=True))
            network_kg = 0.0 if loc == origin else calculate_transmission_usage(volume, 0.0, float(carbon[origin][now]))[2]
            kg_per_kw = float(carbon[loc][now]) * 0.25 / 1000
            truth = physical.delta(site_id, base, after, dry, dry * 0.9)
            projections = _predict_pair(fixed, model, s, base, after, dry)
            actual.append(truth.total_kw * kg_per_kw + network_kg)
            for mode in MODES:
                estimated[mode].append(projections[mode].total_kw * kg_per_kw + network_kg)
        best = int(np.argmin(actual))
        for mode, values in estimated.items():
            chosen = int(np.argmin(values))
            agreement = np.mean([
                np.sign(actual[a] - actual[b]) == np.sign(values[a] - values[b])
                for a, b in itertools.combinations(range(len(sites)), 2)
            ])
            results[mode].append((float(chosen == best), float(agreement), actual[chosen] - actual[best],
                                  float(np.mean(np.abs(np.asarray(values) - actual)))))
    descriptions = ("best_site_agreement", "pairwise_ranking_agreement", "chosen_site_regret_kg", "candidate_mae_kg")
    return {mode: dict(zip(descriptions, np.mean(values, axis=0).tolist(), strict=True))
            for mode, values in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, default=REPO_ROOT / "results/phase1/fixed_energy_calibration.json")
    parser.add_argument("--calibration", type=Path, default=REPO_ROOT / "results/phase3/dynamic_calibration.json")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results/phase3/energy_validation.json")
    args = parser.parse_args()
    sites = load_yaml(REPO_ROOT / "configs/env/datacenters.yaml")["datacenters"]
    physical = PhysicalEnergyModel(sites)
    fixed, model = FixedEnergyModel.load(args.fixed), DynamicEnergyModel.load(args.calibration)
    fixed_sha256 = hashlib.sha256(args.fixed.read_bytes()).hexdigest()
    frozen = args.calibration.read_bytes()
    if json.loads(frozen)["phase1_calibration_sha256"] != fixed_sha256:
        raise ValueError("The Phase 1 reference does not match the frozen Phase 3 calibration")
    output = {
        "phase1_calibration_sha256": fixed_sha256,
        "dynamic_calibration_sha256": hashlib.sha256(frozen).hexdigest(),
        "paired_holdout_utc": VALID_PERIOD,
        "normalized_rmse_denominator": "RMS of the corresponding physical absolute or incremental target",
        "phase1_fit_reference": _legacy_sites(physical, fixed, model, sites, FIT_FRACTIONS, FIT_DRY_BULB_C),
        "phase1_holdout_reference": _legacy_sites(physical, fixed, model, sites, HOLDOUT_FRACTIONS, HOLDOUT_DRY_BULB_C),
        "paired_holdout": _independent_pairs(physical, fixed, model, sites),
        "ranked_holdout": {"count": 300, "metrics": _ranking(physical, fixed, model, sites)},
    }
    increase = output["paired_holdout"]["all_paired_increments"]["models"]
    output["dynamic_improves_increment_gate"] = all(
        increase["D"]["total_kw"][measure] < increase[mode]["total_kw"][measure]
        for mode in ("F", "L", "N") for measure in ("mae_kw", "rmse_kw")
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output.resolve())
    if not output["dynamic_improves_increment_gate"]:
        raise SystemExit("Dynamic facility power did not improve independent paired MAE and RMSE over all references")


if __name__ == "__main__":
    main()
