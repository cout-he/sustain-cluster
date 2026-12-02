"""Freeze Phase 3 physical approximations using synthetic loads and pre-August weather."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schedulers.dynamic_energy_model import HeatLoad
from schedulers.physical_energy_model import PhysicalEnergyModel
from scripts.calibrate_phase1_energy import FIT_DRY_BULB_C, FIT_FRACTIONS, HOLDOUT_DRY_BULB_C, HOLDOUT_FRACTIONS
from utils.config_loader import load_yaml


FIT_PERIOD = ("2023-01-01T00:00:00Z", "2023-07-01T00:00:00Z")
VALID_PERIOD = ("2023-07-01T00:00:00Z", "2023-08-01T00:00:00Z")
FIT_SEED = 6930
VALID_SEED = 7291
SITE_PAIRS = 600
SETPOINT = 22.0
IT_KNOTS = (0.0, 0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.875, 1.0)
HEAT_GRID = (0.0, 0.008, 0.02, 0.04, 0.065, 0.09, 0.12, 0.155, 0.20, 0.25, 0.31, 0.38, 0.46,
             0.55, 0.65, 0.76, 0.88, 1.0)
LOAD_SECTIONS = (("low", 0.02, 0.13), ("medium", 0.15, 0.49), ("high", 0.52, 0.84))


def weather_reference(location, period):
    """Load original local hourly dry bulb converted to UTC for offline sampling."""
    raw = json.loads((REPO_ROOT / f"data/weather/{location}/2023.json").read_text(encoding="utf-8"))
    offset = pd.Timedelta(seconds=raw["utc_offset_seconds"])
    utc_hours = pd.to_datetime(raw["hourly"]["time"], utc=True) - offset
    dry = np.asarray(raw["hourly"]["temperature_2m"], dtype=float)
    start, end = map(pd.Timestamp, period)
    mask = (utc_hours >= start) & (utc_hours < end) & np.isfinite(dry)
    return pd.Series(dry[mask], index=utc_hours[mask])


def paired_conditions(weather, count, seed):
    """Generate split-specific load pairs including small, mixed positive perturbations."""
    rng = np.random.default_rng(seed)
    temperatures = rng.choice(weather.to_numpy(), size=count, replace=True)
    for i, dry in enumerate(temperatures):
        band, lo, hi = LOAD_SECTIONS[i % len(LOAD_SECTIONS)]
        before = rng.uniform(lo, hi, 3)
        change = rng.uniform(0.001, 0.085 if i % 5 != 0 else 0.16, 3)
        if i % 4 == 0:
            change[np.arange(3) != (i // 4) % 3] = 0.0
        after = np.minimum(before + change, 1.0)
        yield band, tuple(before), tuple(after), float(dry), float(dry) * 0.9


def _it_curves(model, site_id):
    idle_kw = model.power(site_id, 0.0, 0.0, 0.0, 20.0, 18.0, SETPOINT).it_kw
    curves = []
    for dimension in range(3):
        values = []
        for fraction in IT_KNOTS:
            load = tuple(fraction if d == dimension else 0.0 for d in range(3))
            values.append(model.power(site_id, *load, 20.0, 18.0, SETPOINT).it_kw - idle_kw)
        if np.max(np.abs(np.asarray(values) - values[-1] * np.asarray(IT_KNOTS))) <= 1e-8:
            curves.append(((0.0, 1.0), (values[0], values[-1])))
        else:
            curves.append((IT_KNOTS, tuple(values)))
    return idle_kw, curves


def _calibrate_site(model, site, fixed_pue):
    site_id = site["dc_id"]
    weather = weather_reference(site["location"], FIT_PERIOD)
    increments, targets = [], []
    for _, before, after, dry, wet in paired_conditions(weather, SITE_PAIRS, FIT_SEED + site_id):
        measured = model.delta(site_id, before, after, dry, wet, SETPOINT)
        increments.append(np.asarray(after) - before)
        targets.append((measured.total_kw, measured.it_kw))
    slopes, _, _, _ = np.linalg.lstsq(increments, targets, rcond=None)
    it_idle, it_curves = _it_curves(model, site_id)
    thermal = model.thermal_parameters(site_id, SETPOINT)
    it_peak = it_idle + sum(kw[-1] for _, kw in it_curves)
    heat_bounds = HeatLoad(**thermal["heat_load"]).tangent_domain(it_idle, it_peak)
    heat_floor, nominal_peak, heat_ceil = heat_bounds
    return {
        "site_id": site_id,
        "location": site["location"],
        "fixed_pue": fixed_pue,
        "it_base_kw": it_idle,
        "it_curves": it_curves,
        "linear_slopes_kw": slopes[:, 0].tolist(),
        "linear_it_slopes_kw": slopes[:, 1].tolist(),
        "thermal": thermal,
        "hvac_heat_knots_kw": [heat_floor, *(nominal_peak * fraction for fraction in HEAT_GRID), heat_ceil],
        "fit_dry_bulb_range_c": [float(weather.min()), float(weather.max())],
        "fit_pair_count": SITE_PAIRS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, default=REPO_ROOT / "results/phase1/fixed_energy_calibration.json")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results/phase3/dynamic_calibration.json")
    args = parser.parse_args()
    sites = load_yaml(REPO_ROOT / "configs/env/datacenters.yaml")["datacenters"]
    fixed_data = args.fixed.read_bytes()
    fixed_pue = {row["site_id"]: row["fixed_pue"] for row in json.loads(fixed_data)["sites"]}
    model = PhysicalEnergyModel(sites)
    artifact = {
        "schema_version": 1,
        "phase1_calibration_sha256": hashlib.sha256(fixed_data).hexdigest(),
        "paired_fit_utc": FIT_PERIOD,
        "paired_holdout_utc": VALID_PERIOD,
        "paired_fit_seed_offset": FIT_SEED,
        "load_sections": LOAD_SECTIONS,
        "setpoint_c": SETPOINT,
        "paired_wet_bulb": "0.9 * raw dry bulb, as in the running platform",
        "linear_units": "kW per whole normalized utilization fraction for (CPU, GPU, memory)",
        "phase1_reference_fit": {"fractions": FIT_FRACTIONS, "dry_c": FIT_DRY_BULB_C},
        "phase1_reference_holdout": {"fractions": HOLDOUT_FRACTIONS, "dry_c": HOLDOUT_DRY_BULB_C},
        "sites": [_calibrate_site(model, site, fixed_pue[site["dc_id"]]) for site in sites],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
