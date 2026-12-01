"""Calibrate the immediate scheduler from independent synthetic physical conditions."""

import argparse
import hashlib
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envs.sustaindc.sustaindc_env import DEFAULT_HVAC_SETPOINT
from utils.config_loader import load_yaml
from utils.make_envs import make_dc_env


FIT_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
FIT_DRY_BULB_C = (10.0, 20.0, 30.0)
HOLDOUT_FRACTIONS = (0.125, 0.375, 0.625, 0.875)
HOLDOUT_DRY_BULB_C = (15.0, 25.0, 35.0)
WET_BULB_OFFSET_C = -5.0


@dataclass(frozen=True)
class PhysicalSamples:
    allocated: np.ndarray
    it_kw: np.ndarray
    facility_kw: np.ndarray
    incremental_it_kw: np.ndarray
    incremental_facility_kw: np.ndarray


def _physical_powers(dc_env, cpu, gpu, memory):
    dc_env.update_workloads(cpu, memory, gpu)
    _, _, _, _, info = dc_env.step(DEFAULT_HVAC_SETPOINT)
    return info["dc_ITE_total_power_kW"], info["dc_total_power_kW"]


def _sample(dc_env, capacities, fractions, temperatures):
    allocated, it_kw, facility_kw, incremental_it, incremental_facility = [], [], [], [], []
    for dry_bulb in temperatures:
        dc_env.set_ambient_temp(dry_bulb, dry_bulb + WET_BULB_OFFSET_C)
        idle_it, idle_facility = _physical_powers(dc_env, 0.0, 0.0, 0.0)
        for cpu, gpu, memory in itertools.product(fractions, repeat=3):
            it, facility = _physical_powers(dc_env, cpu, gpu, memory)
            allocated.append(np.asarray((cpu, gpu, memory)) * capacities)
            it_kw.append(it)
            facility_kw.append(facility)
            incremental_it.append(it - idle_it)
            incremental_facility.append(facility - idle_facility)
    return PhysicalSamples(*(np.asarray(values) for values in (
        allocated, it_kw, facility_kw, incremental_it, incremental_facility,
    )))


def _power_errors(predicted, actual):
    error = predicted - actual
    rmse = float(np.sqrt(np.mean(error ** 2)))
    reference_rms = float(np.sqrt(np.mean(actual ** 2)))
    return {
        "mae_kw": float(np.mean(np.abs(error))),
        "rmse_kw": rmse,
        "mean_bias_kw": float(np.mean(error)),
        "normalized_rmse": rmse / reference_rms,
    }


def _calibrate_site(site):
    cores, gpus, memory = site["total_cores"], site["total_gpus"], site["total_mem"]
    capacities = np.asarray((cores, gpus, memory))
    config_path = REPO_ROOT / site["dc_config_file"]
    # Match the original cluster's nominal sizing input to the physical environment.
    nominal_capacity_mw = (6 * cores + 500 * gpus + 2.5 * memory) / 1e6
    dc_env, _ = make_dc_env(
        location=site["location"], dc_config_file=config_path, datacenter_capacity_mw=nominal_capacity_mw,
        use_ls_cpu_load=True, add_cpu_usage=False, total_cores=cores, total_gpus=gpus, dc_memory_GB=memory,
    )
    fit = _sample(dc_env, capacities, FIT_FRACTIONS, FIT_DRY_BULB_C)
    holdout = _sample(dc_env, capacities, HOLDOUT_FRACTIONS, HOLDOUT_DRY_BULB_C)
    coefficients, _ = nnls(fit.allocated, fit.incremental_it_kw)
    fixed_pue = float(fit.facility_kw.sum() / fit.it_kw.sum())
    estimated_holdout_it = holdout.allocated @ coefficients
    return {
        "site_id": site["dc_id"],
        "location": site["location"],
        "physical_config": site["dc_config_file"],
        "physical_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "capacities": {"cpu_cores": cores, "gpu": gpus, "memory_gb": memory},
        "it_coefficients_kw_per_unit": coefficients.tolist(),
        "fixed_pue": fixed_pue,
        "fit_sample_count": len(fit.allocated),
        "holdout_sample_count": len(holdout.allocated),
        "holdout_errors": {
            "incremental_it": _power_errors(estimated_holdout_it, holdout.incremental_it_kw),
            "incremental_facility": _power_errors(fixed_pue * estimated_holdout_it, holdout.incremental_facility_kw),
        },
    }


def calibrate_sites(sites):
    return {
        "schema_version": 1,
        "coefficient_units_order": ["kW/CPU core", "kW/GPU", "kW/GB memory"],
        "source": "Original configured dc_gymenv IT and facility output, synthetic conditions only",
        "fit_method": "Site-wise zero-intercept NNLS on IT power minus same-temperature idle IT power",
        "pue_method": "Sum of full facility power divided by sum of full IT power over fit conditions",
        "error_target": "Held-out IT and facility power increments relative to same-temperature idle",
        "normalized_rmse_denominator": "RMS of the corresponding held-out physical-model power increment",
        "reference_conditions": {
            "crac_setpoint_c": DEFAULT_HVAC_SETPOINT,
            "wet_bulb_offset_from_dry_c": WET_BULB_OFFSET_C,
            "load_design": "Cartesian product of fractions independently over CPU, GPU and memory",
            "idle_reference": "CPU, GPU and memory fractions all zero, at each sampled temperature",
            "fit": {"resource_fractions": FIT_FRACTIONS, "dry_bulb_c": FIT_DRY_BULB_C},
            "holdout": {"resource_fractions": HOLDOUT_FRACTIONS, "dry_bulb_c": HOLDOUT_DRY_BULB_C},
        },
        "sites": [_calibrate_site(site) for site in sites],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results/phase1/fixed_energy_calibration.json")
    args = parser.parse_args()
    sites = load_yaml(REPO_ROOT / "configs/env/datacenters.yaml")["datacenters"]
    result = calibrate_sites(sites)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
