import json
from math import isfinite

import pytest


def test_fixed_energy_uses_site_coefficients_pue_and_discrete_duration(tmp_path):
    from schedulers.fixed_energy_model import FixedEnergyModel

    artifact = tmp_path / "calibration.json"
    artifact.write_text(json.dumps({"sites": [
        {"site_id": 1, "it_coefficients_kw_per_unit": [0.01, 0.2, 0.001], "fixed_pue": 1.5},
        {"site_id": 2, "it_coefficients_kw_per_unit": [0.02, 0.3, 0.002], "fixed_pue": 2.0},
    ]}), encoding="utf-8")
    model = FixedEnergyModel.load(artifact)
    assert model.compute_kwh(1, (20, 2, 100), 4) == pytest.approx(1.05)
    assert model.compute_kwh(2, (20, 2, 100), 3) == pytest.approx(1.8)
    assert model.compute_kwh(2, (0, 0, 0), 4) == 0
    with pytest.raises(KeyError):
        model.compute_kwh(3, (20, 2, 100), 4)


def test_fixed_energy_rejects_nonphysical_calibration(tmp_path):
    from schedulers.fixed_energy_model import FixedEnergyModel

    artifact = tmp_path / "calibration.json"
    artifact.write_text(json.dumps({"sites": [
        {"site_id": 1, "it_coefficients_kw_per_unit": [0.01, -0.2, 0.001], "fixed_pue": 1.5},
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="coefficients"):
        FixedEnergyModel.load(artifact)


def test_calibration_uses_real_site_physics_and_separate_reference_conditions():
    from scripts.calibrate_phase1_energy import calibrate_sites
    from utils.config_loader import load_yaml

    site = load_yaml("configs/env/datacenters.yaml")["datacenters"][0]
    result = calibrate_sites([site])
    fit = result["reference_conditions"]["fit"]
    holdout = result["reference_conditions"]["holdout"]
    assert set(fit["dry_bulb_c"]).isdisjoint(holdout["dry_bulb_c"])
    assert set(fit["resource_fractions"]).isdisjoint(holdout["resource_fractions"])

    row, = result["sites"]
    assert row["site_id"] == site["dc_id"]
    assert row["fit_sample_count"] == 375
    assert row["holdout_sample_count"] == 192
    assert 1 < row["fixed_pue"] < 5
    assert all(isfinite(value) and value > 0 for value in row["it_coefficients_kw_per_unit"])
    for errors in row["holdout_errors"].values():
        assert 0 < errors["mae_kw"] < errors["rmse_kw"]
