import random

import numpy as np
import pandas as pd
import pytest

from scripts.run_phase0_baselines import build_env
from utils.config_loader import load_yaml


@pytest.fixture(scope="module")
def sites():
    return load_yaml("configs/env/datacenters.yaml")["datacenters"]


@pytest.fixture(scope="module")
def physical(sites):
    from schedulers.physical_energy_model import PhysicalEnergyModel

    return PhysicalEnergyModel(sites)


def test_physical_power_matches_real_simulator_at_identical_states(physical, sites):
    sim_config = load_yaml("configs/env/sim_config.yaml")["simulation"]
    start = pd.Timestamp("2023-08-01T05:00:00Z")
    end = start + pd.Timedelta(minutes=45)
    sim = build_env("local_only", sim_config, sites, start, end, end, 1.5)
    sim.reset(seed=123)
    cluster = sim.cluster_manager
    for _ in range(3):
        wet_bulb = {
            name: dc.weather_manager.get_current_state()[2]
            for name, dc in cluster.datacenters.items()
        }
        _, _, _, _, info = sim.step([])
        for name, report in info["datacenter_infos"].items():
            dc = cluster.datacenters[name]
            equipment = report["agent_dc"]
            utilization = report["__common__"]
            prediction = physical.power(
                dc.dc_id,
                utilization["cpu_util_percent"] / 100,
                utilization["gpu_util_percent"] / 100,
                utilization["mem_util_percent"] / 100,
                equipment["dc_exterior_ambient_temp"],
                wet_bulb[name],
                equipment["dc_crac_setpoint"],
            )
            assert prediction.it_kw == pytest.approx(equipment["dc_ITE_total_power_kW"], abs=1e-10)
            assert prediction.hvac_kw == pytest.approx(equipment["dc_HVAC_total_power_kW"], abs=1e-10)
            assert prediction.total_kw == pytest.approx(equipment["dc_total_power_kW"], abs=1e-10)


def test_delta_preserves_direction_and_depends_on_nonzero_background(physical):
    from schedulers.physical_energy_model import Power

    idle = (0.0, 0.0, 0.0)
    busy = (0.45, 0.5, 0.45)
    small = (0.03, 0.02, 0.04)
    new_busy = tuple(a + b for a, b in zip(busy, small, strict=True))
    assert physical.delta(1, busy, busy, 22, 15) == Power(0, 0, 0)
    idle_change = physical.delta(1, idle, small, 22, 15)
    busy_change = physical.delta(1, busy, new_busy, 22, 15)
    reversal = physical.delta(1, new_busy, busy, 22, 15)
    assert busy_change.total_kw != pytest.approx(idle_change.total_kw)
    assert busy_change.total_kw == pytest.approx(busy_change.it_kw + busy_change.hvac_kw)
    assert reversal == Power(-busy_change.it_kw, -busy_change.hvac_kw, -busy_change.total_kw)


def test_repeatable_power_is_independent_of_previous_samples_and_random_state(physical):
    python_state = random.getstate()
    numpy_name, numpy_keys, *numpy_state = np.random.get_state()
    first = physical.power(1, 0.15, 0.2, 0.1, 15, 10)
    hotter = physical.power(1, 0.15, 0.2, 0.1, 32, 19)
    physical.power(1, 0.7, 0.8, 0.65, 27, 18)
    assert physical.power(1, 0.15, 0.2, 0.1, 15, 10) == first
    assert physical.power(1, 0.15, 0.2, 0.1, 15, 13) == first
    assert hotter.it_kw == first.it_kw
    assert hotter.hvac_kw != pytest.approx(first.hvac_kw)

    name, keys, *state = np.random.get_state()
    assert random.getstate() == python_state
    assert (name, state) == (numpy_name, numpy_state)
    np.testing.assert_array_equal(keys, numpy_keys)


def test_analytical_heat_projection_matches_physical_heat_load(physical):
    from schedulers.dynamic_energy_model import HeatLoad

    heat = HeatLoad(**physical.thermal_parameters(1)["heat_load"])
    equipment = physical._site_models[1]
    for util in ((0.0, 0.0, 0.0), (0.15, 0.4, 0.16), (0.45, 0.2, 0.7), (0.8, 0.9, 0.65)):
        value = physical.power(1, *util, 29, 20)
        heat_kw, it_gradient, flow_gradient = heat.value_and_gradient(value.it_kw, sum(util) / 3)
        assert heat_kw == pytest.approx(equipment.CRAC_Cooling_load / 1000, abs=1e-9)
        assert it_gradient > 0
        assert flow_gradient < 0
