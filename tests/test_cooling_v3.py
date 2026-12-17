"""Regression tests for cooling_v3 independent of Gym and task data."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from algorithms.lower_convex_mpc import LowerConvexMPC, MPCForecast
from envs.sustaindc.continuous_battery import ContinuousBattery, ThermalModel
from envs.sustaindc.cooling_v3 import CoolingPlant, CoolingParameters
from utils.dc_config_reader import DC_Config


@pytest.fixture
def plant():
    return CoolingPlant(DC_Config("configs/dcs/dc_config.json", 50000, 1000, 80000))


def controller(plant):
    gym = SimpleNamespace(cooling=plant, physics_mode="cooling_v3", _it_rated_w=1000*plant.rated)
    return LowerConvexMPC(gym, ContinuousBattery(plant.rated), ThermalModel())


def forecast(price=0.1, wet=24.0):
    loads = np.repeat(np.linspace(0.42, 0.83, 16)[:, None], 3, axis=1)
    return MPCForecast(loads, price + np.arange(16)*0.003,
                       np.zeros(16), np.full(16, 29.), np.full(16, wet), 22.)


def test_first_law_against_independent_integration(plant):
    plant.state[:] = [23, 26]
    initial = plant.state.copy()
    info = plant.step([.6, .5, .7], 31, 25, 22, 400)
    it = info['dc_ITE_total_power_kW']
    def ode(t, state):
        air, mass, _ = state
        transfer = plant.us * (mass - air)
        wall = plant.ua * (31 - air)
        return [(transfer + wall + plant.crah_kw - 400)/plant.cap[0],
                (it - transfer)/plant.cap[1], wall]
    ref = solve_ivp(ode, [0, .25], [*initial, 0.], rtol=1e-11, atol=1e-12).y[:, -1]
    np.testing.assert_allclose(plant.state, ref[:2], atol=1e-8, rtol=0)
    assert plant.cap @ (plant.state - initial) == pytest.approx(
        (it + plant.crah_kw - 400)*.25 + ref[2], abs=1e-8)
    assert info['dc_total_power_kW'] == pytest.approx(
        it + info['dc_HVAC_total_power_kW'] + info['dc_power_loss_kW'])
    assert info['dc_reject_kWth'] == pytest.approx(400 + info['dc_Compressor_total_power_kW'])


def test_capacity_cycling_economizer_and_reset(plant):
    assert plant.cfg.total_servers == 782
    assert plant.equipment(0)[2] == 1
    assert 0 < plant.equipment(4)[2] < 1
    assert plant.power(200, plant.equipment(0))[1] == 0
    eq = plant.equipment(26.44)
    assert eq[2] == 0
    assert eq[0]/plant.nominal == pytest.approx(1, abs=.03)
    assert plant.power(0., eq)[1] == 0
    assert plant.power(.04*eq[0], eq)[1] == pytest.approx(plant.power(.08*eq[0], eq)[1]/2)
    with pytest.raises(ValueError):
        plant.equipment(33)
    info = plant.step([1, 1, 1], 38, 32, 21, 1e9)
    assert info['dc_cooling_kWth'] == info['dc_cooling_limit_kWth']
    plant.reset()
    np.testing.assert_array_equal(plant.state, [22., 22.])
    info = plant.step([.5, .2, .8], 19, 12, 23)
    assert info['dc_zone_temperature_c'] == pytest.approx(23)


@pytest.mark.parametrize("price,wet", [(0.12, 24), (-1., 24), (0., 0), (.1, 6)])
def test_rollout_with_price_and_weather_changes(plant, price, wet):
    mpc = controller(plant)
    fc = forecast(price, wet)
    sol = mpc.solve(fc, 22., mpc.battery.energy_kwh)
    assert np.max(np.minimum(sol.charge_kw, sol.discharge_kw)) < 1e-7
    assert np.all(np.isfinite(sol.shadow_price_trajectory))
    assert np.min(sol.grid_kw) >= -1e-8
    assert np.max(sol.cooling_kw - plant.limit(plant.equipment(fc.wet_bulb_c))) < 1e-7
    assert np.max(sol.thermal_slack_c) < 1e-7
    info = plant.step(fc.loads[0], 29, wet, sol.zone_c[0], sol.cooling_kw[0])
    assert info['dc_zone_temperature_c'] == pytest.approx(sol.zone_c[0])
    assert info['dc_server_mass_c'] == pytest.approx(sol.server_mass_c[0])
    assert info['dc_min_inlet_c'] >= 18.5 - 1e-7
    assert info['dc_max_inlet_c'] <= 25.5 + 1e-7
    if price < 0:
        assert np.max(sol.hvac_kw) < plant.nominal


def test_shadow_all_intervals(plant):
    mpc, fc = controller(plant), forecast()
    args = fc, 22., mpc.battery.energy_kwh
    base = mpc.solve(*args)
    for unit, price in zip(np.eye(16), base.shadow_price_trajectory):
        bumped = mpc.solve(*args, it_delta_kw=unit*.001)
        fd = (bumped.objective_usd - base.objective_usd)/(.001*plant.dt)
        assert fd == pytest.approx(price, abs=1e-6)


@pytest.mark.parametrize("capacity", [.02, .04, .08])
def test_minute_guards_in_future_intervals(plant, capacity):
    plant = CoolingPlant(plant.cfg, CoolingParameters(heat_capacity_per_kw=capacity))
    mpc, fc = controller(plant), forecast()
    fc.loads[::2] = .95
    fc.loads[1::2] = .10
    fc.price_usd_per_kwh[::2] = .5
    sol = mpc.solve(fc, 22., mpc.battery.energy_kwh)
    state = plant.state.copy()
    for t, loads in enumerate(fc.loads):
        if t == 0:
            it = plant.it_kw(loads, state[0])
        else:
            it = np.interp(state[0], [18, 26], [plant.it_kw(loads, 18), plant.it_kw(loads, 26)])
        zoh = np.r_[state, it, sol.cooling_kw[t] - plant.crah_kw, fc.ambient_c[t]]
        minutes = plant.minute_air @ zoh
        assert minutes.min() >= 18.5 - sol.thermal_slack_c[t] - 1e-7
        assert minutes.max() <= 25.5 + sol.thermal_slack_c[t] + 1e-7
        state = plant.transition @ zoh
        np.testing.assert_allclose(state, [sol.zone_c[t], sol.server_mass_c[t]], atol=1e-7)


def test_undersizing_exposes_infeasibility(plant):
    plant = CoolingPlant(plant.cfg, CoolingParameters(capacity_ratio=.1))
    mpc = controller(plant)
    sol = mpc.solve(forecast(), 22., mpc.battery.energy_kwh)
    assert sol.thermal_slack_c.max() > 0
    assert sol.zone_c.max() > 27
