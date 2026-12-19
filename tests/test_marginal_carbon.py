"""Independent checks of the LP derivative and paired evaluation."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from algorithms.cooling_mpc import solve_cooling
from algorithms.marginal_carbon import marginal_emissions
from scripts.carbon_diagnostic import TARGETS, rank_cases, replay
from tests.test_cooling_v3 import controller, forecast, plant


@pytest.mark.parametrize("wet", [-2., 25.])
def test_derivatives_metered_and_inventory(plant, wet):
    m = controller(plant)
    m.carbon_price = .30
    fc = forecast(wet=wet)
    fc.carbon_kg_per_kwh[:] = np.linspace(.18, .51, 16)
    fc.price_usd_per_kwh[:5] += .25
    state = plant.state.copy()
    energy = m.battery.energy_kwh
    base = m.solve(fc, 22., energy)
    rich = solve_cooling(m, fc, 22., energy, 0., None, compute_carbon=True)
    assert base.marginal_carbon_trajectory is None
    for name in ("grid_kw", "cooling_kw", "energy_kwh", "shadow_price_trajectory"):
        np.testing.assert_array_equal(getattr(rich, name), getattr(base, name))
    assert rich.marginal_carbon_trajectory is not None
    for j in (0, 4, 9, 15):
        dx = np.eye(16)[j]*.1
        plus = m.solve(fc, 22., energy, it_delta_kw=dx)
        minus = m.solve(fc, 22., energy, it_delta_kw=-dx)
        actual = (plus.grid_kw - minus.grid_kw) @ fc.carbon_kg_per_kwh / .2
        assert actual == pytest.approx(rich.marginal_carbon_trajectory[j], abs=1e-5)
    # Independently differentiate the *monetary* shadow price in alpha.
    eps = 1e-5
    m.carbon_price = .30 + eps
    hi = m.solve(fc, 22., energy).shadow_price_trajectory
    m.carbon_price = .30 - eps
    lo = m.solve(fc, 22., energy).shadow_price_trajectory
    np.testing.assert_allclose((hi-lo)/(2*eps), rich.net_carbon_trajectory, atol=1e-5)
    np.testing.assert_array_equal(state, plant.state)
    assert energy == m.battery.energy_kwh


def test_unidentified_basis_not_reported_as_zero():
    limits = SimpleNamespace(residual=np.ones(6), marginals=np.zeros(6))
    result = SimpleNamespace(ineqlin=SimpleNamespace(residual=np.ones(2), marginals=np.zeros(2)),
                             lower=limits, upper=limits)
    assert marginal_emissions(csr_matrix((4, 6)), csr_matrix((2, 6)), result,
                              [0], [.3], 1., [0., 0.], [.1], 1, .25, .95) == (None, None)


def test_replay_identical_pair(plant):
    m, fc = controller(plant), forecast()
    fc.carbon_kg_per_kwh[:] = .35
    row = np.r_[1, 22., 22., m.battery.energy_kwh, 0., 0., 0., fc.loads.ravel(),
                fc.price_usd_per_kwh, fc.carbon_kg_per_kwh, fc.ambient_c, fc.wet_bulb_c]
    tape = np.tile(row, (4, 1))
    ref = replay(m, tape, np.zeros(4))
    replay(m, tape, [5., 0., 0., 0.])
    np.testing.assert_array_equal(ref, replay(m, tape, np.zeros(4)))


def test_site_and_time_ranking_ties_and_missing():
    frame = pd.DataFrame(dict(window="train", step=8, uid=9, sample="uniform",
                             site=[1, 1, 2, 2], delay=[0, 1, 0, 1],
                             ci_kg=[1, 0, 1, 2], fixed_kg=1, shadow_usd=0,
                             marginal_kg=[1, 2, 0, 4], net_kg=np.nan))
    for field in TARGETS:
        frame[field+"_kg"] = [5, 8, 3, 1]
    out = rank_cases(frame)
    site = out.query("decision=='site' and target=='actual_16'").set_index("signal")
    assert site.loc["ci_kg", "regret_kg"] == 1.
    assert site.loc["marginal_kg", "regret_kg"] == 0.
    assert not site.loc["net_kg", "available"]
    with pytest.raises(ValueError, match="Unpaired"):
        rank_cases(frame.iloc[:-1])
