"""Checks for audit-only approximations, independent of workload files."""
import numpy as np
import pytest

from algorithms.cooling_mpc import solve_cooling
from scripts.cooling_audit_bound import benchmark, tangents
from scripts.cooling_audit_curves import lower_hull
from tests.test_cooling_v3 import controller, forecast, plant


def test_hull_and_chords():
    x = np.array([0.,1.,2.,3.])
    xx, yy = lower_hull(x, np.array([0.,3.,2.,5.]))
    np.testing.assert_array_equal(xx, [0.,2.,3.])
    np.testing.assert_array_equal(yy, [0.,2.,5.])


@pytest.mark.parametrize("wet", [-2., 4., 24., 32.])
def test_branch_bounds_include_physical_curve(plant, wet):
    eq = plant.equipment(np.full(16,wet))
    limit = plant.limit(eq)
    mat, rhs, _ = tangents(plant, eq, limit)
    y = np.zeros(16*10)
    for f in np.linspace(0,1,101):
        q = limit*f
        y[6:144:9] = q
        y[7:144:9] = plant.power(q,eq)[0]
        y[144:] = q*(1-eq[2])/eq[0] > plant.min_plr
        assert np.max(mat @ y - rhs) < 1e-7


@pytest.mark.parametrize("wet,price", [(24.,.15), (24.,-1.), (-2.,.12)])
def test_optional_split_does_not_mutate_default(plant, wet, price):
    mpc = controller(plant)
    fc = forecast(price,wet)
    args = (fc,22.,mpc.battery.energy_kwh)
    original = mpc.solve(*args)
    candidate = solve_cooling(mpc,*args,0.,None,power_model="split")
    if price <= 0 or wet < 0:
        assert candidate.objective_usd == pytest.approx(original.objective_usd)
    else:
        power = plant.power(candidate.cooling_kw[0],plant.equipment(wet))[0]
        assert abs(power - candidate.hvac_kw[0]) < .5
    np.testing.assert_allclose(original.shadow_price_trajectory, mpc.solve(*args).shadow_price_trajectory)


def test_reference_feasible_above_lower_bound(plant):
    out = benchmark(controller(plant),forecast())
    for k in ("affine","pwl10","split10"):
        assert out[k+"_gap_upper_pct"] >= -1e-6
