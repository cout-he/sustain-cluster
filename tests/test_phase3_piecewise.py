import pytest
from types import SimpleNamespace

from schedulers import dynamic_rolling_scheduler
from schedulers.dynamic_rolling_scheduler import DynamicRollingScheduler, evaluate_joint_plan
from schedulers.mixed_milp_solver import MixedResult, solve_mixed
from schedulers.piecewise_energy_model import Affine, PiecewiseProgram
from schedulers.resource_calendar import Window, simulate_site
from schedulers.rolling_candidate_builder import RollingCandidate
from schedulers.state_snapshot import STEP_NS, Job, Site, Snapshot


@pytest.mark.parametrize("backend", ["highs", "gurobi"])
def test_piecewise_model_cannot_mix_nonadjacent_knots(backend):
    program = PiecewiseProgram(0, ())
    x = program.variable(0, 1)
    program.constrain(x, .5, .5)
    y = program.curve(x, (0, .5, 1), (0, 10, 0), 0, 1)
    result = solve_mixed(program.vector(y), program.rows, program.variables, n_choices=0,
                         backend=backend, time_limit_s=5, mip_rel_gap=0)
    if result.status == "unavailable" and backend == "gurobi":
        pytest.skip(result.reason)
    assert result.status == "optimal"
    assert result.objective + y.constant == pytest.approx(10)


def test_single_reachable_segment_adds_no_discrete_variables():
    program = PiecewiseProgram(1, ())
    utilization = Affine({0: .1}, .1)
    power = program.curve(utilization, (0, .25, 1), (0, 20, 100), .1, .2)
    assert len(program.variables) == 1
    assert power.constant == pytest.approx(8)
    assert power.terms[0] == pytest.approx(8)


class EnergyToy:
    fixed_pue = 3
    flow_weights = (1 / 3, 1 / 3, 1 / 3)

    def __init__(self, slope):
        self.slope = slope
        self.it_curves = (((0, 1), (0, slope)), ((0, 1), (0, 0)), ((0, 1), (0, 0)))

    def heat_proxy(self, background):
        heat = self.slope * background[0]
        return heat, heat, 1, 0

    def hvac_curve(self, dry):
        return (0, 10, 100), (0, 10, 190)

    def delta(self, before, after, dry, mode):
        base, later = self.slope * before[0], self.slope * after[0]
        hvac = lambda x: x if x <= 10 else 10 + (x - 10) * 2
        return SimpleNamespace(total_kw=((later - base) * 3 if mode == "N"
                                         else later - base + hvac(later) - hvac(base)))


class FixedToy:
    def compute_kwh(self, site_id, demand, occupied_steps):
        return occupied_steps


class WeatherToy:
    def conditions(self, site_id, tick):
        return (20, 18)


class ForecastToy:
    mode = "historical"

    def intensity(self, site_id, tick):
        return 1000 if tick < 8 else 2000


def toy_site(site_id, cpu=10, gpu=10, memory=10):
    capacity = (cpu, gpu, memory)
    return Site(site_id, str(site_id), capacity, capacity, (), (), ())


def toy_job(index, cpu, gpu, occupied=1):
    return Job(index, 1, (cpu, gpu, 1), occupied * STEP_NS, occupied * STEP_NS, 0)


def toy_scheduler(models, mode):
    return DynamicRollingScheduler(FixedToy(), SimpleNamespace(sites=models), lambda _now: WeatherToy(), mode,
                                   backend="highs", fallback_backend=None, time_limit_s=5, mip_rel_gap=0,
                                   max_refinements=1, carbon_tolerance_kg=1e-7, delay_fn=lambda *args: 0)


def test_dynamic_scheduler_optimizes_joint_it_hvac_and_gpu_capacity():
    state = Snapshot(0, "aws", (toy_site(1, gpu=1), toy_site(2)), (toy_job(0, 4, 1), toy_job(1, 4, 1)))
    decision = toy_scheduler({1: EnergyToy(20), 2: EnergyToy(30)}, "D").decide(state, ForecastToy(), 8)
    assert sorted(decision.actions) == [1, 2]
    assert decision.fallback_reason is None
    assert sum(decision.predicted_compute_carbon_kg) == pytest.approx(.25 * (16 + 26))


@pytest.mark.parametrize("capacity", (dict(cpu=5), dict(gpu=1), dict(memory=1)))
def test_dynamic_scheduler_applies_every_capacity_axis(capacity):
    state = Snapshot(0, "aws", (toy_site(1, **capacity), toy_site(2)), (toy_job(0, 4, 1), toy_job(1, 4, 1)))
    scheduler = toy_scheduler({1: EnergyToy(10), 2: EnergyToy(45)}, "D")
    decision = scheduler.decide(state, ForecastToy(), 8)
    assert sorted(decision.actions) == [1, 2]
    assert decision.fallback_reason is None


def test_site_interval_counts_aggregate_interaction_and_all_long_task_slots():
    state = Snapshot(0, "aws", (toy_site(1),), (toy_job(0, 4, 1, 12), toy_job(1, 4, 1, 12)))
    window = Window(0, 12, 12 * STEP_NS)
    candidates = tuple(RollingCandidate(i, 0, 0, window, 0, 0, 0) for i in range(2))
    compute = evaluate_joint_plan(state, candidates, (window, window), (simulate_site(state.sites[0], (), 0),),
                                  ForecastToy(), WeatherToy(), SimpleNamespace(sites={1: EnergyToy(20)}), "D")
    # Two jobs use 16 kW IT and 22 kW HVAC together, vs 2 * (8+8) if counted separately.
    assert sum(compute) == pytest.approx((16 + 22) * .25 * (8 + 4 * 2))


@pytest.mark.parametrize("status", ("limit", "infeasible"))
def test_dynamic_scheduler_falls_back_when_gurobi_has_no_incumbent(monkeypatch, status):
    def no_incumbent(costs, rows, variables, **options):
        assert options["backend"] == "gurobi"
        return MixedResult("gurobi", status, None, len(variables), len(rows), 0, None, status, None)

    monkeypatch.setattr(dynamic_rolling_scheduler, "solve_mixed", no_incumbent)
    state = Snapshot(0, "aws", (toy_site(1), toy_site(2)), (toy_job(0, 4, 1),))
    scheduler = toy_scheduler({1: EnergyToy(20), 2: EnergyToy(30)}, "D")
    scheduler.backend = "gurobi"
    decision = scheduler.decide(state, ForecastToy(), 8)
    assert decision.actions == (1,)
    assert decision.fallback_reason == "solver_" + status
