import pytest

from schedulers.candidate_builder import build_candidates
from schedulers.immediate_scheduler import ImmediateScheduler
from schedulers.milp_solver import SolverResult
from schedulers.resource_calendar import transfer_arrival_tick
from schedulers.rolling_candidate_builder import RollingCandidate, build_rolling_candidates, validate_plan
from schedulers.rolling_scheduler import RollingScheduler
from schedulers.state_snapshot import STEP_NS, Job, Site, Snapshot


class Energy:
    def compute_kwh(self, site_id, demand, occupied_steps):
        return occupied_steps


class Forecast:
    def __init__(self, values, mode="historical"):
        self.values = values
        self.mode = mode

    def intensity(self, site, tick):
        values = self.values[site]
        return values[min(tick, len(values) - 1)]


def task(index, *, duration=1, deadline=8, origin=1, demand=(1, 1, 1), volume=0):
    return Job(index, origin, demand, duration * STEP_NS, deadline * STEP_NS, volume)


def site(site_id, capacity=(10, 10, 10), free=None, running=(), queue=(), transit=()):
    return Site(site_id, str(site_id), capacity, capacity if free is None else free, running, queue, transit)


def scheduler():
    return RollingScheduler(Energy(), backend="highs", fallback_backend=None, time_limit_s=5,
                            mip_rel_gap=0, max_refinements=2, carbon_tolerance_kg=1e-8,
                            delay_fn=lambda *args: 0)


def test_horizon_one_persistence_matches_phase1_columns_and_actions():
    state = Snapshot(0, "aws", (site(2), site(1)), (task(0, origin=2, volume=5), task(1)))
    known = {1: 350, 2: 500}
    forecast = Forecast({i: [v] for i, v in known.items()}, "persistence")
    delay = lambda *args: 0
    original = tuple(build_candidates(state, known, Energy(), delay))
    rolling = tuple(build_rolling_candidates(state, forecast, Energy(), 1, delay))
    assert [(c.job_index, c.site_index, c.arrival_tick, c.window) for c in original] == [
        (c.job_index, c.site_index, c.arrival_tick, c.window) for c in rolling]
    assert [c.carbon_kg for c in rolling] == pytest.approx([c.carbon_kg for c in original])
    reference = ImmediateScheduler(Energy(), backend="highs", fallback_backend=None, time_limit_s=5,
                                   mip_rel_gap=0, max_refinements=2, delay_fn=delay).decide(state, known)
    decision = scheduler().decide(state, forecast, 1)
    assert decision.actions == reference.actions and decision.windows == reference.windows


@pytest.mark.parametrize(("deadline", "action"), [(1, 1), (2, 0)])
def test_choose_lower_carbon_future_only_when_it_meets_sla(deadline, action):
    state = Snapshot(0, "aws", (site(1),), (task(0, deadline=deadline),))
    decision = scheduler().decide(state, Forecast({1: [400, 50, 450]}), 8)
    assert decision.actions == (action,)
    assert decision.planned_actions == (1,)
    assert decision.planned_dispatch_ticks == (1 if action == 0 else 0,)


def test_competing_tasks_cannot_both_use_low_carbon_gpu_slot():
    state = Snapshot(0, "aws", (site(1, (4, 1, 4)),), (task(0, deadline=2), task(1, deadline=2)))
    decision = scheduler().decide(state, Forecast({1: [400, 50]}), 8)
    assert sorted(decision.planned_dispatch_ticks) == [0, 1]
    assert decision.predicted_late == 0 and decision.fallback_reason is None


def test_existing_reservations_only_affect_timing():
    state = Snapshot(0, "aws", (site(1, (1, 1, 1), (0, 0, 0), ((2, (1, 1, 1)),),
                                    (task(None, duration=2),)),), (task(0, deadline=6),))
    decision = scheduler().decide(state, Forecast({1: [50]}, "persistence"), 8)
    assert decision.actions == (1,) and decision.windows[0].start_tick == 4
    assert len(decision.planned_actions) == 1


def test_tied_carbon_prefers_immediate_dispatch():
    state = Snapshot(0, "aws", (site(1),), (task(0), task(1), task(2)))
    decision = scheduler().decide(state, Forecast({1: [50]}, "persistence"), 8)
    assert decision.actions == (1, 1, 1)


@pytest.mark.parametrize(("minutes", "steps"), [(14, 0), (15, 1), (16, 2)])
def test_rolling_transfer_arrival_is_relative_to_dispatch(minutes, steps):
    state = Snapshot(0, "aws", (site(1), site(2)), (task(0, deadline=12),))
    options = list(build_rolling_candidates(state, Forecast({1: [50], 2: [50]}), Energy(), 8,
                                             lambda *args: minutes * 60))
    remote = next(c for c in options if c.site_index == 1 and c.dispatch_tick == 3)
    assert remote.arrival_tick == 3 + steps == 3 + transfer_arrival_tick(minutes * 60)


def test_execution_beyond_the_dispatch_window_remains_in_cost_and_calendar():
    state = Snapshot(0, "aws", (site(1),), (task(0, duration=12, deadline=18),))
    candidates = list(build_rolling_candidates(state, Forecast({1: [200] * 8 + [100] * 15}), Energy(), 8,
                                               lambda *args: 0))
    delayed = next(c for c in candidates if c.dispatch_tick == 5)
    assert delayed.window.release_tick == 17
    assert delayed.carbon_kg == pytest.approx(3 * .2 + 9 * .1)


def test_future_in_transit_arrivals_precede_same_tick_short_dispatch():
    jobs = (task(0), task(1), task(2))
    state = Snapshot(0, "aws", (site(1, (1, 1, 1), transit=((3, task(None)),)),), jobs)
    plan = (RollingCandidate(0, 0, 3, None, 0, 0, 3), RollingCandidate(1, 0, 3, None, 0, 0, 1),
            RollingCandidate(2, 0, 3, None, 0, 0, 0))
    assert tuple(w.start_tick for w in validate_plan(state, plan)) == (6, 5, 4)


@pytest.mark.parametrize("status", ["limit", "infeasible"])
def test_solver_without_incumbent_falls_back_to_immediate_finish(monkeypatch, status):
    monkeypatch.setattr("schedulers.rolling_scheduler.solve_binary", lambda costs, rows, **kw:
                        SolverResult("highs", status, None, len(costs), len(rows), 0, None, status))
    state = Snapshot(0, "aws", (site(1),), (task(0),))
    decision = scheduler().decide(state, Forecast({1: [300, 20]}), 8)
    assert decision.actions == (1,) and decision.fallback_reason == "solver_" + status


def test_no_hard_deadline_candidate_does_not_drop_or_defer_task():
    state = Snapshot(0, "aws", (site(1),), (task(0, duration=2, deadline=1),))
    decision = scheduler().decide(state, Forecast({1: [100]}), 8)
    assert decision.actions == (1,) and decision.predicted_late == 1
    assert decision.fallback_reason == "no_sla_candidate"
