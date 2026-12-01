from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from schedulers.candidate_builder import build_candidates
from schedulers.immediate_scheduler import ImmediateScheduler
from schedulers.resource_calendar import Window, simulate_site, transfer_arrival_tick
from schedulers.state_snapshot import STEP_NS, HourlyCarbon, Job, Site, Snapshot, take_snapshot


def job(index, demand=(1, 1, 1), duration=2, deadline=3, origin=2, bandwidth=0):
    return Job(index, origin, demand, duration * STEP_NS, deadline * STEP_NS, bandwidth)


def site(number, capacity=(10, 10, 10), available=None, running=(), queued=(), transit=()):
    return Site(number, f"DC{number}", capacity, capacity if available is None else available, running, queued, transit)


class TestEnergy:
    @staticmethod
    def compute_kwh(site_id, demand, occupied_steps):
        return occupied_steps


def schedule(sites, jobs, carbon=None):
    controller = ImmediateScheduler(
        TestEnergy(), backend="highs", fallback_backend=None, time_limit_s=5,
        mip_rel_gap=0, max_refinements=2, delay_fn=lambda *args: 0,
    )
    return controller.decide(Snapshot(0, "aws", sites, jobs), carbon or {1: 50, 2: 500})


def test_two_site_one_job_manual_optimum():
    result = schedule((site(2), site(1)), (job(0),))
    assert result.actions == (2,)  # Actual action index, not the site's ID.
    assert result.attempts[0].status == "optimal"
    assert result.fallback_reason is None


@pytest.mark.parametrize("resource", range(3), ids=["cpu", "gpu", "memory"])
def test_two_jobs_cannot_use_the_same_capacity_across_steps(resource):
    capacity = tuple(1 if i == resource else 10 for i in range(3))
    result = schedule((site(1, capacity), site(2)), (job(0), job(1)))
    assert sorted(result.actions) == [1, 2]
    assert result.fallback_reason is None


@pytest.mark.parametrize(("minutes", "tick"), [(14, 0), (15, 1), (16, 2)])
def test_original_network_tick_boundaries(minutes, tick):
    assert transfer_arrival_tick(minutes * 60) == tick


def test_running_queued_and_in_transit_tasks_take_capacity_before_new_dispatch():
    background = job(None, duration=2)
    dc = site(1, (1, 1, 1), (0, 0, 0), ((2, (1, 1, 1)),), (background,), ((0, background),))
    run = simulate_site(dc, ((0, job(0)),), 0)
    assert run.windows[0].start_tick == 6
    assert run.windows[0].release_tick == 8


def test_platform_queue_checks_later_tasks_when_head_cannot_fit():
    # Existing queue's larger item cannot block a later item that fits in this step.
    dc = site(1, (10, 1, 10), (9, 1, 9), ((2, (1, 0, 1)),), (job(None, demand=(10, 0, 1)),))
    run = simulate_site(dc, ((0, job(0)),), 0)
    assert run.windows[0].start_tick == 0
    assert min(tick for tick, available in run.availability if available[0] == 10) >= 4


def test_full_batch_updates_stale_candidate_estimate(monkeypatch):
    def stale_candidates(*args):
        for candidate in build_candidates(*args):
            if (candidate.job_index, candidate.site_index) == (1, 0):
                candidate = replace(candidate, window=Window(1, 3, 3 * STEP_NS))
            yield candidate

    monkeypatch.setattr("schedulers.immediate_scheduler.build_candidates", stale_candidates)
    result = schedule((site(1), site(2)), (job(0), job(1)))
    assert result.actions == (1, 1)
    assert tuple(window.start_tick for window in result.windows) == (0, 0)
    assert result.validation_rounds == 2
    assert result.fallback_reason is None


def test_fixed_window_infeasibility_can_fall_back_to_on_time_sequential_execution():
    result = schedule((site(2, (1, 1, 1)),), (job(0, duration=1, deadline=2), job(1, duration=1, deadline=2)))
    assert result.fallback_reason == "solver_infeasible"
    assert result.actions == (1, 1)
    assert result.predicted_late == 0


def test_impossible_deadline_falls_back_and_preserves_all_tasks():
    result = schedule((site(1), site(2)), (job(0, deadline=1), job(1, deadline=1)))
    assert len(result.actions) == 2 and all(action in (1, 2) for action in result.actions)
    assert result.fallback_reason == "no_sla_candidate"
    assert result.predicted_late == 2


def test_snapshot_does_not_mutate_or_keep_live_task_references():
    timestamp = pd.Timestamp("2023-08-01T05:00:00Z")
    task = SimpleNamespace(origin_dc_id=1, cores_req=1, gpu_req=2, mem_req=3, duration=15,
                           sla_deadline=timestamp + pd.Timedelta(minutes=30), bandwidth_gb=4)
    dc = SimpleNamespace(dc_id=1, location="DC1", total_cores=10, total_gpus=10, total_mem_GB=10,
                         available_cores=10, available_gpus=10, available_mem=10,
                         running_tasks=[], pending_tasks=[])
    env = SimpleNamespace(current_time=timestamp, current_tasks=[task], cluster_manager=SimpleNamespace(
        cloud_provider="aws", datacenters={"DC1": dc}, in_transit_tasks=[]))
    snapshot = take_snapshot(env)
    simulate_site(snapshot.sites[0], ((0, snapshot.jobs[0]),), snapshot.now_ns)
    assert task.cores_req == 1 and not dc.running_tasks and not dc.pending_tasks
    task.cores_req = 8
    assert snapshot.jobs[0].demand[0] == 1


def test_hourly_lookup_does_not_parse_future_row(tmp_path):
    path = tmp_path / "carbon_intensity/X/2023/X_2023_hourly.csv"
    path.parent.mkdir(parents=True)
    path.write_text("Datetime (UTC),Carbon Intensity gCO₂eq/kWh (direct)\n"
                    "2023-01-01 00:00:00,100\n2023-01-01 01:00:00,not-a-value\n", encoding="utf-8")
    with HourlyCarbon(tmp_path, {1: "X"}, 2023) as carbon:
        assert carbon.as_of(datetime(2023, 1, 1, 0, 59, tzinfo=timezone.utc)) == {1: 100}
        with pytest.raises(ValueError):
            carbon.as_of(datetime(2023, 1, 1, 1, tzinfo=timezone.utc))
