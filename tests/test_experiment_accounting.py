from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from utils.experiment_accounting import classify_tasks, summarize_tasks
from utils.transmission_cost_loader import calculate_transmission_usage


END = datetime(2023, 8, 8, 5, tzinfo=timezone.utc)


def test_sla_counts_all_releases_and_reconciles_the_window_boundary():
    on_time = SimpleNamespace(finish_time=END, sla_deadline=END)
    late = SimpleNamespace(finish_time=END, sla_deadline=END - timedelta(minutes=1))
    running = SimpleNamespace(finish_time=END + timedelta(minutes=1))
    queued, in_transit, unassigned = (SimpleNamespace() for _ in range(3))
    release_order = [queued, late, running, on_time, in_transit, unassigned]

    states = classify_tasks(
        release_order,
        cutoff=END,
        finished=[late],
        running=[running, on_time],
        queued=[queued],
        in_transit=[in_transit],
        unassigned=[unassigned],
    )

    assert states == ["queued", "completed_late", "running", "completed_on_time", "in_transit", "unassigned"]
    totals = summarize_tasks(states)
    assert totals["released"] == 6
    assert totals["completed"] == 2
    assert totals["unfinished"] == 4
    assert totals["sla_not_met"] == 5
    assert totals["sla_not_met_rate"] == pytest.approx(5 / 6)


def test_task_ledger_rejects_double_counting_and_silent_loss():
    queued = SimpleNamespace()
    with pytest.raises(ValueError, match="multiple terminal states"):
        classify_tasks([queued], cutoff=END, queued=[queued], unassigned=[queued])
    with pytest.raises(ValueError, match="released task.*no terminal state"):
        classify_tasks([queued], cutoff=END)
    with pytest.raises(ValueError, match="was never released"):
        classify_tasks([], cutoff=END, queued=[queued])


def test_transfer_usage_preserves_platform_intensity_and_units():
    cost, energy, carbon = calculate_transmission_usage(100, 0.02, 350)

    assert cost == pytest.approx(2)
    assert energy == pytest.approx(6)
    assert carbon == pytest.approx(2.1)


def test_remote_task_is_charged_at_dispatch_even_if_it_is_still_in_transit():
    from scripts.run_phase0_baselines import account_step

    task = SimpleNamespace(origin_dc_id=1, dest_dc_id=2, bandwidth_gb=100)
    transfers = {}
    info = {
        "datacenter_infos": {},
        "total_dc_energy_kwh": 0.0,
        "task_distribution": {"DC2": [task]},
        "transmission_energy_total_kwh": 0.0,
        "transmission_emissions_total_kg": 0.0,
        "total_energy_kwh_this_step": 0.0,
        "total_emissions_kg_this_step": 0.0,
    }
    dispatch = account_step(info, 0.25, {1: 350}, {(1, 2): 0.02}, transfers, END)
    assert dispatch["network_carbon_kg"] == pytest.approx(2.1)
    assert dispatch["legacy_execution_network_carbon_kg"] == 0

    info.update({
        "task_distribution": {},
        "transmission_energy_total_kwh": 6.0,
        "transmission_emissions_total_kg": 3.0,
        "total_energy_kwh_this_step": 6.0,
        "total_emissions_kg_this_step": 3.0,
    })
    execution = account_step(info, 0.25, {1: 500}, {(1, 2): 0.02}, transfers, END + timedelta(minutes=15))
    assert execution["network_carbon_kg"] == 0
    assert execution["legacy_execution_network_carbon_kg"] == 3
    assert len(transfers) == 1
