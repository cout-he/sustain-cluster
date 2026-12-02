import pytest


def test_phase2_regression_checks_unrounded_values_and_every_task_route(tmp_path):
    from scripts.run_phase3_dynamic_milp import verify_fixed_regression

    phase2 = tmp_path / "phase2"
    phase3 = tmp_path / "phase3"
    phase2.mkdir()
    phase3.mkdir()
    cutoff = {"total_carbon_kg": 320411.0000001, "released": 1}
    summary = {
        "workload_sha256": "same workload",
        "at_release_end": cutoff,
        "at_settlement_end": cutoff,
    }
    for suffix, contents in (
        ("steps", "time_utc,dispatched\n2023-08-01T05:00:00Z,1\n"),
        ("tasks", "release_id,destination_dc\n1,2\n"),
        ("plans", "release_id,sent_action\n1,2\n"),
    ):
        (phase2 / f"D_{suffix}.csv").write_text(contents, encoding="utf-8")
        (phase3 / f"F_{suffix}.csv").write_text(contents, encoding="utf-8")

    checked = verify_fixed_regression(phase3, phase2, summary, summary)
    assert checked["identical_ledgers"] == ["steps", "tasks", "plans"]
    assert checked["total_carbon_kg"] == 320411.0000001

    with pytest.raises(ValueError, match="at_settlement_end"):
        verify_fixed_regression(
            phase3, phase2, {**summary, "at_settlement_end": {**cutoff, "total_carbon_kg": 320411.0}}, summary
        )
    (phase3 / "F_tasks.csv").write_text("release_id,destination_dc\n1,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tasks"):
        verify_fixed_regression(phase3, phase2, summary, summary)
