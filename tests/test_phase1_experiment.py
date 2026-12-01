import pandas as pd

from utils.config_loader import load_yaml


def test_manual_release_counts_current_batch_and_stops_loading_at_cutoff():
    from scripts.run_phase1_immediate_milp import build_manual_env, step_manual

    config = load_yaml("configs/env/sim_config.yaml")["simulation"]
    sites = load_yaml("configs/env/datacenters.yaml")["datacenters"]
    start = pd.Timestamp("2023-08-01T05:00Z")
    tick = pd.Timedelta(minutes=15)
    release_end = start + 2 * tick
    env = build_manual_env(config, sites, start, release_end, release_end + tick, 1.5)
    env.reset(seed=123)

    first = tuple(env.current_tasks)
    first_count, _, info = step_manual(env, tuple(2 for _ in first), start)
    second = tuple(env.current_tasks)
    assert first and second
    assert first_count == len(first)
    assert sum(len(tasks) for tasks in info["task_distribution"].values()) == first_count
    assert all(task.dest_dc_id == 2 for task in first)
    assert any(task.origin_dc_id != 2 for task in first)
    assert tuple(env.cluster_manager.released) == first + second

    second_count, _, _ = step_manual(env, tuple(2 for _ in second), start + tick)
    tail_count, done, info = step_manual(env, (), release_end)
    assert second_count == len(second)
    assert tail_count == 0
    assert done
    assert not env.current_tasks
    assert not info["task_distribution"]
    assert tuple(env.cluster_manager.released) == first + second
