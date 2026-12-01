import pandas as pd

from scripts.run_phase0_baselines import account_step
from scripts.run_phase1_immediate_milp import build_manual_env
from utils.config_loader import load_yaml


def test_deferred_batch_keeps_unique_release_ids_and_is_billed_only_when_sent():
    from scripts.run_phase2_rolling_ilp import RollingLedger, site_context

    config = load_yaml("configs/env/sim_config.yaml")["simulation"]
    sites = load_yaml("configs/env/datacenters.yaml")["datacenters"]
    start = pd.Timestamp("2023-08-01T05:00Z")
    tick = pd.Timedelta(minutes=15)
    env = build_manual_env(config, sites, start, start + tick, start + 2 * tick, 1.5)
    env.reset(seed=123)
    original = tuple(env.current_tasks)
    ledger = RollingLedger(env)
    dc_ids, _, rates = site_context(env.cluster_manager)
    transfers = {}

    new_count, done, info = ledger.step((0,) * len(original), start)
    ci = {dc_ids[name]: row["__common__"]["ci"] for name, row in info["datacenter_infos"].items()}
    before_dispatch = account_step(info, 0.25, ci, rates, transfers, start)
    assert new_count == len(original) > 0
    assert not done
    assert tuple(env.current_tasks) == original
    assert list(ledger.release_ids.values()) == list(range(1, len(original) + 1))
    assert not transfers
    assert before_dispatch["network_carbon_kg"] == 0

    new_count, done, info = ledger.step((2,) * len(original), start + tick)
    ci = {dc_ids[name]: row["__common__"]["ci"] for name, row in info["datacenter_infos"].items()}
    after_dispatch = account_step(info, 0.25, ci, rates, transfers, start + tick)
    assert new_count == 0
    assert done
    assert tuple(env.cluster_manager.released) == original
    assert not env.current_tasks
    assert len(transfers) == len(original)
    assert all(t[0] == start + tick for t in transfers.values())
    assert after_dispatch["remote_dispatches"] > 0
    assert after_dispatch["network_carbon_kg"] > 0
