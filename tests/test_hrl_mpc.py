"""Core regression tests for Cooling V3 HierarchicalClusterEnv and HRLMPCPPOAgent."""

import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def test_hierarchical_env_virtual_reservation_and_shadow_price_switch():
    from envs.hierarchical_cluster_env import HierarchicalClusterEnv

    env_sp = HierarchicalClusterEnv(duration_days=1, use_lower_mpc=True, use_state_sp=True, carbon_price_usd_per_kg=0.30, seed=123)
    assert all(dc.lower_mpc.carbon_price == pytest.approx(0.30) for dc in env_sp.dcs)
    ctx_sp = env_sp.reset(seed=123)
    assert len(ctx_sp["decision_tasks"]) > 0
    assert np.any(ctx_sp["fb_feat"] != 0.0)
    assert env_sp.actor_obs_dim == 94
    assert env_sp.critic_obs_dim == 65

    task0 = ctx_sp["decision_tasks"][0]
    gpu_before = ctx_sp["virt_gpu"][0]
    obs_before, mask_before, sp_costs = env_sp.build_task_obs_and_mask(task0, ctx_sp)
    assert obs_before.shape == (env_sp.actor_obs_dim,)
    assert mask_before.shape == (env_sp.act_dim,)
    assert ctx_sp["critic_obs"].shape == (env_sp.critic_obs_dim,)
    nom_costs, _, _ = env_sp.estimate_task_dc_costs(task0, ctx_sp, use_shadow=False)
    assert np.all(np.isfinite(sp_costs)) and np.all(np.isfinite(nom_costs))

    env_sp.apply_virtual_reservation(task0, 1, ctx_sp)  # action=1 -> DC0
    if gpu_before >= task0.gpu_req:
        assert ctx_sp["virt_gpu"][0] == pytest.approx(gpu_before - task0.gpu_req)

    # use_state_sp=False keeps SoC & thermal margin visible while switching price channel to nominal
    env_nom = HierarchicalClusterEnv(duration_days=1, use_lower_mpc=True, use_state_sp=False, carbon_price_usd_per_kg=0.30, seed=123)
    ctx_nom = env_nom.reset(seed=123)
    np.testing.assert_allclose(ctx_nom["fb_feat"][:, 1:], ctx_sp["fb_feat"][:, 1:])


def test_fast_numpy_actor_matches_torch_exactly():
    import torch
    from algorithms.hrl_mpc_ppo import FastNumpyActor, MultiTaskActor

    torch.manual_seed(42)
    actor = MultiTaskActor(obs_dim=94, act_dim=6, hidden_dim=128)
    fast = FastNumpyActor(actor)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(32, 94)).astype(np.float32)
    with torch.no_grad():
        torch_logits = actor(torch.from_numpy(x)).numpy()
    np_logits = np.stack([fast.logits(row) for row in x], axis=0)
    assert np.max(np.abs(torch_logits - np_logits)) < 1e-5


def test_hrl_mpc_ppo_split_credit_rollout_update_and_resume():
    from algorithms.hrl_mpc_ppo import HRLMPCPPOAgent, PPOConfig
    from envs.hierarchical_cluster_env import HierarchicalClusterEnv
    from scripts.train_hrl_mpc import validate_resume_compatibility

    env = HierarchicalClusterEnv(
        start_utc="2023-07-29 05:00:00",
        duration_days=1,
        use_lower_mpc=True,
        use_state_sp=True,
        carbon_price_usd_per_kg=0.30,
        seed=123,
    )
    agent = HRLMPCPPOAgent(
        actor_obs_dim=env.actor_obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        act_dim=env.act_dim,
        config=PPOConfig(ppo_epochs=2, minibatch_steps=32, lr=5e-4, critic_lr=5e-4, ent_coef=0.005, split_credit="site"),
        device="cpu",
        seed=123,
    )
    buf, stats = agent.rollout_episode(env, seed=123, deterministic=False, collect_buffer=True)
    assert stats["steps"] == 96
    assert np.isfinite(stats["episode_return"])
    summary = env.get_episode_summary(scenario="unit_test", upper_strategy="hrl_mpc_ppo", seed=123)
    assert summary["Thermal_Violation_Count"] == 0
    assert summary["Cold_Violation_Count"] == 0
    assert summary["Battery_Simultaneous_Site_Steps"] == 0
    assert summary["Carbon_Price_USD_per_kg"] == pytest.approx(0.30)
    assert summary["Unfinished_Deferred"] == 0
    assert summary["Routed_Tasks"] == summary["Arrived_Tasks"]

    upd = agent.update(buf)
    assert all(np.isfinite(v) for v in upd.values())
    assert upd["credit_site_rms_usd"] > 0.0

    mem_buf = io.BytesIO()
    saved_extra = {
        "episode": 1,
        "window_cursor": 1,
        "env_flags": {"physics_mode": "cooling_v3", "use_state_sp": True},
        "args": {"seed": 123, "episodes": 30, "split_credit": "site"},
    }
    agent.save(mem_buf, extra=saved_extra)
    expected_draw = float(agent.rng.random())
    mem_buf.seek(0)
    resumed = HRLMPCPPOAgent.load(mem_buf, device="cpu", seed=999, load_training_state=True)
    assert float(resumed.rng.random()) == pytest.approx(expected_draw, abs=1e-15)
    assert len(resumed.actor_optimizer.state_dict()["state"]) == len(agent.actor_optimizer.state_dict()["state"])

    validate_resume_compatibility(
        saved_extra,
        {"physics_mode": "cooling_v3", "use_state_sp": True},
        {"seed": 123, "episodes": 100, "split_credit": "site"},
    )
    with pytest.raises(ValueError, match="split_credit"):
        validate_resume_compatibility(
            saved_extra,
            {"physics_mode": "cooling_v3", "use_state_sp": True},
            {"seed": 123, "episodes": 30, "split_credit": "off"},
        )


def test_zero_leakage_windows_and_dynamic_sla_mask():
    from envs.hierarchical_cluster_env import (
        HierarchicalClusterEnv,
        V3_TEST_WINDOWS_UTC,
        V3_TRAIN_WINDOWS_UTC,
        V3_VAL_WINDOW_UTC,
    )

    all_wins = [pd.Timestamp(w, tz="UTC") for w in (*V3_TRAIN_WINDOWS_UTC, V3_VAL_WINDOW_UTC, *V3_TEST_WINDOWS_UTC)]
    all_wins.sort()
    for a, b in zip(all_wins[:-1], all_wins[1:]):
        assert (b - a).days >= 7

    env = HierarchicalClusterEnv(start_utc="2023-07-29 05:00:00", duration_days=1, seed=123)
    ctx = env.reset(seed=123)
    fake_task = SimpleNamespace(
        origin_dc_id=env.dcs[0].dc_id,
        cores_req=1.0,
        gpu_req=0.0,
        mem_req=1.0,
        bandwidth_gb=0.0,
        duration=30.0,
        sla_deadline=env.current_time + pd.Timedelta(minutes=45),
    )
    ctx_counter = dict(ctx, unavoidable_sla_risk_count=0)
    tx_all_late = np.full(env.num_dcs, 30.0 * 60.0)
    mask_ov, _ = env.compute_task_action_mask(fake_task, ctx_counter, tx_delay_s=tx_all_late)
    assert np.any(mask_ov[1:])
    assert ctx_counter["unavoidable_sla_risk_count"] == 1
