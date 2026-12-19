"""Small synthetic episodes only. No workload training or test-window access."""
from collections import Counter
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from algorithms.split_credit import pack_sites, site_scale, split_surrogate
from scripts import lowcarbon as runner, train_hrl_mpc as train


def test_conditional_baseline_mask_and_shift_invariance():
    p = [[.5, .1, .4, 0], [0, 1, 0, 0]]
    rows = pack_sites(p, [[1, 6, np.nan], [7, 8, 9]], [0, 1])
    q, adv = np.split(rows[:, 2:], 2, 1)
    np.testing.assert_allclose(q[0], [.2, .8, 0])
    np.testing.assert_allclose(adv, [[4, -1, 0], [0, 0, 0]])
    np.testing.assert_allclose((q * adv).sum(1), 0, atol=1e-6)
    shifted = pack_sites(p, [[5, 10, -99], [1, 0, 0]], [1, 1])
    np.testing.assert_array_equal(shifted[:, 1:], rows[:, 1:])
    with pytest.raises(ValueError):
        pack_sites(p, [[1, 2, 3], [4, 5, 6]], [3, 1])


def test_site_surrogate_enumerates_sites_and_ignores_defer_logit():
    rows = pack_sites([[.5, .25, .25, 0]], [[1., 3., 0.]], [0])
    logits = torch.tensor([[np.log(2.), 0., 0., -1.e9]], requires_grad=True)
    value = split_surrogate(logits, torch.tensor([0]), torch.zeros(1),
                            torch.tensor(rows), .2, site_scale(rows))
    assert value.item() == pytest.approx(0.)
    value.sum().backward()
    np.testing.assert_allclose(logits.grad, [[0., .25, -.25, 0.]], atol=1e-6)


def test_gate_ratio_clips_independently_and_single_site_is_safe():
    rows = pack_sites([[.5, .5, 0]], [[3, 0]], [1])
    logits = torch.tensor([[0., 2., -1.e9]], requires_grad=True)
    objective = split_surrogate(logits, torch.tensor([1]), torch.ones(1),
                                torch.tensor(rows), .2, site_scale(rows))
    assert objective.item() == pytest.approx(1.2)
    objective.sum().backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_eval_isolates_price_with_identical_physical_env(monkeypatch):
    monkeypatch.setattr(runner, "HierarchicalClusterEnv", lambda **kw: kw)
    cfg = runner.read_config(runner.ROOT/"configs/formal_stage1.yaml")
    def flags(name):
        return runner.evaluation_env(name, cfg, 123, runner.V3_VAL_WINDOW_UTC)
    assert flags("ppo_nominal") == flags("nominal_greedy") == flags("ppo_site_nominal")
    assert flags("ppo_site") == flags("sp_greedy")
    assert flags("ppo_site") == dict(flags("ppo_site_nominal"), use_state_sp=True)
    with pytest.raises(ValueError, match="split_credit"):
        train.validate_resume_compatibility({"args": {"split_credit": "site"}}, {}, {"split_credit": "off"})


class SyntheticEnv:
    actor_obs_dim, critic_obs_dim, act_dim, num_dcs = 3, 2, 3, 2
    disable_defer_action = False
    start_utc = pd.Timestamp("2023-02-05 05:00:00", tz="UTC")
    start_windows = [start_utc]
    _window_cursor = 0
    dc_id_to_idx = {1: 0}

    def __init__(self, **kw):
        self.reward_scale = kw["reward_scale"]
        self.sla_penalty_usd = kw["sla_penalty_usd"]

    def reset(self, **kw):
        self.step_idx = 0
        return self.ctx()

    def ctx(self):
        return dict(step_idx=self.step_idx, critic_obs=np.ones(2, np.float32),
                    decision_tasks=[] if self.step_idx == 1 else [SimpleNamespace(origin_dc_id=1)]*4)

    def build_task_obs_and_mask(self, task, ctx):
        return np.ones(3, np.float32), np.array([False, True, True]), np.array([3., 1.])

    def apply_virtual_reservation(self, *args):
        pass

    def step(self, actions, ctx):
        self.step_idx += 1
        done = self.step_idx == 3
        return self.ctx(), -(10 if done else 1)/self.reward_scale, done, {}

    def get_episode_summary(self, **kw):
        return Counter(Arrived_Tasks=8, Finished_Tasks=8, Total_CO2_t=5, DC_CO2_t=4, TX_CO2_t=1)


def test_formal_cli_resume_and_health(monkeypatch, tmp_path):
    cfg = runner.read_config(runner.ROOT/"configs/formal_stage1.yaml")
    assert cfg["episodes"] == 30 and cfg["policies"] == ["ppo_site", "ppo_site_nominal"]
    assert len(cfg["baselines"]) == 7
    monkeypatch.setattr(train, "HierarchicalClusterEnv", SyntheticEnv)
    for count in (1, 2):
        cfg["episodes"] = count
        cfg["eval_every"] = 1
        for policy in cfg["policies"]:
            cmd = runner.train_command(cfg, policy, 123, tmp_path/"s123")
            monkeypatch.setattr(sys, "argv", cmd[2:])
            train.main()
    out = runner.health(cfg, tmp_path)
    assert len(out) == 4 and (out["credit_site_rms_usd"] > 0).all()
    assert (out["eval_site_gap_usd"] >= 0).all()
    path = tmp_path/"s123/ppo_site.csv"
    bad = pd.read_csv(path)
    bad.loc[0, "eval_co2_t"] = np.nan
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="non-finite"):
        runner.health(cfg, tmp_path)
