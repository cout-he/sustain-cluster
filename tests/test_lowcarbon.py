"""Static and decision-level checks only. No environment rollout or training."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from algorithms.carbon_baselines import choose_slot, dispatch
from scripts import lowcarbon as runner, train_hrl_mpc


def test_server_flags_reach_real_parser(monkeypatch, tmp_path):
    cfg = runner.read_config(runner.ROOT/"configs/lowcarbon.yaml")
    for p in runner.POLICIES:
        cmd = runner.train_command(cfg, p, 123, tmp_path)
        monkeypatch.setattr(sys, "argv", cmd[2:])
        args = train_hrl_mpc.parse_args()
        assert args.use_state_sp == (p not in runner.NOMINAL_POLICIES)
        assert args.split_credit == runner.SPLIT.get(p, "off")
        assert args.use_lower_mpc and args.use_dynamic_sla_mask
        assert args.carbon_price == cfg["carbon_price"]
        assert args.resume == "auto" and args.episodes == cfg["episodes"]
        assert args.val_start_utc == runner.V3_VAL_WINDOW_UTC
        assert all(w not in " ".join(cmd) for w in runner.V3_TEST_WINDOWS_UTC)


def test_feasible_start_vs_contiguous_and_ties():
    ci = np.array([[1., 10., 0.], [4., 4., 4.]])
    feasible = np.array([True, True])
    assert choose_slot(ci, feasible, np.array([2, 2])) == (0, 2)
    assert choose_slot(ci, feasible, np.array([1, 1])) == (0, 0)
    assert choose_slot(ci, feasible, np.array([1, 1]), 2) == (1, 0)
    assert choose_slot(ci, feasible, np.array([2, 2]), 10) == (0, 0)
    assert choose_slot(ci, np.array([False, True]), np.array([2, 2])) == (1, 0)


@pytest.mark.parametrize("rule, expected", [
    ("local", 1), ("lowest_ci", 2), ("lowest_price", 1),
    ("sp_greedy", 1), ("nominal_greedy", 1), ("delayed_greedy", 0), ("carbon_window", 2)])
def test_carbon_rules(rule, expected):
    sites = [SimpleNamespace(ci_manager=SimpleNamespace(time_step=0, carbon_smooth=np.array(x)))
             for x in ([600, 100, 800], [300, 300, 300])]
    env = SimpleNamespace(dcs=sites, carbon_price=.3, dc_id_to_idx={5: 0}, use_state_sp=rule!="nominal_greedy",
        disable_defer_action=False, forecast_noise_std=0., step_idx=0, max_steps=96, timestep_min=15,
        estimate_task_dc_costs=lambda *_: (np.array([.1, .3]), None, None),
        compute_task_action_mask=lambda *a, **k: (np.ones(3, bool), None),
        _estimate_expected_finish_slack_min=lambda *_: np.array([30., 30.]),
        apply_virtual_reservation=lambda *_: None)
    ctx = dict(decision_tasks=[SimpleNamespace(duration=30, origin_dc_id=5)],
               nominal_price_traj=np.zeros((2, 3)), nominal_price=np.array([.19, .24]),
               ci_kg=np.array([.6, .3]))
    assert dispatch(env, ctx, rule) == [expected]
