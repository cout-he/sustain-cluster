import numpy as np
import pytest

from envs.sustaindc.datacenter_model import calibrated_hvac_power_w


def test_setpoint_preserves_22_c_and_reduces_cooling():
    legacy = calibrated_hvac_power_w(510_000, 650_000, 20.0, 17.0)
    assert legacy == calibrated_hvac_power_w(510_000, 650_000, 20.0, 17.0, 22.0)
    low = calibrated_hvac_power_w(510_000, 650_000, 20.0, 17.0, 18.0)
    high = calibrated_hvac_power_w(510_000, 650_000, 20.0, 17.0, 26.5)
    assert low[0] > legacy[0] > high[0]


def test_rc_transient_and_battery_ledger():
    from envs.sustaindc.continuous_battery import ContinuousBattery, ThermalModel

    thermal = ThermalModel()
    assert thermal.advance(22, 18, 500, 500) == pytest.approx(23.6)
    assert thermal.advance(22, 24, 500, 500) == pytest.approx(26.0)
    assert thermal.advance(26.0, 24, 500, 500) == pytest.approx(28.4)

    battery = ContinuousBattery(500)
    assert battery.capacity_kwh == 1000
    assert battery.energy_kwh == 500
    charged = battery.step(500, 0, 100)
    assert charged.grid_kw == 600
    assert charged.degradation_usd == pytest.approx(3.125)
    assert battery.energy_kwh == pytest.approx(618.75)
    for _ in range(10):
        discharge = battery.step(0, 500, 100)
        assert discharge.grid_kw >= 0
        assert discharge.discharge_kw <= 100
    for _ in range(10):
        battery.step(500, 0, 100)
    assert battery.soc == pytest.approx(0.9)
    battery.reset()
    with pytest.raises(ValueError, match="simultaneously"):
        battery.step(1, 1, 100)
    assert battery.soc == pytest.approx(0.5)


@pytest.fixture(scope="module")
def plants():
    from envs.sustaindc.sustaindc_env import SustainDC
    from utils.config_loader import load_yaml

    configs = load_yaml("configs/env/datacenters.yaml")["datacenters"]
    return [
        SustainDC(dict(cfg, datacenter_capacity_mw=(
            6 * cfg["total_cores"] + 500 * cfg["total_gpus"] + 2.5 * cfg["total_mem"]
        ) / 1e6, use_mpc_control=True, physics_mode="calibrated"))
        for cfg in configs
    ]


def test_real_power_sampler_and_proxy(plants):
    from algorithms.lower_convex_mpc import SETPOINTS

    errors = []
    adjacent_errors = []
    for site in plants:
        dc = site.dc_env
        for load, ambient, wet_bulb in (
            (0.1, 5, 3), (0.5, 17.3, 12), (0.6, 23.7, 19), (0.9, 37, 27),
        ):
            dc.update_workloads(load, load, load)
            dc.set_ambient_temp(ambient, wet_bulb)
            prior = dc.raw_curr_stpt
            rack = dc.dc.racks_list[0]
            prior_airflow = rack.v_fan_rack
            totals, it = dc.sample_calibrated_power_kw(load, load, load, SETPOINTS, ambient, wet_bulb)
            assert dc.raw_curr_stpt == prior
            assert rack.v_fan_rack is prior_airflow

            temperatures = np.arange(18, 26.51, 0.25)
            for temp in temperatures:
                _, _, _, _, info = dc.step(temp)
                real = info["dc_total_power_kW"]
                # At a fixed setpoint, a simplex LP has an optimal mixture
                # using at most two anchors. Enumerate pairs independently.
                surrogate = min(
                    np.interp(temp, SETPOINTS[[left, right]], totals[[left, right]])
                    for left in range(len(SETPOINTS)) for right in range(left + 1, len(SETPOINTS))
                    if SETPOINTS[left] <= temp <= SETPOINTS[right]
                )
                errors.append(abs(surrogate - real) / real)
                adjacent_errors.append(abs(np.interp(temp, SETPOINTS, totals) - real) / real)
                if temp in SETPOINTS:
                    k = np.where(SETPOINTS == temp)[0][0]
                    assert totals[k] == pytest.approx(real, rel=1e-12)
                    assert it[k] == pytest.approx(info["dc_ITE_total_power_kW"], rel=1e-12)

    mae_pct = 100 * np.mean(errors)
    print(f"proxy_samples={len(errors)} hull_relative_MAE={mae_pct:.9f}% "
          f"adjacent_relative_MAE={100 * np.mean(adjacent_errors):.9f}%")
    assert mae_pct < 1.0


def make_case(utilization, ambient, wet_bulb, price=0.15):
    from algorithms.lower_convex_mpc import MPCForecast

    loads = np.full((16, 3), utilization)
    return MPCForecast(loads, np.full(16, price), np.full(16, 0.4),
                       np.full(16, ambient), np.full(16, wet_bulb), 22.0)


def test_temperature_tradeoff(plants):
    from algorithms.lower_convex_mpc import SETPOINTS, LowerConvexMPC

    site = plants[0]
    mpc = LowerConvexMPC(site.dc_env, site.continuous_battery, site.thermal_model)
    cold = make_case(0.1, 5.0, 3.0)
    hot = make_case(0.9, 37.0, 27.0)
    results = []
    for forecast in (cold, hot):
        total, _ = site.dc_env.sample_calibrated_power_kw(
            *forecast.loads[0], SETPOINTS, forecast.ambient_c[0], forecast.wet_bulb_c[0],
        )
        result = mpc.solve(forecast, 22, site.continuous_battery.energy_kwh)
        results.append((SETPOINTS[np.argmin(total)], result.setpoint_c[0]))
    print(f"temperature_optima (physical grid, MPC step 1)={results}")
    assert results[0] == pytest.approx((18.0, 18.0))
    assert results[1][0] > 20 and results[1][1] > 20


@pytest.mark.parametrize("initial_c, ambient, wet_bulb, load", [
    (22.0, 5.0, 3.0, 0.1),
    (27.0, 37.0, 27.0, 0.9),
    (32.0, 37.0, 27.0, 0.9),
])
def test_shadow_price_finite_difference(plants, initial_c, ambient, wet_bulb, load):
    from algorithms.lower_convex_mpc import LowerConvexMPC

    site = plants[0]
    forecast = make_case(load, ambient, wet_bulb)
    mpc = LowerConvexMPC(site.dc_env, site.continuous_battery, site.thermal_model)
    energy = site.continuous_battery.energy_kwh
    base = mpc.solve(forecast, initial_c, energy)
    epsilon_kw = 0.02
    changed = mpc.solve(forecast, initial_c, energy, first_it_delta_kw=epsilon_kw)
    numerical = (changed.objective_usd - base.objective_usd) / (epsilon_kw * 0.25)
    relative_pct = 100 * abs(base.shadow_price - numerical) / abs(numerical)
    print(f"fd zone={initial_c} next={base.zone_c[0]:.9f} analytic={base.shadow_price:.9f} "
          f"finite_diff={numerical:.9f} error={relative_pct:.9f}% "
          f"thermal_dual={base.thermal_sensitivity:.9f} slack={base.thermal_slack_c[0]:.9f}")
    assert relative_pct < 5.0
    if initial_c >= 27:
        assert base.thermal_sensitivity > 0
    if initial_c > 27:
        assert base.zone_c[0] > 27 and base.thermal_slack_c[0] > 0
    if initial_c < 27:
        assert base.thermal_sensitivity == pytest.approx(0.0)


def test_five_site_latency_and_battery_constraints(plants):
    from dataclasses import replace
    from time import perf_counter

    from algorithms.lower_convex_mpc import LowerConvexMPC

    controllers = [LowerConvexMPC(dc.dc_env, dc.continuous_battery, dc.thermal_model) for dc in plants]
    forecasts = [replace(make_case(load, ambient, ambient - 5),
                         price_usd_per_kwh=np.tile([0.05, 0.07, 0.23, 0.28], 4))
                 for load, ambient in zip((0.1, 0.4, 0.8, 0.9, 0.5), (8, 16, 25, 32, 28))]
    energies = [dc.continuous_battery.energy_kwh for dc in plants]
    for _ in range(5):
        for mpc, forecast, energy in zip(controllers, forecasts, energies):
            mpc.solve(forecast, 22, energy)
    timings_ms = []
    for _ in range(60):
        start = perf_counter()
        solutions = [mpc.solve(forecast, 22, energy)
                     for mpc, forecast, energy in zip(controllers, forecasts, energies)]
        timings_ms.append(1000 * (perf_counter() - start))

    soc = []
    for dc, solution in zip(plants, solutions):
        battery = dc.continuous_battery
        soc.extend(solution.energy_kwh / battery.capacity_kwh)
        assert np.count_nonzero((solution.charge_kw > 1e-7) & (solution.discharge_kw > 1e-7)) == 0
        assert np.min(solution.grid_kw) >= -1e-7
        assert np.max(solution.charge_kw) <= battery.power_limit_kw + 1e-7
        assert np.max(solution.discharge_kw) <= battery.power_limit_kw + 1e-7
    print(f"five_site_mean={np.mean(timings_ms):.6f} ms soc=[{min(soc):.9f}, {max(soc):.9f}]")
    assert 0.10 - 1e-9 <= min(soc) <= max(soc) <= 0.90 + 1e-9
    assert np.mean(timings_ms) < 15.0


def test_projected_lp_matches_original_simplex(plants, monkeypatch):
    from algorithms.lower_convex_mpc import LowerConvexMPC

    site = plants[0]
    mpc = LowerConvexMPC(site.dc_env, site.continuous_battery, site.thermal_model)
    forecasts = [make_case(0.2, 8.0, 5.0), make_case(0.9, 37.0, 27.0)]
    initial_kwh = site.continuous_battery.energy_kwh
    expected = [mpc.solve(forecast, 27.0, initial_kwh) for forecast in forecasts]
    monkeypatch.setattr(mpc, "_solve_projected", mpc._solve_simplex)
    for forecast, projected in zip(forecasts, expected):
        full = mpc.solve(forecast, 27.0, initial_kwh)
        assert full.objective_usd == pytest.approx(projected.objective_usd, abs=1e-7)
        assert full.shadow_price == pytest.approx(projected.shadow_price, abs=1e-7)
        net_stored = (projected.charge_kw * site.continuous_battery.charge_efficiency
                      - projected.discharge_kw / site.continuous_battery.discharge_efficiency)
        assert projected.energy_kwh == pytest.approx(initial_kwh + np.cumsum(net_stored * 0.25))


def test_hierarchical_env_virtual_reservation_and_shadow_price_switch():
    from envs.hierarchical_cluster_env import HierarchicalClusterEnv

    env_sp = HierarchicalClusterEnv(duration_days=1, use_lower_mpc=True, use_shadow_price=True, carbon_price_usd_per_kg=0.30, seed=123)
    assert all(dc.lower_mpc.carbon_price == pytest.approx(0.30) for dc in env_sp.dcs)
    ctx_sp = env_sp.reset(seed=123)
    assert len(ctx_sp["decision_tasks"]) > 0
    assert np.any(ctx_sp["fb_feat"] != 0.0)

    # Virtual reservation must immediately reduce DC0 available resources
    task0 = ctx_sp["decision_tasks"][0]
    gpu_before = ctx_sp["virt_gpu"][0]
    obs_before = env_sp.build_task_obs(task0, ctx_sp)
    assert obs_before.shape == (env_sp.actor_obs_dim,)
    assert ctx_sp["critic_obs"].shape == (env_sp.critic_obs_dim,)
    env_sp.apply_virtual_reservation(task0, 1, ctx_sp)  # action=1 -> DC0
    if gpu_before >= task0.gpu_req:
        assert ctx_sp["virt_gpu"][0] == pytest.approx(gpu_before - task0.gpu_req)

    # use_shadow_price=False must strictly zero out all 3 physical feedback dims
    env_nosp = HierarchicalClusterEnv(duration_days=1, use_lower_mpc=True, use_shadow_price=False, carbon_price_usd_per_kg=0.30, seed=123)
    ctx_nosp = env_nosp.reset(seed=123)
    assert np.all(ctx_nosp["fb_feat"] == 0.0)


def test_fast_numpy_actor_matches_torch_exactly():
    import torch
    from algorithms.hrl_mpc_ppo import FastNumpyActor, MultiTaskActor

    torch.manual_seed(42)
    actor = MultiTaskActor(obs_dim=79, act_dim=6, hidden_dim=128)
    fast = FastNumpyActor(actor)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(32, 79)).astype(np.float32)
    with torch.no_grad():
        torch_logits = actor(torch.from_numpy(x)).numpy()
    np_logits = np.stack([fast.logits(row) for row in x], axis=0)
    assert np.max(np.abs(torch_logits - np_logits)) < 1e-5


def test_hrl_mpc_ppo_rollout_update_and_checkpoint():
    import io
    from algorithms.hrl_mpc_ppo import HRLMPCPPOAgent, PPOConfig
    from envs.hierarchical_cluster_env import HierarchicalClusterEnv

    env = HierarchicalClusterEnv(
        duration_days=1,
        use_lower_mpc=True,
        use_shadow_price=True,
        carbon_price_usd_per_kg=0.30,
        seed=123,
    )
    agent = HRLMPCPPOAgent(
        actor_obs_dim=env.actor_obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        act_dim=env.act_dim,
        config=PPOConfig(ppo_epochs=2, minibatch_steps=32),
        device="cpu",
        seed=123,
    )
    buf, stats = agent.rollout_episode(env, seed=123, deterministic=False, collect_buffer=True)
    assert stats["steps"] == 96
    assert np.isfinite(stats["episode_return"])
    summary = env.get_episode_summary(scenario="unit_test", upper_strategy="hrl_mpc_ppo", seed=123)
    assert summary["Thermal_Violation_Count"] == 0
    assert summary["Battery_Simultaneous_Site_Steps"] == 0
    assert summary["Carbon_Price_USD_per_kg"] == pytest.approx(0.30)
    assert summary["Unfinished_Deferred"] == 0
    assert summary["Routed_Tasks"] == summary["Arrived_Tasks"]

    upd = agent.update(buf)
    assert all(np.isfinite(v) for v in upd.values())

    mem_buf = io.BytesIO()
    agent.save(mem_buf)
    mem_buf.seek(0)
    loaded = HRLMPCPPOAgent.load(mem_buf, device="cpu", seed=123)
    _, det_stats = loaded.rollout_episode(env, seed=123, deterministic=True, collect_buffer=False)
    assert det_stats["steps"] == 96
    assert np.isfinite(det_stats["episode_return"])


def test_v2_feasibility_mask_masked_actor_and_credit_decomposition():
    import torch
    from torch.distributions import Categorical
    from algorithms.hrl_mpc_ppo import FastNumpyActor, MASK_NEG_INF, MultiTaskActor
    from envs.hierarchical_cluster_env import HierarchicalClusterEnv
    from scripts.eval_hrl_mpc import run_shadow_price_greedy

    env = HierarchicalClusterEnv(
        duration_days=1,
        use_lower_mpc=True,
        use_shadow_price=True,
        use_feasibility_mask=True,
        carbon_price_usd_per_kg=0.30,
        seed=123,
    )
    assert np.all(env.cpu_kw_per_core > 0.0)
    assert np.all(env.gpu_kw_per_gpu >= 0.0)

    ctx = env.reset(seed=123)
    task = ctx["decision_tasks"][0]
    obs, mask, dc_costs = env.build_task_obs_and_mask(task, ctx)
    assert obs.shape == (env.actor_obs_dim,)
    assert mask.shape == (env.act_dim,)
    assert np.any(mask)
    assert np.all(dc_costs >= 0.0)

    # Force DC0 to have zero virtual capacity while DC1..4 still have capacity -> DC0 must be masked out
    ctx_full = dict(ctx, virt_cpu=ctx["virt_cpu"].copy(), virt_gpu=ctx["virt_gpu"].copy(), virt_mem=ctx["virt_mem"].copy())
    ctx_full["virt_cpu"][0] = 0.0
    ctx_full["virt_gpu"][0] = 0.0
    mask_full, can_fit = env.compute_task_action_mask(task, ctx_full)
    assert not can_fit[0]
    if np.any(can_fit[1:]):
        assert not mask_full[1]

    # Verify masked FastNumpyActor log-probs match masked PyTorch Categorical exactly
    torch.manual_seed(9)
    actor = MultiTaskActor(obs_dim=env.actor_obs_dim, act_dim=env.act_dim, hidden_dim=64)
    fast = FastNumpyActor(actor)
    rng = np.random.default_rng(9)
    act, np_logp = fast.act(obs, rng, deterministic=False, mask=mask_full)
    assert mask_full[act]
    with torch.no_grad():
        logits = actor(torch.from_numpy(obs).unsqueeze(0))
        masked_logits = logits.masked_fill(~torch.from_numpy(mask_full).unsqueeze(0), MASK_NEG_INF)
        torch_logp = float(Categorical(logits=masked_logits).log_prob(torch.tensor([act])).item())
    assert abs(np_logp - torch_logp) < 1e-5

    # Verify Shadow-Price Greedy + Lower MPC and Lookahead-Defer SP + MPC baselines
    from scripts.eval_hrl_mpc import run_lookahead_defer_sp_heuristic

    greedy = run_shadow_price_greedy(
        "Shadow-Price Greedy + MPC",
        start_utc="2023-08-01 05:00:00",
        duration_days=1,
        seed=123,
        carbon_price=0.30,
        sla_penalty=10.0,
    )
    assert greedy["Thermal_Violation_Count"] == 0
    assert greedy["Battery_Simultaneous_Site_Steps"] == 0
    assert greedy["Unfinished_Deferred"] == 0
    assert np.isfinite(greedy["Total_Combined_Cost_USD"])

    lookahead = run_lookahead_defer_sp_heuristic(
        "Lookahead-Defer SP + MPC",
        start_utc="2023-08-01 05:00:00",
        duration_days=1,
        seed=123,
        carbon_price=0.30,
        sla_penalty=10.0,
    )
    assert lookahead["Thermal_Violation_Count"] == 0
    assert lookahead["Unfinished_Deferred"] == 0
    assert lookahead["Routed_Tasks"] == lookahead["Arrived_Tasks"]
    assert np.isfinite(lookahead["Total_Combined_Cost_USD"])


def test_v3_multiperiod_shadow_price_trajectory_finite_diff(plants, monkeypatch):
    from dataclasses import replace
    from algorithms.lower_convex_mpc import LowerConvexMPC

    site = plants[0]
    mpc = LowerConvexMPC(site.dc_env, site.continuous_battery, site.thermal_model, carbon_price=0.30)
    energy = site.continuous_battery.energy_kwh
    prices = np.tile([0.05, 0.08, 0.22, 0.29], 4)

    for init_c, amb, wb, load in [(22.0, 5.0, 3.0, 0.20), (26.3, 36.0, 26.0, 0.88)]:
        fc = replace(make_case(load, amb, wb), price_usd_per_kwh=prices)
        sol_proj = mpc.solve(fc, init_c, energy)
        assert sol_proj.shadow_price_trajectory.shape == (16,)
        assert sol_proj.shadow_price_trajectory[0] == pytest.approx(sol_proj.shadow_price, abs=1e-12)

        # Projected LP 16-step trajectory must match full simplex LP to machine precision
        orig_proj = mpc._solve_projected
        monkeypatch.setattr(mpc, "_solve_projected", mpc._solve_simplex)
        sol_simp = mpc.solve(fc, init_c, energy)
        monkeypatch.setattr(mpc, "_solve_projected", orig_proj)
        assert np.max(np.abs(sol_proj.shadow_price_trajectory - sol_simp.shadow_price_trajectory)) < 1e-7

        # Multi-step finite difference check across future horizon slots
        eps_kw = 0.02
        for k in (0, 4, 9, 15):
            dv = np.zeros(16)
            dv[k] = eps_kw
            pert = mpc.solve(fc, init_c, energy, it_delta_kw=dv)
            fd = (pert.objective_usd - sol_proj.objective_usd) / (eps_kw * 0.25)
            rel_err_pct = 100.0 * abs(sol_proj.shadow_price_trajectory[k] - fd) / max(abs(fd), 1e-9)
            assert rel_err_pct < 1.0


def test_v3_orthogonal_switches_incremental_credit_and_csco():
    from algorithms.hrl_mpc_ppo import HRLMPCPPOAgent, PPOConfig
    from envs.hierarchical_cluster_env import HierarchicalClusterEnv
    from scripts.eval_hrl_mpc import run_csco_carbon_threshold_heuristic

    # Orthogonal G1 mode: state SP off, credit SP off, but SoC & thermal margin remain exposed
    env_g1 = HierarchicalClusterEnv(
        start_windows_utc=["2023-02-01 05:00:00", "2023-05-01 05:00:00"],
        duration_days=1,
        use_lower_mpc=True,
        use_state_sp=False,
        use_credit_sp=False,
        keep_phys_state_without_sp=True,
        use_multi_period_sp=True,
        credit_mode="incremental",
        use_dynamic_sla_mask=True,
        forecast_noise_std=0.10,
        carbon_price_usd_per_kg=0.30,
        seed=123,
    )
    ctx1 = env_g1.reset(seed=123)
    assert env_g1.start_utc.month == 2
    assert np.all(ctx1["fb_feat"][:, 1] > 0.0)  # SoC kept visible!
    ctx2 = env_g1.reset(seed=123)
    assert env_g1.start_utc.month == 5  # Multi-window cycling works!

    # Full V3 rollout + incremental PPO update + held-out validation window rollout
    env_v3 = HierarchicalClusterEnv(
        start_utc="2023-07-01 05:00:00",
        duration_days=1,
        use_lower_mpc=True,
        use_state_sp=True,
        use_credit_sp=True,
        keep_phys_state_without_sp=True,
        use_multi_period_sp=True,
        credit_mode="incremental",
        use_dynamic_sla_mask=True,
        carbon_price_usd_per_kg=0.30,
        seed=123,
    )
    assert env_v3.actor_obs_dim == 94
    agent = HRLMPCPPOAgent(
        actor_obs_dim=env_v3.actor_obs_dim,
        critic_obs_dim=env_v3.critic_obs_dim,
        act_dim=env_v3.act_dim,
        config=PPOConfig(ppo_epochs=2, minibatch_steps=32, center_task_advantage=False),
        device="cpu",
        seed=123,
    )
    buf, stats = agent.rollout_episode(env_v3, seed=123, deterministic=False, collect_buffer=True)
    assert stats["steps"] == 96
    upd = agent.update(buf)
    assert all(np.isfinite(v) for v in upd.values())

    # Held-out unseen window deterministic evaluation
    _, val_stats = agent.rollout_episode(
        env_v3, seed=123, start_utc="2023-08-01 05:00:00", deterministic=True, collect_buffer=False,
    )
    assert val_stats["steps"] == 96
    val_sum = env_v3.get_episode_summary("v3_val", "hrl_mpc_ppo", seed=123)
    assert val_sum["Thermal_Violation_Count"] == 0
    assert val_sum["Unfinished_Deferred"] == 0
    assert np.isfinite(val_sum["Work_And_SoC_Adjusted_Cost_USD"])

    # IEEE TC 2026 CSCO baseline check
    csco = run_csco_carbon_threshold_heuristic(
        "CSCO Threshold + MPC",
        start_utc="2023-08-01 05:00:00",
        duration_days=1,
        seed=123,
        carbon_price=0.30,
        sla_penalty=10.0,
    )
    assert csco["Thermal_Violation_Count"] == 0
    assert csco["Unfinished_Deferred"] == 0
    assert csco["Routed_Tasks"] == csco["Arrived_Tasks"]



