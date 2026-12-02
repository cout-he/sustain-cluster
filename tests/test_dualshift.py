"""Unit and integration tests for DualShift and literature baselines."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import yaml

from algorithms.dualshift import (
    CALIBRATED_W_PER_CORE,
    CALIBRATED_W_PER_GPU,
    CALENDAR_SLOTS,
    DualShiftConfig,
    DualShiftScheduler,
    OnlineForecastCalibrator,
    SpatiotemporalResourceCalendar,
    TwoTimescaleDualPricer,
)
from algorithms.literature_baselines import Cap80LookaheadScheduler, StampedeFilterTC26Scheduler
from envs.task_scheduling_env import TaskSchedulingEnv
from rewards.predefined.composite_reward import CompositeReward
from simulation.cluster_manager import DatacenterClusterManager


def _make_mock_task(cores=10.0, gpus=1.0, mem=16.0, duration=60.0, finish_time=None):
    return SimpleNamespace(
        cores_req=cores,
        gpu_req=gpus,
        mem_req=mem,
        duration=duration,
        finish_time=finish_time,
    )


def test_resource_calendar_layers_and_booking_conservation():
    cur_ts = pd.Timestamp("2023-04-01 12:00:00", tz="UTC")
    cur_epoch = cur_ts.timestamp()

    cal = SpatiotemporalResourceCalendar(
        n_dc=2,
        caps_c=np.array([100.0, 200.0]),
        caps_g=np.array([10.0, 20.0]),
        caps_m=np.array([1000.0, 2000.0]),
    )

    t_run = _make_mock_task(cores=20.0, gpus=2.0, mem=100.0, finish_time=cur_ts + pd.Timedelta(minutes=45))
    t_pend = _make_mock_task(cores=10.0, gpus=1.0, mem=50.0, duration=30.0)
    t_tx = _make_mock_task(cores=40.0, gpus=4.0, mem=200.0, duration=30.0)

    dc0 = SimpleNamespace(running_tasks=[t_run], pending_tasks=[t_pend])
    dc1 = SimpleNamespace(running_tasks=[], pending_tasks=[])
    dcs_list = [("DC1", dc0), ("DC2", dc1)]
    in_transit = [(cur_ts + pd.Timedelta(minutes=30), t_tx, "DC2")]

    # Add soft booking on DC1 slots [4, 8), then sync (which shifts book_occ left by 1 -> [3, 7))
    cal.add_booking(1, 4, 8, 20.0, 2.0, 100.0)
    cal.sync_from_cluster(dcs_list, in_transit, {"DC1": 0, "DC2": 1}, cur_epoch)

    # DC0 slot 0..1 has running (20c, 2g) + pending (10c, 1g) = 30c, 3g; slot 2 has only running (20c, 2g); slot 3 has 0
    assert np.isclose(cal.base_occ[0, 0, 0], 30.0)
    assert np.isclose(cal.base_occ[1, 0, 1], 3.0)
    assert np.isclose(cal.base_occ[0, 0, 2], 20.0)
    assert np.isclose(cal.base_occ[0, 0, 3], 0.0)

    # DC1 has in-transit arriving at slot 2 (30m), lasting 2 slots [2, 4)
    assert np.isclose(cal.base_occ[1, 1, 1], 0.0)
    assert np.isclose(cal.base_occ[1, 1, 2], 4.0)
    assert np.isclose(cal.base_occ[1, 1, 3], 4.0)
    assert np.isclose(cal.base_occ[1, 1, 4], 0.0)

    # Soft booking shifted left by 1 to [3, 7)
    assert np.isclose(cal.book_occ[1, 1, 2], 0.0)
    assert np.isclose(cal.book_occ[1, 1, 3], 2.0)
    assert np.isclose(cal.book_occ[1, 1, 6], 2.0)
    assert np.isclose(cal.book_occ[1, 1, 7], 0.0)

    # Release shifted booking [3, 7) restores exact zero
    cal.release_booking(1, 3, 7, 20.0, 2.0, 100.0)
    assert np.allclose(cal.book_occ, 0.0)


def test_two_timescale_pricer_physical_scale_and_diurnal_bounds():
    cfg = DualShiftConfig(theta_barrier=4.0, barrier_scale=1.0, diurnal_target_util=0.75, diurnal_max_frac=0.5)
    pricer = TwoTimescaleDualPricer(
        n_dc=2,
        caps_c=np.array([50000.0, 100000.0]),
        caps_m=np.array([100000.0, 200000.0]),
        cfg=cfg,
    )
    ci_spread = 0.40  # 400 g/kWh = 0.40 kg/kWh
    mpue = 1.25
    L = pricer.compute_physical_L(ci_spread, mpue)

    expected_L_c = ci_spread * mpue * 0.25 * (CALIBRATED_W_PER_CORE / 1000.0)
    expected_L_g = ci_spread * mpue * 0.25 * (CALIBRATED_W_PER_GPU / 1000.0)
    assert np.isclose(L[0], expected_L_c)
    assert np.isclose(L[1], expected_L_g)

    # Fast barrier boundary identities: Phi(0) = 0, Phi(1) = L_r
    util = np.zeros((3, 2, CALENDAR_SLOTS), dtype=np.float64)
    util[:, 0, 0] = 0.0
    util[:, 1, 0] = 1.0
    price_cs = pricer.compute_price_prefix_sums(util, cur_hod=10, cur_min=0, ci_spread_kg_kwh=ci_spread, mean_mpue=mpue)
    assert np.allclose(price_cs[:, 0, 1] - price_cs[:, 0, 0], 0.0)
    assert np.allclose(price_cs[:, 1, 1] - price_cs[:, 1, 0], L, rtol=1e-6)

    # Diurnal mirror ascent: sustained 95% util pushes diurnal_lam up, capped at 0.5 * L_r
    hot_dc = SimpleNamespace(
        total_cores=100.0, available_cores=5.0,
        total_gpus=10.0, available_gpus=0.5,
        total_mem_GB=100.0, available_mem=5.0,
    )
    cool_dc = SimpleNamespace(
        total_cores=100.0, available_cores=80.0,
        total_gpus=10.0, available_gpus=8.0,
        total_mem_GB=100.0, available_mem=80.0,
    )
    dcs_list = [("DC1", hot_dc), ("DC2", cool_dc)]
    for day in range(1, 25):
        pricer.record_realized_step_and_update_diurnal(
            dcs_list, pd.Timestamp(f"2023-04-{day:02d} 14:00:00", tz="UTC"), ci_spread, mpue
        )
        pricer.record_realized_step_and_update_diurnal(
            dcs_list, pd.Timestamp(f"2023-04-{day:02d} 15:00:00", tz="UTC"), ci_spread, mpue
        )

    assert np.all(pricer.diurnal_lam[:, 0, 14] > 0.0)
    assert np.all(pricer.diurnal_lam[:, 0, 14] <= 0.5 * L + 1e-12)
    assert np.allclose(pricer.diurnal_lam[:, 1, 14], 0.0)


def test_online_forecast_calibrator_strict_causality_and_debiasing():
    n_hours = 300
    rng = np.random.default_rng(42)
    true_ci = 300.0 + 50.0 * np.sin(2 * np.pi * np.arange(n_hours) / 24.0)

    # Forecast systematically under-predicts future horizons h>=1 by 40 g/kWh
    table = np.zeros((n_hours, 25), dtype=np.float64)
    for t in range(n_hours):
        table[t, 0] = true_ci[t]
        for h in range(1, 25):
            idx = min(n_hours - 1, t + h)
            table[t, h] = true_ci[idx] - 40.0

    # Strict causality test: corrupting future rows (> h_idx) must produce bitwise-identical output
    table_corrupted = table.copy()
    table_corrupted[201:, :] = 9999.0

    cal1 = OnlineForecastCalibrator(["LOC_A"], alpha=0.10, gamma=0.0, warmup_hours=72)
    cal2 = OnlineForecastCalibrator(["LOC_A"], alpha=0.10, gamma=0.0, warmup_hours=72)

    out1 = cal1.observe_and_calibrate({"LOC_A": table}, 200)["LOC_A"]
    out2 = cal2.observe_and_calibrate({"LOC_A": table_corrupted}, 200)["LOC_A"]

    assert np.array_equal(out1, out2)
    # h = 0 must remain exact realized CI
    assert np.isclose(out1[0], true_ci[200])
    # After 72h warmup at alpha=0.10, +40 bias should be >99% recovered
    assert abs(cal1.bias["LOC_A"][6] - 40.0) < 0.5
    assert abs(out1[6] - true_ci[206]) < 0.5


def test_dualshift_data_gravity_and_1day_env_smoke():
    with open("configs/env/sim_config_paper.yaml", "r", encoding="utf-8") as f:
        sim_cfg = yaml.safe_load(f)["simulation"]
    with open("configs/env/datacenters.yaml", "r", encoding="utf-8") as f:
        dc_cfg = yaml.safe_load(f)["datacenters"]
    with open("configs/env/reward_config.yaml", "r", encoding="utf-8") as f:
        reward_cfg = yaml.safe_load(f)["reward"]["components"]

    run_sim_cfg = dict(sim_cfg)
    run_sim_cfg["start"] = "2023-04-01T00:00:00Z"
    run_sim_cfg["end"] = "2023-04-02T00:00:00Z"  # 1-day fast smoke test (96 steps)
    run_sim_cfg["strategy"] = "manual_rl"
    run_sim_cfg["workload_scale"] = 5
    run_sim_cfg["capacity_scale"] = 1.0
    run_sim_cfg["physics_mode"] = "calibrated"
    run_sim_cfg["sla_multiplier"] = 4.0

    start_ts = pd.Timestamp(run_sim_cfg["start"])
    end_ts = pd.Timestamp(run_sim_cfg["end"])
    end_epoch = end_ts.timestamp()

    cluster = DatacenterClusterManager(
        config_list=dc_cfg,
        simulation_year=2023,
        init_day=start_ts.dayofyear - 1,
        init_hour=start_ts.hour,
        strategy="manual_rl",
        tasks_file_path=run_sim_cfg["workload_path"],
        shuffle_datacenter_order=False,
        cloud_provider=run_sim_cfg["cloud_provider"],
        logger=None,
        workload_scale=run_sim_cfg["workload_scale"],
        task_scale=run_sim_cfg["task_scale"],
        sla_multiplier=run_sim_cfg["sla_multiplier"],
        physics_mode=run_sim_cfg["physics_mode"],
        capacity_scale=run_sim_cfg["capacity_scale"],
    )
    env = TaskSchedulingEnv(
        cluster_manager=cluster,
        start_time=start_ts,
        end_time=end_ts,
        reward_fn=CompositeReward(components=reward_cfg, normalize=False),
        writer=None,
        sim_config=run_sim_cfg,
    )

    # Synthetic constant forecast table (exact shape needed for 2023 day 91)
    year_offsets = {2023: 0}
    n_h = 8760
    locs = [dc.location for dc in cluster.datacenters.values()]
    synthetic_ci = {loc: np.full((n_h, 25), 150.0 + 70.0 * idx, dtype=np.float64) for idx, loc in enumerate(locs)}

    # Test all 3 scheduler classes in 1-day closed loop
    schedulers = [
        DualShiftScheduler(DualShiftConfig(use_forecast_calibrator=True), synthetic_ci, year_offsets),
        StampedeFilterTC26Scheduler(synthetic_ci, year_offsets, allow_defer=True),
        Cap80LookaheadScheduler(synthetic_ci, year_offsets, allow_defer=True),
    ]

    for sched in schedulers:
        env.reset(seed=123)
        sched.reset(cluster)
        total_co2 = 0.0
        for _ in range(96):
            sched.step_dispatch(env, end_epoch)
            _, _, done, _, info = env.step([])
            total_co2 += float(info["total_dc_emissions_kg"]) + float(info["transmission_emissions_total_kg"])
            if done:
                break
        assert sched.routed_tasks > 1000
        assert np.isfinite(total_co2) and total_co2 > 0.0
        # End-of-episode: zero orphaned tasks stuck in deferred_buffer beyond episode end
        assert len(sched.deferred_buffer) == 0
