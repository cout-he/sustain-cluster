import copy
import datetime
import json
import os
import pandas as pd
import numpy as np
import pytest

from envs.task_scheduling_env import TaskSchedulingEnv
from simulation.cluster_manager import DatacenterClusterManager
from rewards.predefined.composite_reward import CompositeReward
from utils.config_loader import load_yaml


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _build_env(strategy="lowest_carbon", single_action_mode=False, disable_defer=True,
               randomize_start=False, weather_noise=False, duration_days=1):
    sim_cfg = copy.deepcopy(load_yaml(os.path.join(REPO_ROOT, "configs/env/sim_config.yaml"))["simulation"])
    dc_cfg = copy.deepcopy(load_yaml(os.path.join(REPO_ROOT, "configs/env/datacenters.yaml"))["datacenters"])
    reward_cfg = copy.deepcopy(load_yaml(os.path.join(REPO_ROOT, "configs/env/reward_config.yaml"))["reward"])

    sim_cfg["strategy"] = strategy
    sim_cfg["single_action_mode"] = single_action_mode
    sim_cfg["disable_defer_action"] = disable_defer
    sim_cfg["randomize_start"] = randomize_start
    sim_cfg["weather_noise"] = weather_noise
    sim_cfg["duration_days"] = duration_days
    sim_cfg["shuffle_datacenters"] = False

    start = pd.Timestamp(datetime.datetime(
        sim_cfg["year"], sim_cfg["month"], sim_cfg["init_day"],
        sim_cfg["init_hour"], 0, tzinfo=datetime.timezone.utc
    ))
    end = start + datetime.timedelta(days=duration_days)

    cluster = DatacenterClusterManager(
        config_list=dc_cfg,
        simulation_year=sim_cfg["year"],
        init_day=start.dayofyear - 1,
        init_hour=sim_cfg["init_hour"],
        strategy=strategy,
        tasks_file_path=os.path.join(REPO_ROOT, sim_cfg["workload_path"]),
        shuffle_datacenter_order=False,
        cloud_provider=sim_cfg["cloud_provider"],
        randomize_start=randomize_start,
        weather_noise=weather_noise,
    )
    reward_fn = CompositeReward(components=reward_cfg["components"], normalize=False)
    return TaskSchedulingEnv(
        cluster_manager=cluster,
        start_time=start,
        end_time=end,
        reward_fn=reward_fn,
        sim_config=sim_cfg,
    )


def test_step0_exact_utc_alignment_and_zero_lag():
    env = _build_env(strategy="lowest_carbon")
    env.reset(seed=123)

    assert env.current_time == pd.Timestamp("2023-08-01 05:00:00+00:00")
    expected_utc_idx = (env.current_time.dayofyear - 1) * 96 + env.current_time.hour * 4

    # Capture decision-time CI before stepping
    pre_step_ci = {}
    for name, dc in env.cluster_manager.datacenters.items():
        assert dc.ci_manager.time_step == expected_utc_idx
        assert dc.weather_manager.time_step == expected_utc_idx
        assert dc.price_manager.index == expected_utc_idx
        pre_step_ci[name] = float(dc.get_current_carbon_intensity(norm=False))

    _, reward, done, _, info = env.step([])
    assert not done
    assert reward < 0.0

    # Verify step 0 logged values match raw files at 2023-08-01 05:00 UTC AND match pre-step CI
    for i in range(1, 6):
        name = f"DC{i}"
        dc = env.cluster_manager.datacenters[name]
        loc = dc.location
        common = info["datacenter_infos"][name]["__common__"]

        ci_df = pd.read_csv(os.path.join(REPO_ROOT, f"data/carbon_intensity/{loc}/2023/{loc}_2023_hourly.csv"))
        raw_ci = float(ci_df[ci_df["Datetime (UTC)"].astype(str).str.startswith("2023-08-01 05:00")].filter(like="direct").iloc[0, 0])

        with open(os.path.join(REPO_ROOT, f"data/weather/{loc}/2023.json"), encoding="utf-8") as f:
            w = json.load(f)
        local_ts = (pd.Timestamp("2023-08-01 05:00") + pd.Timedelta(seconds=w["utc_offset_seconds"])).strftime("%Y-%m-%dT%H:%M")
        raw_temp = float(w["hourly"]["temperature_2m"][w["hourly"]["time"].index(local_ts)])

        assert abs(float(common["ci"]) - raw_ci) < 1e-6, f"{name} CI mismatch"
        assert abs(float(common["ci"]) - pre_step_ci[name]) < 1e-6, f"{name} decision vs billing CI lag"
        assert abs(float(common["weather"]) - raw_temp) < 1e-6, f"{name} weather mismatch"
        assert abs(float(common["price_USD_kwh"]) - float(common["price_USD_mwh"]) / 1000.0) < 1e-9

    # At 2023-08-01 05:00 UTC, DE-LU (DC2, 183.95 gCO2/kWh) is the true lowest-carbon DC
    dc2_info = info["datacenter_infos"]["DC2"]
    in_transit = env.cluster_manager.in_transit_tasks
    assert dc2_info["__common__"]["running_tasks"] > 0
    assert dc2_info["__common__"]["running_tasks"] + len(in_transit) == 6
    assert all(task.transmission_delay_s >= 900.0 for _, task, _ in in_transit)
    # Verify step 0 physics actually saw step 0 workload (no 1-step lag)
    assert dc2_info["agent_dc"]["dc_cpu_workload_fraction"] > 0.0
    assert abs(dc2_info["agent_bat"]["bat_avg_CI"] - float(dc2_info["__common__"]["ci"])) < 1e-6


def test_synchronized_randomize_start():
    env = _build_env(strategy="lowest_carbon", randomize_start=True)
    env.reset(seed=99)
    expected_utc_idx = (env.current_time.dayofyear - 1) * 96 + env.current_time.hour * 4
    for dc in env.cluster_manager.datacenters.values():
        assert dc.ci_manager.time_step == expected_utc_idx
        assert dc.weather_manager.time_step == expected_utc_idx
        assert dc.price_manager.index == expected_utc_idx


def test_rl_and_rbc_unified_delay_and_defer_reward_no_hacking():
    # Compare RL executing all tasks locally vs RBC Local Only on step 0
    env_rbc = _build_env(strategy="local_only")
    env_rbc.reset(seed=123)
    _, _, _, _, info_rbc = env_rbc.step([])

    env_rl = _build_env(strategy="manual_rl", single_action_mode=False, disable_defer=False)
    env_rl.reset(seed=123)
    # Action = origin_dc_id (1-indexed) sends every task to its own origin DC
    actions_local = [t.origin_dc_id for t in env_rl.current_tasks]
    _, rew_local, _, _, info_rl = env_rl.step(actions_local)

    # Both RBC and RL must schedule tasks immediately on step 0 (no forced 15-min RL delay)
    rbc_running = sum(d["__common__"]["running_tasks"] for d in info_rbc["datacenter_infos"].values())
    rl_running = sum(d["__common__"]["running_tasks"] for d in info_rl["datacenter_infos"].values())
    assert rbc_running == 6
    assert rl_running == 6
    assert abs(info_rbc["total_energy_kwh_this_step"] - info_rl["total_energy_kwh_this_step"]) < 1e-6
    assert abs(info_rbc["total_emissions_kg_this_step"] - info_rl["total_emissions_kg_this_step"]) < 1e-6

    # Deferring all tasks must still incur real physical baseline DC cost/carbon (not 0.0 reward hacking)
    env_defer = _build_env(strategy="manual_rl", single_action_mode=False, disable_defer=False)
    env_defer.reset(seed=123)
    _, rew_defer, _, _, _ = env_defer.step([0] * len(env_defer.current_tasks))
    assert rew_defer < 0.0


def test_price_dataset_alignment_and_cl_sic_timezone():
    """Verify US-CAL-CISO UTC alignment, AU-NSW AUD->USD + AEST fix, and CL-SIC timezone=-3."""
    from pathlib import Path
    import yaml
    root = Path(REPO_ROOT)

    with open(root / "configs/env/datacenters.yaml", "r", encoding="utf-8") as f:
        dc_cfg = yaml.safe_load(f)["datacenters"]
    cl_cfg = next(d for d in dc_cfg if d["location"] == "CL-SIC")
    assert cl_cfg["timezone_shift"] == -3

    # 1. US-CAL-CISO 2023 price diurnal profile should align with CI (solar midday trough)
    ci_ca = pd.read_csv(root / "data/carbon_intensity/US-CAL-CISO/2023/US-CAL-CISO_2023_hourly.csv")
    pr_ca = pd.read_csv(root / "data/electricity_prices/standardized/US-CAL-CISO/2023/US-CAL-CISO_electricity_prices_2023.csv")
    assert len(pr_ca) == 8760 and pr_ca["Price (USD/MWh)"].isna().sum() == 0
    ts = pd.to_datetime(ci_ca["Datetime (UTC)"], utc=True)
    ci_prof = ci_ca["Carbon Intensity gCO₂eq/kWh (direct)"].groupby(ts.dt.hour).mean()
    pr_c = pr_ca["Price (USD/MWh)"].clip(pr_ca["Price (USD/MWh)"].quantile(0.02), pr_ca["Price (USD/MWh)"].quantile(0.98))
    pr_prof = pr_c.groupby(ts.dt.hour).mean()
    r0_ca = float(np.corrcoef(ci_prof.values, pr_prof.values)[0, 1])
    assert r0_ca > 0.65, f"US-CAL-CISO lag=0 CI-price correlation too low: {r0_ca:.3f}"
    # Midday solar trough in UTC should be around 19:00-21:00 UTC (12:00-14:00 local)
    assert int(pr_prof.idxmin()) in (19, 20, 21)

    # 2. AU-NSW 2023 price should be converted from AUD to USD (rate 0.63056) and aligned to AEST (UTC+10)
    au_proc = pd.read_csv(root / "data/electricity_prices/processed/AU-NSW/2023/AU-NSW_electricity_prices_2023.csv")
    assert "Price (AUD/MWh)" in au_proc.columns
    au_std = pd.read_csv(root / "data/electricity_prices/standardized/AU-NSW/2023/AU-NSW_electricity_prices_2023.csv")
    assert len(au_std) == 8760 and au_std["Price (USD/MWh)"].isna().sum() == 0
    # 2023-01-01 00:00 UTC corresponds to 2023-01-01 10:00 AEST (rolling mean of 09:00 and 10:00 AEST * 0.63056)
    au_proc["dt"] = pd.to_datetime(au_proc["Datetime"])
    au_proc = au_proc.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    p9 = float(au_proc.loc[au_proc["dt"] == pd.Timestamp("2023-01-01 09:00:00"), "Price (AUD/MWh)"].iloc[0])
    p10 = float(au_proc.loc[au_proc["dt"] == pd.Timestamp("2023-01-01 10:00:00"), "Price (AUD/MWh)"].iloc[0])
    expected_usd = 0.5 * (p9 + p10) * 0.63056
    actual_usd = float(au_std.loc[0, "Price (USD/MWh)"])
    assert np.isclose(actual_usd, expected_usd, atol=1e-4)


def test_p1_same_step_overcommit_vs_reservation_and_sla_multiplier():
    """Verify P1/P2/P4: unreserved LC overcommits within a step, reserved LC spills, timing & sla_multiplier work."""
    # Construct a tight-capacity 5-DC cluster (1/5 capacity) on step 0 where multiple tasks arrive
    sim_cfg = copy.deepcopy(load_yaml(os.path.join(REPO_ROOT, "configs/env/sim_config.yaml"))["simulation"])
    dc_cfg = copy.deepcopy(load_yaml(os.path.join(REPO_ROOT, "configs/env/datacenters.yaml"))["datacenters"])
    reward_cfg = copy.deepcopy(load_yaml(os.path.join(REPO_ROOT, "configs/env/reward_config.yaml"))["reward"])

    # Shrink DC2 (lowest CI at 2023-08-01 05:00 UTC) so only a subset of step-0 tasks fit
    for d in dc_cfg:
        if d["dc_id"] == 2:
            d["total_cores"] = 100
            d["total_gpus"] = 5
            d["total_mem"] = 200

    start = pd.Timestamp(datetime.datetime(2023, 8, 1, 5, 0, tzinfo=datetime.timezone.utc))
    end = start + datetime.timedelta(days=1)

    def _run_one_step(strategy, sla_mult=2.5):
        cfg_copy = copy.deepcopy(dc_cfg)
        sc = copy.deepcopy(sim_cfg)
        sc["strategy"] = strategy
        sc["duration_days"] = 1
        sc["shuffle_datacenters"] = False
        sc["randomize_start"] = False
        sc["weather_noise"] = False
        cluster = DatacenterClusterManager(
            config_list=cfg_copy,
            simulation_year=2023,
            init_day=start.dayofyear - 1,
            init_hour=5,
            strategy=strategy,
            tasks_file_path=os.path.join(REPO_ROOT, sc["workload_path"]),
            shuffle_datacenter_order=False,
            cloud_provider=sc["cloud_provider"],
            randomize_start=False,
            weather_noise=False,
            workload_scale=5,
            sla_multiplier=sla_mult,
        )
        env = TaskSchedulingEnv(
            cluster_manager=cluster,
            start_time=start,
            end_time=end,
            reward_fn=CompositeReward(components=reward_cfg["components"], normalize=False),
            sim_config=sc,
        )
        env.reset(seed=123)
        _, _, _, _, info = env.step([])
        return env, info

    env_unres, info_unres = _run_one_step("lowest_carbon", sla_mult=2.5)
    env_res, info_res = _run_one_step("lowest_carbon_reserved", sla_mult=2.5)

    dc2_unres_routed = len(info_unres["task_distribution"].get("DC2", []))
    dc2_res_routed = len(info_res["task_distribution"].get("DC2", []))
    # Unreserved LC sends ALL fitting tasks to DC2 simultaneously, causing pending backlog;
    # Reserved LC deducts virtual capacity and spills excess tasks to other DCs!
    assert dc2_unres_routed > dc2_res_routed
    assert info_unres["datacenter_infos"]["DC2"]["__common__"]["pending_tasks"] > info_res["datacenter_infos"]["DC2"]["__common__"]["pending_tasks"]

    # Verify sla_multiplier=2.5 and queue_arrival_time were set
    sample_tasks = [t for lst in info_res["task_distribution"].values() for t in lst]
    assert len(sample_tasks) > 0
    assert all(abs(t.sla_multiplier - 2.5) < 1e-9 for t in sample_tasks)
    assert any(t.queue_arrival_time == start for t in sample_tasks)


def test_p5_real_wet_bulb_and_2024_leap_year_alignment():
    """Verify P5: real psychrolib wet-bulb temperature and 2024 leap-year alignment in March & December."""
    import psychrolib as psy
    psy.SetUnitSystem(psy.SI)

    sim_cfg = copy.deepcopy(load_yaml(os.path.join(REPO_ROOT, "configs/env/sim_config.yaml"))["simulation"])
    dc_cfg = copy.deepcopy(load_yaml(os.path.join(REPO_ROOT, "configs/env/datacenters.yaml"))["datacenters"])
    reward_cfg = copy.deepcopy(load_yaml(os.path.join(REPO_ROOT, "configs/env/reward_config.yaml"))["reward"])

    for (yr, mo, dy, hr) in [(2024, 3, 15, 5), (2024, 12, 30, 5)]:
        start = pd.Timestamp(datetime.datetime(yr, mo, dy, hr, 0, tzinfo=datetime.timezone.utc))
        end = start + datetime.timedelta(days=1)
        sc = copy.deepcopy(sim_cfg)
        sc.update({"year": yr, "month": mo, "init_day": dy, "init_hour": hr, "duration_days": 1, "strategy": "local_only"})
        cluster = DatacenterClusterManager(
            config_list=copy.deepcopy(dc_cfg),
            simulation_year=yr,
            init_day=start.dayofyear - 1,
            init_hour=hr,
            strategy="local_only",
            tasks_file_path=os.path.join(REPO_ROOT, sc["workload_path"]),
            shuffle_datacenter_order=False,
            cloud_provider=sc["cloud_provider"],
            randomize_start=False,
            weather_noise=False,
        )
        env = TaskSchedulingEnv(
            cluster_manager=cluster,
            start_time=start,
            end_time=end,
            reward_fn=CompositeReward(components=reward_cfg["components"], normalize=False),
            sim_config=sc,
        )
        env.reset(seed=123)
        expected_idx = (start.dayofyear - 1) * 96 + hr * 4
        _, _, _, _, info = env.step([])

        ts_str = start.strftime("%Y-%m-%d %H:%M")
        for i in range(1, 6):
            name = f"DC{i}"
            dc = env.cluster_manager.datacenters[name]
            loc = dc.location
            common = info["datacenter_infos"][name]["__common__"]

            # Leap year Time_Manager must have 366 days
            assert dc.t_m.days_in_year == 366
            assert dc.ci_manager.time_step == (expected_idx + 1) % (8784 * 4)
            assert dc.weather_manager.time_step == (expected_idx + 1) % (8784 * 4)
            assert dc.price_manager.index == (expected_idx + 1) % (8784 * 4)

            ci_df = pd.read_csv(os.path.join(REPO_ROOT, f"data/carbon_intensity/{loc}/{yr}/{loc}_{yr}_hourly.csv"))
            raw_ci = float(ci_df[ci_df["Datetime (UTC)"].astype(str).str.startswith(ts_str)].filter(like="direct").iloc[0, 0])

            pr_df = pd.read_csv(os.path.join(REPO_ROOT, f"data/electricity_prices/standardized/{loc}/{yr}/{loc}_electricity_prices_{yr}.csv"))
            raw_pr = float(pr_df[pr_df["Datetime (UTC)"].astype(str).str.startswith(ts_str)]["Price (USD/MWh)"].iloc[0])

            with open(os.path.join(REPO_ROOT, f"data/weather/{loc}/{yr}.json"), encoding="utf-8") as f:
                w = json.load(f)
            local_ts = (start.tz_localize(None) + pd.Timedelta(seconds=w["utc_offset_seconds"])).strftime("%Y-%m-%dT%H:%M")
            h_idx = w["hourly"]["time"].index(local_ts)
            raw_temp = float(w["hourly"]["temperature_2m"][h_idx])
            raw_rh = float(w["hourly"]["relative_humidity_2m"][h_idx]) / 100.0
            raw_elev = float(w.get("elevation", 27.0))
            expected_wb = psy.GetTWetBulbFromRelHum(raw_temp, max(0.01, min(1.0, raw_rh)), psy.GetStandardAtmPressure(raw_elev))

            assert abs(float(common["ci"]) - raw_ci) < 1e-6, f"{name} {ts_str} CI mismatch"
            assert abs(float(common["weather"]) - raw_temp) < 1e-6, f"{name} {ts_str} temp mismatch"
            assert abs(float(dc.dc_env.wet_bulb) - expected_wb) < 1e-4, f"{name} {ts_str} wet_bulb mismatch"
            # Verify raw price aligns (modulo IQR clipping)
            if 10.0 < raw_pr < 150.0:
                assert abs(float(common["price_USD_mwh"]) - raw_pr) < 1e-4, f"{name} {ts_str} price mismatch"


def test_calibrated_physics_mode_fixes_h1_h3_and_i1_i2():
    """Verify physics_mode='calibrated' fixes Bugs H1-H3 (HVAC) and I1-I2 (phantom GPUs & idle CPU overpower)."""
    sim_cfg = copy.deepcopy(load_yaml(os.path.join(REPO_ROOT, "configs/env/sim_config.yaml"))["simulation"])
    dc_cfg = copy.deepcopy(load_yaml(os.path.join(REPO_ROOT, "configs/env/datacenters.yaml"))["datacenters"])

    cluster_cal = DatacenterClusterManager(
        config_list=copy.deepcopy(dc_cfg),
        simulation_year=2023,
        init_day=0,
        init_hour=5,
        strategy="local_only",
        tasks_file_path=os.path.join(REPO_ROOT, sim_cfg["workload_path"]),
        shuffle_datacenter_order=False,
        cloud_provider=sim_cfg["cloud_provider"],
        randomize_start=False,
        weather_noise=False,
        physics_mode="calibrated",
    )

    dw_per_gpu = {}
    dw_gpu_only = {}
    for dn, dc in cluster_cal.datacenters.items():
        dc_env = dc.dc_env
        dc_env.set_ambient_temp(20.0, 15.0)
        dc_env.update_workloads(0.0, 0.0, 0.0)
        _, _, _, _, info_idle = dc_env.step(22.0)
        gpu_idle = float(sum(dc_env.rackwise_gpu_pwr))

        dc_env.update_workloads(1.0, 1.0, 1.0)
        _, _, _, _, info_full = dc_env.step(22.0)

        dc_env.update_workloads(0.0, 0.0, 0.10)
        _, _, _, _, info_g10 = dc_env.step(22.0)
        gpu_g10 = float(sum(dc_env.rackwise_gpu_pwr))

        it_idle = info_idle["dc_ITE_total_power_kW"] * 1e3
        it_full = info_full["dc_ITE_total_power_kW"] * 1e3
        it_g10 = info_g10["dc_ITE_total_power_kW"] * 1e3

        # Bug I2 fixed: idle IT is realistic (<25% of full load, not >50% from +0.05 CPU overpower)
        assert it_idle < 0.25 * it_full, f"{dc.location} idle IT too high: {it_idle:.1f} vs full {it_full:.1f}"
        dw_per_gpu[dc.location] = (it_g10 - it_idle) / (0.10 * dc.total_gpus)
        dw_gpu_only[dc.location] = (gpu_g10 - gpu_idle) / (0.10 * dc.total_gpus)

    # Bug I1 fixed: pure GPU marginal W/logical GPU is identical (<0.1% spread), total IT incl. chassis fan <6% (vs 700% legacy!)
    g_vals = list(dw_gpu_only.values())
    assert (max(g_vals) - min(g_vals)) / max(g_vals) < 1e-3, f"GPU power per logical GPU mismatch: {dw_gpu_only}"
    vals = list(dw_per_gpu.values())
    rel_spread = (max(vals) - min(vals)) / max(vals)
    assert rel_spread < 0.06, f"Phantom GPU bug still present: {dw_per_gpu}"

    # Bugs H1-H3 fixed: First-Law Q_crac == P_IT, realistic PUE in [1.10, 1.65], monotonic chiller vs T_amb
    dc1_env = cluster_cal.datacenters["DC1"].dc_env
    dc1_env.update_workloads(0.5, 0.5, 0.5)
    comp_by_t = {}
    for t_amb, t_wb in [(4.0, 1.0), (15.0, 11.0), (25.0, 20.0), (35.0, 28.0)]:
        dc1_env.set_ambient_temp(t_amb, t_wb)
        _, _, _, _, info = dc1_env.step(22.0)
        it_kw = info["dc_ITE_total_power_kW"]
        tot_kw = info["dc_total_power_kW"]
        pue = tot_kw / it_kw
        assert abs(dc1_env.CRAC_Cooling_load - it_kw * 1e3) < 1e-3, "First-Law Q_crac == P_IT violated"
        assert 1.10 <= pue <= 1.65, f"Unrealistic calibrated PUE={pue:.3f} at T_amb={t_amb}"
        comp_by_t[t_amb] = info["dc_Compressor_total_power_kW"]

    assert comp_by_t[4.0] == 0.0
    assert comp_by_t[35.0] > comp_by_t[25.0] > comp_by_t[15.0] > comp_by_t[4.0]


def test_capacity_scale_deep_copy_and_paper_config():
    """Verify DatacenterClusterManager(capacity_scale=...) deep-copies without mutating dc_cfg and sim_config_paper.yaml matches main setting."""
    paper_cfg = load_yaml(os.path.join(REPO_ROOT, "configs/env/sim_config_paper.yaml"))["simulation"]
    assert paper_cfg["capacity_scale"] == 1.0
    assert paper_cfg["workload_scale"] == 5
    assert paper_cfg["physics_mode"] == "calibrated"
    assert paper_cfg["sla_multiplier"] == 4.0
    assert paper_cfg["sla_multiplier_spatial_control"] == 1.5

    dc_cfg = load_yaml(os.path.join(REPO_ROOT, "configs/env/datacenters.yaml"))["datacenters"]
    orig_snapshot = copy.deepcopy(dc_cfg)

    cluster_scaled = DatacenterClusterManager(
        config_list=dc_cfg,
        simulation_year=2023,
        init_day=0,
        init_hour=5,
        strategy="local_only",
        tasks_file_path=os.path.join(REPO_ROOT, paper_cfg["workload_path"]),
        shuffle_datacenter_order=False,
        cloud_provider=paper_cfg["cloud_provider"],
        randomize_start=False,
        weather_noise=False,
        workload_scale=1,
        sla_multiplier=4.0,
        physics_mode="calibrated",
        capacity_scale=0.333,
    )
    # Input dc_cfg must NOT be mutated
    assert dc_cfg == orig_snapshot
    assert cluster_scaled.capacity_scale == 0.333
    # Verify scaled capacities (CL-SIC 300 GPUs -> 100 GPUs > max task 95.96 GPUs)
    assert cluster_scaled.datacenters["DC1"].total_gpus == 333
    assert cluster_scaled.datacenters["DC3"].total_gpus == 100
    assert cluster_scaled.datacenters["DC5"].total_gpus == 100




