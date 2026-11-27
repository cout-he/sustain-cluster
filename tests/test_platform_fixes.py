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

