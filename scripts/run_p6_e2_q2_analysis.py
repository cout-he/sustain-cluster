"""P6 (Dynamic HVAC Physics Audit & mPUE Surface) + E2 (Q2 Empirical Verification).

Performs:
  1. P6 Physics Audit & Offline mPUE Surface across ambient temperatures and load levels:
     - Model A: Unmodified SustainCluster HVAC physics (`datacenter_model.py`)
     - Model B: Thermodynamically calibrated HVAC (First-Law Q_crac = P_IT, Carnot-consistent
       chiller COP + air-side economizer + realistic 3% CT fan electrical rating, PUE ~1.12-1.65)
  2. E2 Q2 Verification across 12 monthly 7-day windows in 2023 + 4 seasonal windows in 2024:
     - Quantifies Top-1 rank flip rate between CI-only and Effective Carbon (CI * mPUE),
       both overall and filtered to meaningful flips (>5% and >10% effective carbon gap),
       plus full Regret distribution.
     - Paired closed-loop simulation comparison (with 95% block-bootstrap CIs across windows):
         * Local Only
         * LC (Step-Res)                 [CI-only with same-step capacity reservation]
         * ECI (Step-Res, CI*mPUE)       [Effective carbon intensity = CI * marginal PUE]
         * MargCO2 (Step-Res, CI*dP_tot) [Full marginal carbon = CI * incremental total power]
     - Evaluates BOTH Model A (Original HVAC) and Model B (Calibrated HVAC) side-by-side to
       rigorously test whether Q2 is a universal physical phenomenon or a platform-specific artifact.

Usage:
    python scripts/run_p6_e2_q2_analysis.py
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import datetime
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import envs.sustaindc.datacenter_model as DM
from envs.task_scheduling_env import TaskSchedulingEnv
from rewards.predefined.composite_reward import CompositeReward
from simulation.cluster_manager import DatacenterClusterManager
from utils.config_loader import load_yaml
from utils.make_envs import make_dc_env
from utils.task_assignment_strategies import DistributeLowestCarbonReserved


# ==============================================================================
# Thermodynamically Calibrated HVAC Model (Model B) for Sensitivity / Ground-Truth
# ==============================================================================
def calibrated_hvac_power_w(it_power_w: float, it_rated_w: float, ambient_temp_c: float, wet_bulb_c: float):
    """
    Thermodynamically consistent DC cooling & power-overhead model (First-Law compliant):
      - Q_thermal = P_IT (100% IT electrical power converted to heat)
      - Power distribution / UPS loss: 8% of P_IT (typical Tier-3 datacenter)
      - Air-side / water-side free-cooling economizer when T_amb <= 10 C (fan-only cooling, ~4-7% of IT)
      - Mechanical chiller when T_amb > 10 C with Carnot-consistent COP degrading with wet-bulb temp
        and quadratic part-load curve (PLR = P_IT / P_IT_rated)
      - Cooling tower fan rated at 3% of rated thermal load, scaling cubically with heat-rejection airflow

    Yields textbook PUE range: ~1.12-1.18 in cold climates (DE/CL winter) up to ~1.52-1.70 in hot/humid SG/CA summer.
    """
    if it_power_w <= 0.0:
        return 0.0, 0.0, 0.0

    # 1. Fixed electrical overhead (UPS + PDU + lighting)
    ups_pdu_w = 0.08 * it_power_w

    # 2. First-Law thermal load
    q_load_w = it_power_w
    plr = float(np.clip(it_power_w / max(it_rated_w, 1.0), 0.05, 1.0))

    # 3. Economizer blending factor: 1.0 (full free cooling) at T_amb <= 10C -> 0.0 (full mechanical) at T_amb >= 22C
    econ_frac = float(np.clip((22.0 - ambient_temp_c) / 12.0, 0.0, 1.0))
    mech_frac = 1.0 - econ_frac

    # Economizer fan power (scales with load^2.2)
    econ_fan_w = econ_frac * (0.04 + 0.06 * (plr ** 2.2)) * it_power_w

    # 4. Mechanical chiller power: Carnot-consistent COP degrades with wet-bulb temp
    # Condenser approach: T_cond = T_wb + 8 C, evaporator: T_evap = 7 C
    t_evap_k = 7.0 + 273.15
    t_cond_c = max(15.0, wet_bulb_c + 8.0)
    delta_t_lift = max(8.0, t_cond_c - 7.0)
    # Realistic centrifugal chiller achieves ~50% of Carnot COP, bounded to [2.4, 6.5]
    cop_full = float(np.clip(0.50 * (t_evap_k / delta_t_lift), 2.4, 6.5))
    # Part-load efficiency penalty (non-linear: best efficiency near 50-70% PLR, rises at high PLR)
    plr_mult = 0.85 + 0.15 * plr + 0.35 * (plr ** 2)
    cop_eff = cop_full / plr_mult
    chiller_w = mech_frac * (q_load_w / cop_eff)

    # 5. Cooling tower fan + pumps: rated at 3% of rated IT thermal load, cubic in rejected heat / delta-T
    ct_rated_fan_w = 0.03 * max(it_rated_w, 1.0)
    ct_approach_scale = float(np.clip(25.0 / max(45.0 - wet_bulb_c, 8.0), 0.4, 2.5))
    ct_airflow_ratio = float(np.clip(plr * ct_approach_scale, 0.0, 1.25))
    ct_fan_w = mech_frac * ct_rated_fan_w * (ct_airflow_ratio ** 3)
    pumps_w = (0.015 + 0.020 * mech_frac) * it_power_w

    total_hvac_w = ups_pdu_w + econ_fan_w + chiller_w + ct_fan_w + pumps_w
    return total_hvac_w, chiller_w, ct_fan_w


_TASKS_DF_CACHE = {}
_TASKS_BY_TS_CACHE = {}


def _get_cached_tasks_df(tasks_file_path: str) -> pd.DataFrame:
    if tasks_file_path not in _TASKS_DF_CACHE:
        df = pd.read_pickle(tasks_file_path)
        df["interval_15m"] = df["interval_15m"].dt.tz_convert("UTC")
        _TASKS_DF_CACHE[tasks_file_path] = df
        # Pre-index by UTC timestamp for O(1) lookup across 200+ benchmark episodes
        ts_map = {}
        for idx, ts in enumerate(df["interval_15m"]):
            if ts not in ts_map:
                ts_map[ts] = df.iloc[idx]
        _TASKS_BY_TS_CACHE[tasks_file_path] = ts_map
    return _TASKS_DF_CACHE[tasks_file_path]


def _fast_get_tasks_for_timestep(self, current_time):
    from utils.workload_utils import extract_tasks_from_row
    if self.tasks is None:
        return []
    adjusted_time = current_time.replace(year=2020)
    ts_map = _TASKS_BY_TS_CACHE.get(getattr(self, "_cached_tasks_path", ""), None)
    if ts_map is not None:
        row = ts_map.get(adjusted_time, None)
        if row is None:
            return []
        return extract_tasks_from_row(
            row,
            scale=self.workload_scale,
            datacenter_configs=self.get_config_list(),
            current_time_utc=current_time,
            logger=self.logger,
            task_scale=self.task_scale,
            group_size=1,
            sla_multiplier=self.sla_multiplier,
        )
    return DatacenterClusterManager._orig_get_tasks_for_timestep(self, current_time)


def eval_dc_power_stateless(dc, cpu_frac: float, gpu_frac: float, mem_frac: float,
                            ambient_temp: float, wet_bulb: float, crac_setpoint: float = 22.0,
                            hvac_mode: str = "original"):
    """Exact stateless evaluation of (IT_kW, HVAC_kW, Comp_kW, CT_Fan_kW, Total_kW) for a SustainDC instance."""
    dc_env = dc.dc_env
    cfg = dc_env.DC_Config
    dc_model = dc_env.dc
    num_racks = len(dc_model.racks_list)
    rack = dc_model.racks_list[0]

    cpu_pct = float(np.clip(cpu_frac, 0.0, 1.0)) * 100.0
    gpu_pct = float(np.clip(gpu_frac, 0.0, 1.0)) * 100.0 if dc_env.has_gpus else 0.0
    mem_pct = float(np.clip(mem_frac, 0.0, 1.0)) * 100.0

    rack_supply_approach_temp = rack.clamp_supply_approach_temp(dc_model.rack_supply_approach_temp_list[0])
    rack_inlet_temp = rack_supply_approach_temp + crac_setpoint

    rack_cpu_pwr, rack_fan_pwr, rack_gpu_pwr = rack.compute_instantaneous_pwr_vecd(
        inlet_temp=rack_inlet_temp,
        ITE_load_pct=cpu_pct,
        GPU_load_pct=gpu_pct,
        MEMORY_load_pct=mem_pct,
    )
    bg_mem_pwr = 0.07 * dc_model.dc_memory_GB / num_racks
    total_pwr_rack = rack_cpu_pwr + rack_fan_pwr + rack_gpu_pwr + bg_mem_pwr
    it_w = float(total_pwr_rack * num_racks)

    if hvac_mode == "original":
        fan_v = rack.get_total_rack_fan_v()
        outlet_temp = rack_inlet_temp + 1.918 * (total_pwr_rack ** 1.096) / (
            cfg.C_AIR * cfg.RHO_AIR * (fan_v ** 0.824) * 0.526
        ) - 14.01
        avg_ret = outlet_temp + float(cfg.RACK_RETURN_APPROACH_TEMP_LIST[0])
        _, ct_w, _, comp_w, _, _ = DM.calculate_HVAC_power(
            CRAC_setpoint=crac_setpoint,
            avg_CRAC_return_temp=avg_ret,
            ambient_temp=ambient_temp,
            data_center_full_load=it_w,
            DC_Config=cfg,
        )
        hvac_w = float(ct_w + comp_w)
    elif hvac_mode == "calibrated":
        if not hasattr(dc_env, "_cached_it_rated_w"):
            it_max_kw, _, _, _, _ = eval_dc_power_stateless(
                dc, 1.0, 1.0, 1.0, ambient_temp, wet_bulb, crac_setpoint=crac_setpoint, hvac_mode="original"
            )
            dc_env._cached_it_rated_w = it_max_kw * 1e3
        hvac_w, comp_w, ct_w = calibrated_hvac_power_w(it_w, dc_env._cached_it_rated_w, ambient_temp, wet_bulb)
    else:
        raise ValueError(f"Unknown hvac_mode: {hvac_mode}")

    return it_w / 1e3, hvac_w / 1e3, float(comp_w) / 1e3, float(ct_w) / 1e3, (it_w + hvac_w) / 1e3


def compute_marginal_pue_and_dptot(dc, proj_cpu: float, proj_gpu: float, proj_mem: float,
                                   d_cpu: float, d_gpu: float, d_mem: float,
                                   ambient_temp: float, wet_bulb: float, hvac_mode: str = "original"):
    """Exact finite-difference marginal PUE (dP_total / dP_IT) and dP_total (kW) for adding a task."""
    it0, _, _, _, tot0 = eval_dc_power_stateless(
        dc, proj_cpu, proj_gpu, proj_mem, ambient_temp, wet_bulb,
        crac_setpoint=getattr(dc, "current_crac_setpoint", 22.0), hvac_mode=hvac_mode
    )
    it1, _, _, _, tot1 = eval_dc_power_stateless(
        dc, proj_cpu + d_cpu, proj_gpu + d_gpu, proj_mem + d_mem, ambient_temp, wet_bulb,
        crac_setpoint=getattr(dc, "current_crac_setpoint", 22.0), hvac_mode=hvac_mode
    )
    d_it = it1 - it0
    d_tot = tot1 - tot0
    if d_it > 1e-9:
        mpue = d_tot / d_it
    else:
        # Fallback to small canonical probe if task has tiny resource increment
        eps = 0.02
        it_e, _, _, _, tot_e = eval_dc_power_stateless(
            dc, min(1.0, proj_cpu + eps), min(1.0, proj_gpu + eps), min(1.0, proj_mem + eps),
            ambient_temp, wet_bulb, crac_setpoint=getattr(dc, "current_crac_setpoint", 22.0), hvac_mode=hvac_mode
        )
        mpue = (tot_e - tot0) / max(it_e - it0, 1e-9)
    return float(mpue), float(d_tot), float(d_it)


# ==============================================================================
# Effective-Carbon & Marginal-CO2 Reservation-Aware Strategies (for E2)
# ==============================================================================
class DistributeEffectiveCarbonReserved(DistributeLowestCarbonReserved):
    """
    Same-step reservation-aware strategy routing by:
      - mode='eci':      CI_j(t) * mPUE_j(t, proj_util_j, T_amb_j, T_wb_j)      [cooling coupling ONLY]
      - mode='marg_it':  CI_j(t) * dP_IT_j(task, t)                             [IT power curve/heterogeneity ONLY]
      - mode='marg_co2': CI_j(t) * dP_total_j(task, t)                          [cooling + IT power BOTH]

    Uses per-step quantized Jacobian caching for exact, ultra-fast marginal power evaluation.
    """
    def __init__(self, mode: str = "eci", hvac_mode: str = "original", include_pending: bool = False):
        super().__init__(include_pending=include_pending)
        self.mode = mode
        self.hvac_mode = hvac_mode
        self._probe_cache = {}

    def begin_step(self, datacenters: dict):
        super().begin_step(datacenters)
        self._probe_cache.clear()

    def _get_proj_utils(self, dc):
        r_c, r_g, r_m = self._reserved.get(dc.dc_id, [0.0, 0.0, 0.0])
        u_c = np.clip((dc.total_cores - dc.available_cores + r_c) / max(dc.total_cores, 1e-9), 0.0, 1.0)
        u_g = np.clip((dc.total_gpus - dc.available_gpus + r_g) / max(dc.total_gpus, 1e-9), 0.0, 1.0)
        u_m = np.clip((dc.total_mem_GB - dc.available_mem + r_m) / max(dc.total_mem_GB, 1e-9), 0.0, 1.0)
        return float(u_c), float(u_g), float(u_m)

    def _get_local_sensitivities(self, dc, u_c: float, u_g: float, u_m: float, amb_t: float, wb_t: float):
        # Quantize to 0.5% utilization bins within each timestep
        key = (dc.dc_id, round(u_c * 200), round(u_g * 200))
        if key not in self._probe_cache:
            eps = 0.02
            sp = getattr(dc, "current_crac_setpoint", 22.0)
            it0, _, _, _, tot0 = eval_dc_power_stateless(dc, u_c, u_g, u_m, amb_t, wb_t, sp, self.hvac_mode)
            # CPU derivative
            du_c = min(eps, max(1e-4, 1.0 - u_c))
            it_c, _, _, _, tot_c = eval_dc_power_stateless(dc, min(1.0, u_c + du_c), u_g, u_m, amb_t, wb_t, sp, self.hvac_mode)
            dit_duc = (it_c - it0) / du_c
            dtot_duc = (tot_c - tot0) / du_c
            # GPU derivative
            du_g = min(eps, max(1e-4, 1.0 - u_g))
            it_g, _, _, _, tot_g = eval_dc_power_stateless(dc, u_c, min(1.0, u_g + du_g), u_m, amb_t, wb_t, sp, self.hvac_mode)
            dit_dug = (it_g - it0) / du_g
            dtot_dug = (tot_g - tot0) / du_g
            # Canonical joint mPUE
            it_j, _, _, _, tot_j = eval_dc_power_stateless(
                dc, min(1.0, u_c + eps), min(1.0, u_g + eps), min(1.0, u_m + eps), amb_t, wb_t, sp, self.hvac_mode
            )
            mpue = (tot_j - tot0) / max(it_j - it0, 1e-9)
            self._probe_cache[key] = (mpue, dit_duc, dit_dug, dtot_duc, dtot_dug)
        return self._probe_cache[key]

    def __call__(self, task, datacenters: dict, logger=None):
        if not datacenters:
            return None

        candidates = []
        for dc_name, dc in datacenters.items():
            if not self._can_reserve(dc, task):
                continue
            ci = float(dc.get_current_carbon_intensity(norm=False))
            amb_t, _, wb_t, _ = dc.weather_manager.get_current_state()
            u_c, u_g, u_m = self._get_proj_utils(dc)
            mpue, dit_duc, dit_dug, dtot_duc, dtot_dug = self._get_local_sensitivities(
                dc, u_c, u_g, u_m, float(amb_t), float(wb_t)
            )
            d_c = task.cores_req / max(dc.total_cores, 1e-9)
            d_g = task.gpu_req / max(dc.total_gpus, 1e-9)

            if self.mode == "eci":
                score = ci * mpue
            elif self.mode == "marg_it":
                d_it = max(0.0, dit_duc * d_c + dit_dug * d_g)
                score = ci * d_it
            elif self.mode == "marg_co2":
                d_tot = max(0.0, dtot_duc * d_c + dtot_dug * d_g)
                score = ci * d_tot
            else:
                raise ValueError(f"Unknown mode: {self.mode}")

            candidates.append((score, dc))

        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        _, best_dc = candidates[0]
        self._commit_reservation(best_dc, task)
        return best_dc.dc_id


# ==============================================================================
# Part 1: P6 Offline Marginal PUE Surface Scan
# ==============================================================================
def run_p6_surface_scan(dc_cfg, out_dir: Path):
    print("=== Part 1 (P6): Offline Marginal PUE Surface & HVAC Physics Audit ===", flush=True)
    c = copy.deepcopy(dc_cfg[0])  # DC1 reference
    dc_env, _ = make_dc_env(
        month=7, location=c["location"], max_bat_cap_Mw=2.0, use_ls_cpu_load=True,
        datacenter_capacity_mw=1.0, dc_config_file=c["dc_config_file"], add_cpu_usage=False,
        total_cores=c["total_cores"], total_gpus=c["total_gpus"], dc_memory_GB=c["total_mem"]
    )

    class _DummyDC:
        def __init__(self, dce):
            self.dc_env = dce
            self.current_crac_setpoint = 22.0

    dummy = _DummyDC(dc_env)
    rows = []
    temps = [-5.0, 0.0, 4.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
    utils = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9]
    for hvac_mode in ("original", "calibrated"):
        for amb in temps:
            wb = max(-10.0, amb - 4.0)  # Representative ~60% RH wet-bulb for surface scan
            for u in utils:
                it, hvac, comp, ct, tot = eval_dc_power_stateless(dummy, u, u, u, amb, wb, 22.0, hvac_mode=hvac_mode)
                mpue_both, _, _ = compute_marginal_pue_and_dptot(dummy, u, u, u, 0.05, 0.05, 0.05, amb, wb, hvac_mode=hvac_mode)
                mpue_gpu, _, _ = compute_marginal_pue_and_dptot(dummy, u, u, u, 0.0, 0.05, 0.0, amb, wb, hvac_mode=hvac_mode)
                rows.append({
                    "HVAC_Mode": hvac_mode,
                    "Amb_Temp_C": amb,
                    "WB_Temp_C": wb,
                    "Util": u,
                    "IT_kW": round(it, 2),
                    "HVAC_kW": round(hvac, 2),
                    "Comp_kW": round(comp, 2),
                    "CT_Fan_kW": round(ct, 2),
                    "Total_kW": round(tot, 2),
                    "Avg_PUE": round(tot / it, 4),
                    "mPUE_Joint": round(mpue_both, 4),
                    "mPUE_GPU": round(mpue_gpu, 4),
                })

    df_p6 = pd.DataFrame(rows)
    p6_path = out_dir / f"p6_mpue_surface_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df_p6.to_csv(p6_path, index=False)

    for mode in ("original", "calibrated"):
        sub = df_p6[(df_p6["HVAC_Mode"] == mode) & (df_p6["Amb_Temp_C"].isin([4.0, 15.0, 25.0, 35.0])) & (df_p6["Util"].isin([0.0, 0.5, 0.9]))]
        print(f"\n--- P6 Summary ({mode} HVAC, DC1) ---")
        print(sub[["Amb_Temp_C", "Util", "IT_kW", "Comp_kW", "CT_Fan_kW", "Avg_PUE", "mPUE_Joint", "mPUE_GPU"]].to_string(index=False), flush=True)
    print(f"\nSaved P6 mPUE surface CSV to: {p6_path}\n", flush=True)
    return df_p6


# ==============================================================================
# Part 2: E2 Closed-Loop Paired Evaluation + Rank-Flip / Regret Statistics
# ==============================================================================
def _scale_dc_cfg(dc_cfg, capacity_scale: float):
    scaled = []
    for d in dc_cfg:
        item = copy.deepcopy(d)
        if capacity_scale != 1.0:
            item["total_cores"] = max(100, int(round(item["total_cores"] * capacity_scale)))
            item["total_gpus"] = max(10, int(round(item["total_gpus"] * capacity_scale)))
            item["total_mem"] = max(100, int(round(item["total_mem"] * capacity_scale)))
        scaled.append(item)
    return scaled


_CLUSTER_POOL = {}


def _get_pooled_cluster(sim_cfg, dc_cfg, year, capacity_scale, tasks_path_str):
    key = (int(year), round(float(capacity_scale), 4))
    if key not in _CLUSTER_POOL:
        cluster = DatacenterClusterManager(
            config_list=_scale_dc_cfg(dc_cfg, capacity_scale),
            simulation_year=int(year),
            init_day=0,
            init_hour=5,
            strategy="local_only",
            tasks_file_path=tasks_path_str,
            shuffle_datacenter_order=False,
            cloud_provider=sim_cfg["cloud_provider"],
            logger=None,
            randomize_start=False,
            weather_noise=False,
            workload_scale=1,
            sla_multiplier=1.5,
        )
        cluster._cached_tasks_path = tasks_path_str
        _CLUSTER_POOL[key] = cluster
    return _CLUSTER_POOL[key]


def run_e2_episode(
    win_label, strat_label, strategy_key, custom_strategy_obj,
    sim_cfg, dc_cfg, reward_cfg, start_ts, duration_days, seed,
    capacity_scale, hvac_mode="original", zero_load=False, measure_flips=False
):
    end_ts = start_ts + datetime.timedelta(days=duration_days)
    num_steps = int((end_ts - start_ts).total_seconds() // (sim_cfg["timestep_minutes"] * 60))

    run_sim_cfg = dict(sim_cfg)
    run_sim_cfg["strategy"] = strategy_key
    run_sim_cfg["duration_days"] = duration_days
    run_sim_cfg["shuffle_datacenters"] = False
    run_sim_cfg["randomize_start"] = False
    run_sim_cfg["weather_noise"] = False
    run_sim_cfg["disable_defer_action"] = True
    run_sim_cfg["workload_scale"] = 1

    # Patch cluster manager's pickle loader & O(1) timestamp lookup once across all 200+ episodes
    if not hasattr(DatacenterClusterManager, "_orig_get_tasks_for_timestep"):
        DatacenterClusterManager._orig_get_tasks_for_timestep = DatacenterClusterManager.get_tasks_for_timestep
    DatacenterClusterManager._load_or_extract_tasks_file = staticmethod(_get_cached_tasks_df)
    DatacenterClusterManager.get_tasks_for_timestep = _fast_get_tasks_for_timestep

    tasks_path_str = str(REPO_ROOT / run_sim_cfg["workload_path"])
    cluster = _get_pooled_cluster(run_sim_cfg, dc_cfg, start_ts.year, capacity_scale, tasks_path_str)
    cluster.strategy = strategy_key
    if custom_strategy_obj is not None:
        cluster.strategy_map[strategy_key] = custom_strategy_obj
    cluster.tasks = None if zero_load else _get_cached_tasks_df(tasks_path_str)
    cluster.init_day = start_ts.dayofyear - 1
    cluster.init_hour = start_ts.hour

    env = TaskSchedulingEnv(
        cluster_manager=cluster,
        start_time=start_ts,
        end_time=end_ts,
        reward_fn=CompositeReward(components=reward_cfg, normalize=False),
        writer=None,
        sim_config=run_sim_cfg,
    )
    env.reset(seed=seed)

    # Track both original physical accounting AND calibrated physical accounting simultaneously!
    orig_dc_e_kwh = 0.0
    orig_it_kwh = 0.0
    orig_co2_kg = 0.0
    orig_cost_usd = 0.0

    cal_dc_e_kwh = 0.0
    cal_co2_kg = 0.0
    cal_cost_usd = 0.0

    tx_e_kwh = 0.0
    tx_co2_kg = 0.0
    tx_cost_usd = 0.0
    water_m3 = 0.0
    sla_met = 0
    sla_viol = 0

    # Flip & regret diagnostics (evaluated on both original and calibrated mPUE)
    flips_orig = {"total": 0, "any": 0, "gt5": 0, "gt10": 0, "regrets": []}
    flips_cal = {"total": 0, "any": 0, "gt5": 0, "gt10": 0, "regrets": []}

    for _ in range(num_steps):
        if measure_flips:
            # Evaluate Top-1 CI vs Top-1 (CI * mPUE) across the 5 DCs at current pre-step state
            cis = {}
            ecis_orig = {}
            ecis_cal = {}
            for dn, dc in env.cluster_manager.datacenters.items():
                ci = float(dc.get_current_carbon_intensity(norm=False))
                amb_t, _, wb_t, _ = dc.weather_manager.get_current_state()
                u_c = float(np.clip((dc.total_cores - dc.available_cores) / max(dc.total_cores, 1e-9), 0.0, 1.0))
                u_g = float(np.clip((dc.total_gpus - dc.available_gpus) / max(dc.total_gpus, 1e-9), 0.0, 1.0))
                u_m = float(np.clip((dc.total_mem_GB - dc.available_mem) / max(dc.total_mem_GB, 1e-9), 0.0, 1.0))
                mp_o, _, _ = compute_marginal_pue_and_dptot(dc, u_c, u_g, u_m, 0.02, 0.02, 0.02, float(amb_t), float(wb_t), "original")
                mp_c, _, _ = compute_marginal_pue_and_dptot(dc, u_c, u_g, u_m, 0.02, 0.02, 0.02, float(amb_t), float(wb_t), "calibrated")
                cis[dn] = ci
                ecis_orig[dn] = ci * mp_o
                ecis_cal[dn] = ci * mp_c

            best_ci_dc = min(cis, key=cis.get)
            for tracker, ecis in ((flips_orig, ecis_orig), (flips_cal, ecis_cal)):
                best_eci_dc = min(ecis, key=ecis.get)
                tracker["total"] += 1
                rel_regret = (ecis[best_ci_dc] - ecis[best_eci_dc]) / max(ecis[best_eci_dc], 1e-9)
                tracker["regrets"].append(rel_regret)
                if best_ci_dc != best_eci_dc:
                    tracker["any"] += 1
                    if rel_regret >= 0.05:
                        tracker["gt5"] += 1
                    if rel_regret >= 0.10:
                        tracker["gt10"] += 1

        _, _, done, truncated, info = env.step([])

        orig_dc_e_kwh += float(info.get("total_dc_energy_kwh", 0.0))
        orig_co2_kg += float(info.get("total_dc_emissions_kg", 0.0))
        orig_cost_usd += float(info.get("total_dc_energy_cost_usd", 0.0))
        tx_e_kwh += float(info.get("transmission_energy_total_kwh", 0.0))
        tx_co2_kg += float(info.get("transmission_emissions_total_kg", 0.0))
        tx_cost_usd += float(info.get("transmission_cost_total_usd", 0.0))

        for dn, dc_info in info.get("datacenter_infos", {}).items():
            common = dc_info.get("__common__", {})
            agent_dc = dc_info.get("agent_dc", {})
            sla = common.get("__sla__", {})
            sla_met += int(sla.get("met", 0))
            sla_viol += int(sla.get("violated", 0))
            water_m3 += float(agent_dc.get("dc_water_usage", 0.0)) / 1000.0
            it_kw = float(agent_dc.get("dc_ITE_total_power_kW", 0.0))
            orig_it_kwh += it_kw * 0.25

            # Re-evaluate calibrated HVAC power on the exact same realized (IT_kW, T_amb, T_wb)
            dc_obj = env.cluster_manager.datacenters[dn]
            if not hasattr(dc_obj.dc_env, "_cached_it_rated_w"):
                cfg = dc_obj.dc_env.DC_Config
                res_max = dc_obj.dc_env.dc.compute_datacenter_IT_load_outlet_temp(
                    ITE_load_pct_list=[100.0] * cfg.NUM_RACKS,
                    CRAC_setpoint=22.0,
                    GPU_load_pct_list=[100.0] * cfg.NUM_RACKS if dc_obj.dc_env.has_gpus else None,
                    MEMORY_load_pct_list=[100.0] * cfg.NUM_RACKS,
                )
                dc_obj.dc_env._cached_it_rated_w = float(sum(res_max[0]) + sum(res_max[1]) + sum(res_max[2]) + sum(res_max[3]))
            amb_t = float(common.get("weather", 20.0))
            wb_t = float(dc_obj.dc_env.wet_bulb)
            cal_hvac_w, _, _ = calibrated_hvac_power_w(it_kw * 1e3, dc_obj.dc_env._cached_it_rated_w, amb_t, wb_t)
            cal_e_step_kwh = (it_kw + cal_hvac_w / 1e3) * 0.25
            ci_g = float(common.get("ci", 0.0))
            pr_kwh = float(common.get("price_USD_kwh", 0.0))
            cal_dc_e_kwh += cal_e_step_kwh
            cal_co2_kg += cal_e_step_kwh * ci_g / 1000.0
            cal_cost_usd += cal_e_step_kwh * pr_kwh

        if done or truncated:
            break

    total_fin = sla_met + sla_viol
    res = {
        "Window": win_label,
        "Year": start_ts.year,
        "Month": start_ts.month,
        "Cap_Scale": round(capacity_scale, 3),
        "HVAC_Mode": hvac_mode,
        "Strategy": strat_label,
        "Orig_Total_CO2_t": round((orig_co2_kg + tx_co2_kg) / 1000.0, 3),
        "Orig_Total_E_MWh": round((orig_dc_e_kwh + tx_e_kwh) / 1000.0, 3),
        "Orig_PUE": round(orig_dc_e_kwh / max(orig_it_kwh, 1e-9), 4),
        "Orig_Cost_USD": round(orig_cost_usd + tx_cost_usd, 1),
        "Cal_Total_CO2_t": round((cal_co2_kg + tx_co2_kg) / 1000.0, 3),
        "Cal_Total_E_MWh": round((cal_dc_e_kwh + tx_e_kwh) / 1000.0, 3),
        "Cal_PUE": round(cal_dc_e_kwh / max(orig_it_kwh, 1e-9), 4),
        "Cal_Cost_USD": round(cal_cost_usd + tx_cost_usd, 1),
        "TX_CO2_t": round(tx_co2_kg / 1000.0, 3),
        "TX_Cost_USD": round(tx_cost_usd, 1),
        "Water_m3": round(water_m3, 1),
        "SLA_Viol_Pct": round(sla_viol / total_fin * 100.0, 2) if total_fin > 0 else 0.0,
    }
    if measure_flips:
        for prefix, tr in (("Orig", flips_orig), ("Cal", flips_cal)):
            n = max(tr["total"], 1)
            reg = np.asarray(tr["regrets"], dtype=float)
            res[f"{prefix}_Flip_Any_Pct"] = round(tr["any"] / n * 100.0, 2)
            res[f"{prefix}_Flip_Gt5_Pct"] = round(tr["gt5"] / n * 100.0, 2)
            res[f"{prefix}_Flip_Gt10_Pct"] = round(tr["gt10"] / n * 100.0, 2)
            res[f"{prefix}_Mean_Regret_Pct"] = round(float(np.mean(reg)) * 100.0, 2)
            res[f"{prefix}_P90_Regret_Pct"] = round(float(np.percentile(reg, 90)) * 100.0, 2)
    return res


def bootstrap_ci_mean(values, n_boot=5000, seed=42):
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def _run_e2_window_task(args_tuple):
    win_label, start_ts_iso, cap_scale, sim_cfg, dc_cfg, reward_cfg, days, seed = args_tuple
    os.chdir(REPO_ROOT)
    start_ts = pd.Timestamp(start_ts_iso)
    # 0-load idle baseline for controllable CO2 accounting
    idle = run_e2_episode(
        win_label, "Idle", "local_only", None, sim_cfg, dc_cfg, reward_cfg,
        start_ts, days, seed, cap_scale, hvac_mode="original", zero_load=True
    )

    configs = [
        ("Local Only",            "local_only",            None,                                                            "original",   False),
        ("LC (Step-Res)",         "lowest_carbon_reserved", None,                                                           "original",   True),
        ("ECI-Orig (CI*mPUE)",    "eci_orig",              DistributeEffectiveCarbonReserved("eci", "original"),            "original",   False),
        ("MargIT (CI*dP_IT)",     "mit_only",              DistributeEffectiveCarbonReserved("marg_it", "calibrated"),      "calibrated", False),
        ("MargCO2-Orig (CI*dP)",  "mco2_orig",             DistributeEffectiveCarbonReserved("marg_co2", "original"),       "original",   False),
        ("ECI-Cal (CI*mPUE)",     "eci_cal",               DistributeEffectiveCarbonReserved("eci", "calibrated"),          "calibrated", False),
        ("MargCO2-Cal (CI*dP)",   "mco2_cal",              DistributeEffectiveCarbonReserved("marg_co2", "calibrated"),     "calibrated", False),
    ]
    win_rows = {}
    rows_out = []
    for s_label, s_key, s_obj, h_mode, do_flip in configs:
        r = run_e2_episode(
            win_label, s_label, s_key, s_obj, sim_cfg, dc_cfg, reward_cfg,
            start_ts, days, seed, cap_scale, hvac_mode=h_mode, zero_load=False, measure_flips=do_flip
        )
        r["Orig_Ctrl_CO2_t"] = round(r["Orig_Total_CO2_t"] - idle["Orig_Total_CO2_t"], 3)
        r["Cal_Ctrl_CO2_t"] = round(r["Cal_Total_CO2_t"] - idle["Cal_Total_CO2_t"], 3)
        win_rows[s_label] = r
        rows_out.append(r)

    lc = win_rows["LC (Step-Res)"]
    eo = win_rows["ECI-Orig (CI*mPUE)"]
    mi = win_rows["MargIT (CI*dP_IT)"]
    mo = win_rows["MargCO2-Orig (CI*dP)"]
    ec = win_rows["ECI-Cal (CI*mPUE)"]
    mc = win_rows["MargCO2-Cal (CI*dP)"]
    msg = (
        f"[{win_label} cap={cap_scale}] "
        f"Flip(Orig): any={lc['Orig_Flip_Any_Pct']:5.1f}% >5%={lc['Orig_Flip_Gt5_Pct']:5.1f}% >10%={lc['Orig_Flip_Gt10_Pct']:5.1f}% (reg={lc['Orig_Mean_Regret_Pct']:4.1f}%) | "
        f"Flip(Cal): any={lc['Cal_Flip_Any_Pct']:5.1f}% >5%={lc['Cal_Flip_Gt5_Pct']:5.1f}% >10%={lc['Cal_Flip_Gt10_Pct']:5.1f}% (reg={lc['Cal_Mean_Regret_Pct']:4.1f}%) | "
        f"OrigCtrl: LC={lc['Orig_Ctrl_CO2_t']:5.2f} ECI={eo['Orig_Ctrl_CO2_t']:5.2f} dP={mo['Orig_Ctrl_CO2_t']:5.2f} | "
        f"CalCtrl: LC={lc['Cal_Ctrl_CO2_t']:5.2f} ECI={ec['Cal_Ctrl_CO2_t']:5.2f} mIT={mi['Cal_Ctrl_CO2_t']:5.2f} dP={mc['Cal_Ctrl_CO2_t']:5.2f}"
    )
    return win_label, cap_scale, rows_out, msg


def run_e2_verification(sim_cfg, dc_cfg, reward_cfg, out_dir: Path, days=7, seed=123, workers=8):
    print(f"=== Part 2 (E2): Q2 Seasonal & Cross-Year Verification (12x 2023 + 4x 2024, workers={workers}) ===", flush=True)
    t_start = time.perf_counter()

    # 12 monthly windows in 2023 + 4 seasonal windows in leap year 2024
    windows = [(f"2023-{m:02d}", pd.Timestamp(datetime.datetime(2023, m, 1, 5, 0, tzinfo=datetime.timezone.utc))) for m in range(1, 13)]
    windows += [(f"2024-{m:02d}", pd.Timestamp(datetime.datetime(2024, m, 1, 5, 0, tzinfo=datetime.timezone.utc))) for m in (1, 4, 7, 10)]

    cap_scales = [1.0, 0.2]  # Light (1x) and Heavy (1/5 capacity)
    all_rows = []

    task_list = [
        (win_label, start_ts.isoformat(), cap_scale, sim_cfg, dc_cfg, reward_cfg, days, seed)
        for cap_scale in cap_scales
        for win_label, start_ts in windows
    ]

    if workers <= 1:
        for t in task_list:
            _, _, rows_out, msg = _run_e2_window_task(t)
            all_rows.extend(rows_out)
            print(msg, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_e2_window_task, t) for t in task_list]
            for fut in as_completed(futs):
                _, _, rows_out, msg = fut.result()
                all_rows.extend(rows_out)
                print(msg, flush=True)

    df = pd.DataFrame(all_rows)
    df = df.sort_values(["Cap_Scale", "Window", "Strategy"], ascending=[False, True, True]).reset_index(drop=True)
    e2_path = out_dir / f"e2_q2_seasonal_verification_{days}d_seed{seed}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(e2_path, index=False)

    print(f"\n=== E2 Paired Summary Across All {len(windows)} Windows (with 95% Bootstrap CIs) ===")
    for cap_scale in cap_scales:
        print(f"\n>>> Capacity Scale = {cap_scale} <<<")
        sub = df[df["Cap_Scale"] == round(cap_scale, 3)]
        lc_df = sub[sub["Strategy"] == "LC (Step-Res)"].set_index("Window")
        loc_df = sub[sub["Strategy"] == "Local Only"].set_index("Window")

        # Flip summary
        for pref in ("Orig", "Cal"):
            m_any, lo_a, hi_a = bootstrap_ci_mean(lc_df[f"{pref}_Flip_Any_Pct"])
            m_5, lo_5, hi_5 = bootstrap_ci_mean(lc_df[f"{pref}_Flip_Gt5_Pct"])
            m_10, lo_10, hi_10 = bootstrap_ci_mean(lc_df[f"{pref}_Flip_Gt10_Pct"])
            m_r, lo_r, hi_r = bootstrap_ci_mean(lc_df[f"{pref}_Mean_Regret_Pct"])
            print(
                f"  [{pref} HVAC] Rank Flip Any={m_any:.1f}% [{lo_a:.1f}, {hi_a:.1f}], "
                f">5%={m_5:.1f}% [{lo_5:.1f}, {hi_5:.1f}], >10%={m_10:.1f}% [{lo_10:.1f}, {hi_10:.1f}], "
                f"Mean Regret={m_r:.2f}% [{lo_r:.2f}, {hi_r:.2f}]"
            )

        # Paired controllable CO2 & energy reductions vs LC (Step-Res)
        pairs = [
            ("Orig", "ECI-Orig (CI*mPUE)"),
            ("Orig", "MargIT (CI*dP_IT)"),
            ("Orig", "MargCO2-Orig (CI*dP)"),
            ("Cal",  "ECI-Cal (CI*mPUE)"),
            ("Cal",  "MargIT (CI*dP_IT)"),
            ("Cal",  "MargCO2-Cal (CI*dP)"),
        ]
        for pref, strat in pairs:
            st_df = sub[sub["Strategy"] == strat].set_index("Window").loc[lc_df.index]
            d_ctrl_pct = (st_df[f"{pref}_Ctrl_CO2_t"] - lc_df[f"{pref}_Ctrl_CO2_t"]) / lc_df[f"{pref}_Ctrl_CO2_t"].clip(lower=1e-6) * 100.0
            d_tot_pct = (st_df[f"{pref}_Total_CO2_t"] - lc_df[f"{pref}_Total_CO2_t"]) / lc_df[f"{pref}_Total_CO2_t"] * 100.0
            d_e_pct = (st_df[f"{pref}_Total_E_MWh"] - lc_df[f"{pref}_Total_E_MWh"]) / lc_df[f"{pref}_Total_E_MWh"] * 100.0
            d_pue = st_df[f"{pref}_PUE"] - lc_df[f"{pref}_PUE"]
            d_sla = st_df["SLA_Viol_Pct"] - lc_df["SLA_Viol_Pct"]
            wins_better = int((st_df[f"{pref}_Total_CO2_t"] < lc_df[f"{pref}_Total_CO2_t"]).sum())

            mc_m, mc_lo, mc_hi = bootstrap_ci_mean(d_ctrl_pct)
            mt_m, mt_lo, mt_hi = bootstrap_ci_mean(d_tot_pct)
            me_m, me_lo, me_hi = bootstrap_ci_mean(d_e_pct)
            print(
                f"  [{pref} HVAC] {strat:22s} vs LC(Step-Res): "
                f"CtrlCO2={mc_m:+6.2f}% [{mc_lo:+6.2f}, {mc_hi:+6.2f}] | "
                f"TotCO2={mt_m:+5.2f}% [{mt_lo:+5.2f}, {mt_hi:+5.2f}] | "
                f"TotE={me_m:+5.2f}% [{me_lo:+5.2f}, {me_hi:+5.2f}] | "
                f"dPUE={d_pue.mean():+.4f} | dSLA={d_sla.mean():+.2f}pp | Wins={wins_better}/{len(lc_df)}"
            )

    print(f"\nCompleted E2 in {time.perf_counter() - t_start:.1f}s. Saved CSV to: {e2_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run P6 mPUE surface audit and E2 Q2 verification.")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    sim_cfg = load_yaml("configs/env/sim_config.yaml")["simulation"]
    dc_cfg = load_yaml("configs/env/datacenters.yaml")["datacenters"]
    reward_cfg = load_yaml("configs/env/reward_config.yaml")["reward"]["components"]
    out_dir = REPO_ROOT / "experiment_reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_p6_surface_scan(dc_cfg, out_dir)
    run_e2_verification(sim_cfg, dc_cfg, reward_cfg, out_dir, days=args.days, seed=args.seed, workers=args.workers)


if __name__ == "__main__":
    main()
