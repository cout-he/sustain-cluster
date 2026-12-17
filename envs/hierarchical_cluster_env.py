"""Hierarchical cluster environment coupling upper-layer task RL with lower-layer convex MPC."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data.network_cost.network_delay import get_transmission_delay
from envs.sustaindc.continuous_battery import ThermalModel
from simulation.cluster_manager import DatacenterClusterManager
from utils.config_loader import load_yaml
from utils.transmission_region_mapper import map_location_to_region

ROOT = Path(__file__).resolve().parents[1]
SLA_CAUSES = ("transit_only", "queue_only", "transit_dom_mixed", "queue_dom_mixed", "joint_compound")
TX_KWH_PER_GB = 0.06  # Matches DatacenterClusterManager transmission intensity
MPC_HORIZON = 16


def classify_physical_sla_subcause(task) -> str:
    """Physical post-routing SLA root cause (independent of prior explicit defer)."""
    transit_min = (task.queue_arrival_time - task.arrival_time).total_seconds() / 60.0
    queue_min = (task.start_time - task.queue_arrival_time).total_seconds() / 60.0
    slack_min = (task.sla_deadline - task.arrival_time).total_seconds() / 60.0 - task.duration
    if transit_min > 0 and queue_min <= 0:
        return "transit_only"
    if queue_min > 0 and transit_min <= 0:
        return "queue_only"
    if transit_min > slack_min + 1e-6:
        return "transit_dom_mixed"
    if queue_min > slack_min + 1e-6:
        return "queue_dom_mixed"
    return "joint_compound"


def classify_sla_cause(task) -> str:
    """Classify SLA violation root cause for a finished task (aligned with Phase A diagnostics)."""
    if getattr(task, "_hrl_was_deferred", False):
        return "explicit_defer"
    return classify_physical_sla_subcause(task)


class HierarchicalClusterEnv:
    """
    Step-aligned multi-task environment for Upper-Layer PPO + Lower-Layer Convex MPC.

    Supports:
      - v1: unmasked step-level reward
      - v2: capacity/deadline feasibility mask + single-step lifecycle KKT credit decomposition
      - v3: 16-step multi-period KKT shadow-price trajectory integration, orthogonal forward/backward
            shadow-price switches, telescoping incremental counterfactual task credit, dynamic SLA
            risk-aware deferral mask, multi-window train/val/test separation, and forecast noise.
    """

    def __init__(
        self,
        sim_config: Optional[dict] = None,
        dc_configs: Optional[List[dict]] = None,
        *,
        physics_mode: Optional[str] = None,
        start_utc: str = "2023-08-01 05:00:00",
        start_windows_utc: Optional[Sequence[str]] = None,
        duration_days: Optional[int] = None,
        use_lower_mpc: bool = True,
        use_shadow_price: bool = True,
        use_state_sp: Optional[bool] = None,
        use_credit_sp: Optional[bool] = None,
        keep_phys_state_without_sp: bool = False,
        use_multi_period_sp: bool = False,
        credit_mode: str = "lifecycle",
        use_dynamic_sla_mask: bool = False,
        use_feasibility_mask: bool = True,
        carbon_price_usd_per_kg: float = 0.30,
        sla_penalty_usd: float = 10.0,
        reward_scale: float = 800.0,
        disable_defer_action: bool = False,
        forecast_noise_std: float = 0.0,
        defer_hold_rate: float = 0.01,
        defer_risk_coef: float = 0.25,
        seed: int = 123,
    ):
        if sim_config is None:
            sim_config = load_yaml(ROOT / "configs/env/sim_config_paper.yaml")["simulation"]
        if dc_configs is None:
            dc_configs = load_yaml(ROOT / "configs/env/datacenters.yaml")["datacenters"]

        if credit_mode not in ("lifecycle", "incremental"):
            raise ValueError(f"Unsupported credit_mode: {credit_mode}")

        self.sim_config = dict(sim_config)
        if physics_mode is not None:
            self.sim_config["physics_mode"] = physics_mode
        if self.sim_config["physics_mode"] == "cooling_v3" and self.sim_config["timestep_minutes"] != 15:
            raise ValueError("cooling_v3 requires 15-minute steps")
        self.use_lower_mpc = bool(use_lower_mpc)
        self.use_shadow_price = bool(use_shadow_price)
        self.use_state_sp = bool(self.use_shadow_price if use_state_sp is None else use_state_sp)
        self.use_credit_sp = bool(self.use_shadow_price if use_credit_sp is None else use_credit_sp)
        self.keep_phys_state_without_sp = bool(keep_phys_state_without_sp)
        self.use_multi_period_sp = bool(use_multi_period_sp)
        self.credit_mode = str(credit_mode)
        self.use_dynamic_sla_mask = bool(use_dynamic_sla_mask)
        self.use_feasibility_mask = bool(use_feasibility_mask)
        self.carbon_price = float(carbon_price_usd_per_kg)
        self.sla_penalty_usd = float(sla_penalty_usd)
        self.reward_scale = float(reward_scale)
        self.disable_defer_action = bool(disable_defer_action)
        self.forecast_noise_std = max(0.0, float(forecast_noise_std))
        self.defer_hold_rate = float(defer_hold_rate)
        self.defer_risk_coef = float(defer_risk_coef)
        self.base_seed = int(seed)
        self._noise_rng = np.random.default_rng(self.base_seed + 7919)

        if start_windows_utc:
            self.start_windows = [pd.Timestamp(ts, tz="UTC") for ts in start_windows_utc]
        else:
            self.start_windows = [pd.Timestamp(start_utc, tz="UTC")]
        self._window_cursor = 0
        self.start_utc = self.start_windows[0]

        days = int(duration_days if duration_days is not None else self.sim_config["duration_days"])
        self.duration_days = days
        self.timestep_min = int(self.sim_config["timestep_minutes"])
        self.step_delta = pd.Timedelta(minutes=self.timestep_min)
        self.dt_h = self.step_delta.total_seconds() / 3600.0
        self.max_steps = days * 24 * 60 // self.timestep_min
        self.end_utc = self.start_utc + self.max_steps * self.step_delta
        self._horizon_slots = np.arange(MPC_HORIZON, dtype=np.float64)
        self._horizon_noise_scale = np.sqrt(self._horizon_slots / float(MPC_HORIZON))

        site_configs = [
            dict(
                site,
                use_mpc_control=self.use_lower_mpc,
                use_rl_hvac=False,
                mpc_carbon_price=self.carbon_price,
            )
            for site in dc_configs
        ]
        self.cluster = DatacenterClusterManager(
            config_list=site_configs,
            simulation_year=self.start_utc.year,
            init_day=self.start_utc.day_of_year - 1,
            init_hour=self.start_utc.hour,
            strategy="manual_rl",
            tasks_file_path=str(ROOT / self.sim_config["workload_path"]),
            shuffle_datacenter_order=bool(self.sim_config.get("shuffle_datacenters", False)),
            cloud_provider=self.sim_config["cloud_provider"],
            randomize_start=False,
            weather_noise=bool(self.sim_config.get("weather_noise", False)),
            workload_scale=int(self.sim_config["workload_scale"]),
            task_scale=int(self.sim_config["task_scale"]),
            sla_multiplier=float(self.sim_config["sla_multiplier"]),
            physics_mode=str(self.sim_config["physics_mode"]),
            capacity_scale=float(self.sim_config["capacity_scale"]),
        )

        self.dc_names = list(self.cluster.datacenters.keys())
        self.dcs = [self.cluster.datacenters[name] for name in self.dc_names]
        self.num_dcs = len(self.dcs)
        self.dc_id_to_idx = {dc.dc_id: idx for idx, dc in enumerate(self.dcs)}
        self.dc_id_to_name = {dc.dc_id: name for name, dc in zip(self.dc_names, self.dcs)}

        if self.use_lower_mpc and self.forecast_noise_std > 0.0:
            self._attach_noisy_mpc_forecasts()

        self.total_cores = np.array([dc.total_cores for dc in self.dcs], dtype=np.float64)
        self.total_gpus = np.array([dc.total_gpus for dc in self.dcs], dtype=np.float64)
        self.total_mem = np.array([dc.total_mem_GB for dc in self.dcs], dtype=np.float64)
        self.rated_it_kw = np.array([dc.dc_env._it_rated_w / 1000.0 for dc in self.dcs], dtype=np.float64)

        self.thermal = ThermalModel()
        if self.sim_config["physics_mode"] == "cooling_v3":
            self.thermal = replace(self.thermal, maximum_c=27.0 - self.dcs[0].dc_env.cooling.p.hotspot_k)
        self._precompute_tx_tables()
        self._calibrate_task_power_slopes()

        # Observation / action dimensions
        # v2: per_dc_actor_dim = 15 (actor_obs_dim = 89 for 5 DCs)
        # v3 (use_multi_period_sp=True): per_dc_actor_dim = 16 (+1 temporal defer saving feature -> 94 for 5 DCs)
        self.task_feat_dim = self.num_dcs + 5
        self.per_dc_actor_dim = 16 if self.use_multi_period_sp else 15
        self.actor_obs_dim = 4 + self.task_feat_dim + self.per_dc_actor_dim * self.num_dcs
        # Critic step-level input: 4 time + 6 batch summary + 11 * N_dc (65 for 5 DCs)
        self.per_dc_critic_dim = 11
        self.critic_obs_dim = 4 + 6 + self.per_dc_critic_dim * self.num_dcs
        self.act_dim = self.num_dcs if self.disable_defer_action else self.num_dcs + 1

        # Episode state (initialized on reset)
        self.step_idx = 0
        self.current_time = self.start_utc
        self.deferred_tasks: list = []
        self.current_tasks: list = []
        self.last_shadow_price = np.zeros(self.num_dcs, dtype=np.float64)
        self.last_shadow_price_traj = np.zeros((self.num_dcs, MPC_HORIZON), dtype=np.float64)
        self.last_soc = np.full(self.num_dcs, 0.5, dtype=np.float64)
        self.last_zone_temp = np.full(self.num_dcs, self.thermal.initial_c, dtype=np.float64)
        self._init_episode_trackers()

    def _attach_noisy_mpc_forecasts(self) -> None:
        """Wrap each site's LowerConvexMPC.forecast to inject realistic causal horizon noise."""
        for dc in self.dcs:
            mpc = dc.lower_mpc
            base_forecast_fn = mpc.forecast

            def _noisy_forecast(site, _base=base_forecast_fn):
                fc = _base(site)
                if self.forecast_noise_std <= 0.0:
                    return fc
                scale = self.forecast_noise_std * self._horizon_noise_scale
                p_mult = np.clip(1.0 + self._noise_rng.normal(0.0, scale), 0.25, 2.5)
                c_mult = np.clip(1.0 + self._noise_rng.normal(0.0, scale), 0.25, 2.5)
                t_err = self._noise_rng.normal(0.0, 2.5 * scale)
                p_noisy = np.maximum(1e-4, fc.price_usd_per_kwh * p_mult)
                c_noisy = np.maximum(0.0, fc.carbon_kg_per_kwh * c_mult)
                amb_noisy = fc.ambient_c + t_err
                wb_noisy = np.minimum(amb_noisy - 0.5, fc.wet_bulb_c + 0.8 * t_err)
                return replace(
                    fc,
                    price_usd_per_kwh=p_noisy,
                    carbon_kg_per_kwh=c_noisy,
                    ambient_c=amb_noisy,
                    wet_bulb_c=wb_noisy,
                )

            mpc.forecast = _noisy_forecast

    def _precompute_tx_tables(self):
        n = self.num_dcs
        self.tx_cost_per_gb = np.zeros((n, n), dtype=np.float64)
        self.tx_delay_slope = np.zeros((n, n), dtype=np.float64)
        self.tx_delay_intercept = np.zeros((n, n), dtype=np.float64)
        provider = self.cluster.cloud_provider
        for i, dc_src in enumerate(self.dcs):
            src_reg = map_location_to_region(dc_src.location, provider)
            for j, dc_dst in enumerate(self.dcs):
                if i == j:
                    continue
                dst_reg = map_location_to_region(dc_dst.location, provider)
                self.tx_cost_per_gb[i, j] = float(self.cluster.transmission_matrix.loc[src_reg, dst_reg])
                d0 = float(get_transmission_delay(dc_src.location, dc_dst.location, provider, 0.0))
                d1 = float(get_transmission_delay(dc_src.location, dc_dst.location, provider, 1.0))
                self.tx_delay_intercept[i, j] = d0
                self.tx_delay_slope[i, j] = d1 - d0

    def _calibrate_task_power_slopes(self):
        """
        Calibrate exact marginal IT power slopes (kW per core / GPU / GB-mem / eff-load fan)
        directly from each datacenter's SustainDC rack physics model at 22C.
        """
        n = self.num_dcs
        self.cpu_kw_per_core = np.zeros(n, dtype=np.float64)
        self.gpu_kw_per_gpu = np.zeros(n, dtype=np.float64)
        self.mem_kw_per_gb = np.zeros(n, dtype=np.float64)
        self.fan_kw_full = np.zeros(n, dtype=np.float64)

        for idx, dc in enumerate(self.dcs):
            dc_model = dc.dc_env.dc
            n_racks = dc.dc_env.DC_Config.NUM_RACKS
            has_gpus = bool(dc.dc_env.has_gpus)
            z_list = [0.0] * n_racks
            f_list = [100.0] * n_racks

            def _eval(cpu_l, gpu_l, mem_l):
                if dc.dc_env.physics_mode == "cooling_v3":
                    return dc.dc_env.cooling.components(
                        np.array([cpu_l[0], mem_l[0], gpu_l[0]]) / 100, 22.0)
                res = dc_model.compute_datacenter_IT_load_outlet_temp(
                    ITE_load_pct_list=cpu_l,
                    CRAC_setpoint=22.0,
                    GPU_load_pct_list=gpu_l if has_gpus else None,
                    MEMORY_load_pct_list=mem_l,
                )
                if len(res) == 5:
                    cpu_p, fan_p, mem_p, gpu_p, _ = res
                else:
                    cpu_p, fan_p, mem_p, _ = res
                    gpu_p = [0.0]
                return (
                    float(sum(cpu_p)) / 1000.0,
                    float(sum(fan_p)) / 1000.0,
                    float(sum(mem_p)) / 1000.0,
                    float(sum(gpu_p)) / 1000.0,
                )

            c0, f0, m0, g0 = _eval(z_list, z_list, z_list)
            c1, f1_c, _, _ = _eval(f_list, z_list, z_list)
            _, f1_g, _, g1 = _eval(z_list, f_list, z_list)
            _, _, m1, _ = _eval(z_list, z_list, f_list)

            self.cpu_kw_per_core[idx] = max(0.0, c1 - c0) / max(self.total_cores[idx], 1.0)
            self.gpu_kw_per_gpu[idx] = max(0.0, g1 - g0) / max(self.total_gpus[idx], 1.0)
            self.mem_kw_per_gb[idx] = max(0.0, m1 - m0) / max(self.total_mem[idx], 1.0)
            self.fan_kw_full[idx] = max(0.0, max(f1_c, f1_g) - f0)

    def _init_episode_trackers(self):
        self.totals = Counter()
        self.sla_causes = Counter()
        self.deferred_phys_causes = Counter()
        self.deferred_unique_ids = set()
        self.zone_temperatures: List[float] = []
        self.min_inlet_samples = []
        self.max_inlet_samples = []
        self.setpoints: List[float] = []
        self.soc_values: List[float] = []
        self.step_times_ms: List[float] = []
        self.mpc_times_ms: List[float] = []
        self.solve_times_ms: List[float] = []
        self.temp_errors_c: List[float] = []
        self.shadow_prices_history: List[float] = []
        self.eff_price_samples: List[float] = []
        self._next_task_uid = 0
        self.task_records: Dict[int, dict] = {}
        self.initial_stored_kwh = (
            sum(dc.continuous_battery.capacity_kwh * dc.continuous_battery.initial_soc for dc in self.dcs)
            if self.use_lower_mpc
            else 0.0
        )

    def reset(self, seed: Optional[int] = None, start_utc: Optional[str] = None) -> dict:
        ep_seed = self.base_seed if seed is None else int(seed)
        if start_utc is not None:
            self.start_utc = pd.Timestamp(start_utc, tz="UTC")
        elif len(self.start_windows) > 1:
            self.start_utc = self.start_windows[self._window_cursor % len(self.start_windows)]
            self._window_cursor += 1
        else:
            self.start_utc = self.start_windows[0]

        self.end_utc = self.start_utc + self.max_steps * self.step_delta
        self._noise_rng = np.random.default_rng(ep_seed + 7919 + self._window_cursor)

        self.cluster.reset(
            seed=ep_seed,
            init_year=self.start_utc.year,
            init_day=self.start_utc.day_of_year - 1,
            init_hour=self.start_utc.hour,
        )
        self.step_idx = 0
        self.current_time = self.start_utc
        self.deferred_tasks.clear()
        self._init_episode_trackers()

        offsets = np.arange(MPC_HORIZON)
        for idx, dc in enumerate(self.dcs):
            self.last_soc[idx] = dc.continuous_battery.soc if self.use_lower_mpc else 0.5
            self.last_zone_temp[idx] = self.thermal.initial_c
            pm, cm = dc.price_manager, dc.ci_manager
            p_win = pm.prices[(pm.index + offsets) % len(pm.prices)] / 1000.0
            c_win = cm.carbon_smooth[(cm.time_step + offsets) % len(cm.carbon_smooth)] / 1000.0
            nom_traj = (p_win + self.carbon_price * c_win) * 1.25

            if self.use_lower_mpc and self.use_multi_period_sp:
                saved_recent = None if dc.lower_mpc.recent_loads is None else dc.lower_mpc.recent_loads.copy()
                fc0 = dc.lower_mpc.forecast(dc)
                dc.lower_mpc.recent_loads = saved_recent
                sol0 = dc.lower_mpc.solve(fc0, self.thermal.initial_c, dc.continuous_battery.energy_kwh)
                self.last_shadow_price_traj[idx] = sol0.shadow_price_trajectory.copy()
                self.last_shadow_price[idx] = float(sol0.shadow_price_trajectory[0])
            else:
                self.last_shadow_price_traj[idx] = nom_traj
                self.last_shadow_price[idx] = float(nom_traj[0])

        self._load_tasks_for_current_step()
        return self.get_step_context()

    def _load_tasks_for_current_step(self):
        new_tasks = self.cluster.get_tasks_for_timestep(self.current_time)
        self.totals["arrived"] += len(new_tasks)
        for task in new_tasks:
            uid = self._next_task_uid
            self._next_task_uid += 1
            task._hrl_uid = uid
            task._hrl_sla_penalized = False
            task._hrl_was_deferred = False
            self.task_records[uid] = {
                "baseline_cost_usd": None,
                "dispatch_cost_usd": None,
                "forced_cost_usd": None,
                "sla_violated": False,
                "decisions": [],
            }
        self.current_tasks = self.deferred_tasks + new_tasks
        self.deferred_tasks = []

    def _time_features(self) -> np.ndarray:
        hour_frac = self.current_time.hour + self.current_time.minute / 60.0
        day_of_year = float(self.current_time.day_of_year)
        return np.array([
            np.sin(2.0 * np.pi * hour_frac / 24.0),
            np.cos(2.0 * np.pi * hour_frac / 24.0),
            np.sin(2.0 * np.pi * day_of_year / 365.25),
            np.cos(2.0 * np.pi * day_of_year / 365.25),
        ], dtype=np.float32)

    def _dc_env_and_feedback_features(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return:
          env_feat:           [N_dc, 4]   (price, ci, delta_4h_price, delta_4h_ci)
          fb_feat:            [N_dc, 3]   (shadow_price, soc, thermal_margin)
          ci_kg:              [N_dc]      current carbon intensity (kgCO2/kWh)
          nominal_price:      [N_dc]      current nominal price + carbon_price * ci (USD/kWh)
          nominal_price_traj: [N_dc, 16]  4h nominal effective price trajectory (USD/kWh)
        """
        env_feat = np.zeros((self.num_dcs, 4), dtype=np.float32)
        fb_feat = np.zeros((self.num_dcs, 3), dtype=np.float32)
        ci_kg = np.zeros(self.num_dcs, dtype=np.float64)
        nominal_price = np.zeros(self.num_dcs, dtype=np.float64)
        nominal_price_traj = np.zeros((self.num_dcs, MPC_HORIZON), dtype=np.float64)
        offsets = np.arange(MPC_HORIZON)
        scale = self.forecast_noise_std * self._horizon_noise_scale

        for idx, dc in enumerate(self.dcs):
            pm = dc.price_manager
            cm = dc.ci_manager
            p_win = (pm.prices[(pm.index + offsets) % len(pm.prices)] / 1000.0).copy()
            c_win = (cm.carbon_smooth[(cm.time_step + offsets) % len(cm.carbon_smooth)] / 1000.0).copy()
            if self.forecast_noise_std > 0.0:
                p_win = np.maximum(1e-4, p_win * np.clip(1.0 + self._noise_rng.normal(0.0, scale), 0.25, 2.5))
                c_win = np.maximum(0.0, c_win * np.clip(1.0 + self._noise_rng.normal(0.0, scale), 0.25, 2.5))

            p0 = float(p_win[0])
            c0 = float(c_win[0])
            p_mean = float(np.mean(p_win))
            c_mean = float(np.mean(c_win))
            ci_kg[idx] = c0
            nom_vec = p_win + self.carbon_price * c_win
            nominal_price[idx] = float(nom_vec[0])
            nominal_price_traj[idx] = nom_vec

            env_feat[idx, 0] = p0 / 0.20
            env_feat[idx, 1] = c0 / 0.50
            env_feat[idx, 2] = (p_mean - p0) / 0.20
            env_feat[idx, 3] = (c_mean - c0) / 0.50

            if self.use_state_sp:
                fb_feat[idx, 0] = float(np.clip(self.last_shadow_price[idx] / 0.50, 0.0, 5.0))
                fb_feat[idx, 1] = float(self.last_soc[idx])
                fb_feat[idx, 2] = float(
                    np.clip((self.thermal.maximum_c - self.last_zone_temp[idx]) / 10.0, -1.0, 1.5)
                )
            elif self.keep_phys_state_without_sp and self.use_lower_mpc:
                # Orthogonal ablation mode: keep battery SoC & thermal margin visible, replace SP channel with nominal
                fb_feat[idx, 0] = float(np.clip(nominal_price[idx] / 0.50, 0.0, 5.0))
                fb_feat[idx, 1] = float(self.last_soc[idx])
                fb_feat[idx, 2] = float(
                    np.clip((self.thermal.maximum_c - self.last_zone_temp[idx]) / 10.0, -1.0, 1.5)
                )
        return env_feat, fb_feat, ci_kg, nominal_price, nominal_price_traj

    def _current_resource_snapshot(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        avail_cpu = np.array([dc.available_cores for dc in self.dcs], dtype=np.float64)
        avail_gpu = np.array([dc.available_gpus for dc in self.dcs], dtype=np.float64)
        avail_mem = np.array([dc.available_mem for dc in self.dcs], dtype=np.float64)
        pending_gpu = np.array(
            [sum(t.gpu_req for t in dc.pending_tasks) for dc in self.dcs],
            dtype=np.float64,
        )
        return avail_cpu, avail_gpu, avail_mem, pending_gpu

    def get_step_context(self) -> dict:
        """
        Prepare current step's decision tasks (sorted by time_to_deadline ascending),
        auto-forced overdue tasks, static per-step features, and critic observation.
        """
        self.cluster.deliver_arrived_tasks(self.current_time)

        time_feat = self._time_features()
        env_feat, fb_feat, ci_kg, nominal_price, nominal_price_traj = self._dc_env_and_feedback_features()
        avail_cpu, avail_gpu, avail_mem, pending_gpu = self._current_resource_snapshot()

        # Partition tasks: already past sla_deadline are forced to origin DC (native platform rule)
        forced_tasks = []
        decision_tasks = []
        now = self.current_time
        for task in self.current_tasks:
            if now > task.sla_deadline:
                forced_tasks.append(task)
            else:
                decision_tasks.append(task)

        # Sort decision tasks by urgency (smallest time_to_deadline first)
        decision_tasks.sort(key=lambda t: (t.sla_deadline - now).total_seconds())

        # Critic step-level fixed observation (65-dim for 5 DCs)
        k_t = len(decision_tasks)
        if k_t > 0:
            sum_cpu = sum(t.cores_req for t in decision_tasks)
            sum_gpu = sum(t.gpu_req for t in decision_tasks)
            mean_dur = sum(t.duration for t in decision_tasks) / k_t
            min_slack = min(
                ((t.sla_deadline - now).total_seconds() / 60.0 - t.duration) / max(t.duration, 15.0)
                for t in decision_tasks
            )
            sum_bw = sum(t.bandwidth_gb for t in decision_tasks)
        else:
            sum_cpu = sum_gpu = mean_dur = sum_bw = 0.0
            min_slack = 1.0

        batch_summary = np.array([
            np.log1p(k_t) / 5.0,
            min(sum_cpu / 5000.0, 5.0),
            min(sum_gpu / 500.0, 5.0),
            min(mean_dur / 360.0, 5.0),
            float(np.clip(min_slack, -1.0, 5.0)),
            min(sum_bw / 200.0, 5.0),
        ], dtype=np.float32)

        dc_critic = np.zeros((self.num_dcs, self.per_dc_critic_dim), dtype=np.float32)
        dc_critic[:, 0] = avail_cpu / np.maximum(self.total_cores, 1.0)
        dc_critic[:, 1] = avail_gpu / np.maximum(self.total_gpus, 1.0)
        dc_critic[:, 2] = avail_mem / np.maximum(self.total_mem, 1.0)
        dc_critic[:, 3] = np.clip(pending_gpu / np.maximum(self.total_gpus, 1.0), 0.0, 3.0)
        dc_critic[:, 4:8] = env_feat
        dc_critic[:, 8:11] = fb_feat

        critic_obs = np.concatenate([time_feat, batch_summary, dc_critic.ravel()]).astype(np.float32)

        state_price_scalar = self.last_shadow_price.copy() if self.use_state_sp else nominal_price.copy()
        credit_price_scalar = self.last_shadow_price.copy() if self.use_credit_sp else nominal_price.copy()
        # Scale nominal trajectory by typical facility PUE (~1.23) when replacing KKT shadow price
        nom_it_traj = nominal_price_traj * 1.23
        state_price_traj = self.last_shadow_price_traj.copy() if self.use_state_sp else nom_it_traj.copy()
        credit_price_traj = self.last_shadow_price_traj.copy() if self.use_credit_sp else nom_it_traj.copy()

        return {
            "step_idx": self.step_idx,
            "time_feat": time_feat,
            "env_feat": env_feat,
            "fb_feat": fb_feat,
            "ci_kg": ci_kg,
            "nominal_price": nominal_price,
            "nominal_price_traj": nominal_price_traj,
            "eff_marginal_price": state_price_scalar,
            "credit_marginal_price": credit_price_scalar,
            "state_price_traj": state_price_traj,
            "credit_price_traj": credit_price_traj,
            "virt_cpu": avail_cpu.copy(),
            "virt_gpu": avail_gpu.copy(),
            "virt_mem": avail_mem.copy(),
            "virt_pending_gpu": pending_gpu.copy(),
            "decision_tasks": decision_tasks,
            "forced_tasks": forced_tasks,
            "critic_obs": critic_obs,
        }

    def task_it_power_kw(self, task) -> np.ndarray:
        """Calibrated marginal IT power draw (kW) of `task` at each DC."""
        eff_load_frac = np.maximum(
            task.cores_req / np.maximum(self.total_cores, 1.0),
            task.gpu_req / np.maximum(self.total_gpus, 1.0),
        )
        return (
            task.cores_req * self.cpu_kw_per_core
            + task.gpu_req * self.gpu_kw_per_gpu
            + task.mem_req * self.mem_kw_per_gb
            + eff_load_frac * self.fan_kw_full
        )

    def _integrate_multi_period_it_cost(
        self,
        task_it_kw: np.ndarray,
        duration_min: float,
        start_delay_min: np.ndarray,
        price_traj: np.ndarray,
    ) -> np.ndarray:
        """
        Integrate task IT execution cost across a 16-step (4h) marginal price trajectory.
        Tail beyond 4h is priced using the latter-half steady average of the causal 4h window.
        """
        slot_min = float(self.timestep_min)
        a = start_delay_min / slot_min
        dur_slots = max(float(duration_min) / slot_min, 0.0)
        b = a + dur_slots
        k = self._horizon_slots[None, :]
        overlap = np.maximum(0.0, np.minimum(b[:, None], k + 1.0) - np.maximum(a[:, None], k))
        tail_slots = np.maximum(0.0, b - np.maximum(a, float(MPC_HORIZON)))
        tail_price = np.mean(price_traj[:, MPC_HORIZON // 2:], axis=1)
        slot_energy_kwh = task_it_kw * self.dt_h
        return slot_energy_kwh * (np.sum(overlap * price_traj, axis=1) + tail_slots * tail_price)

    def estimate_task_dc_costs(
        self,
        task,
        ctx: dict,
        *,
        for_credit: bool = False,
        defer_steps: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute per-DC task cost breakdown (USD):
          - total_cost: [N_dc] = tx_cost + carbon_price * tx_co2 + marginal_it_cost
          - tx_cost:    [N_dc] = network transmission fee (USD)
          - tx_delay_s: [N_dc] = network transmission delay (seconds)
        Supports both single-step (v2) and 16-step multi-period trajectory integration (v3),
        as well as independent forward-state (`for_credit=False`) vs. backward-credit (`for_credit=True`) pricing.
        """
        origin_idx = self.dc_id_to_idx[task.origin_dc_id]
        bw = float(task.bandwidth_gb)
        tx_cost = self.tx_cost_per_gb[origin_idx] * bw
        tx_delay_s = self.tx_delay_slope[origin_idx] * bw + self.tx_delay_intercept[origin_idx]
        tx_co2_usd = self.carbon_price * (bw * TX_KWH_PER_GB * ctx["ci_kg"][origin_idx])
        tx_total = tx_cost + tx_co2_usd
        tx_total[origin_idx] = 0.0

        task_it_kw = self.task_it_power_kw(task)
        dur_min = float(task.duration)

        if self.use_multi_period_sp:
            traj = ctx["credit_price_traj"] if for_credit else ctx["state_price_traj"]
            start_delay_min = tx_delay_s / 60.0 + float(defer_steps * self.timestep_min)
            comp_cost = self._integrate_multi_period_it_cost(task_it_kw, dur_min, start_delay_min, traj)
        else:
            price_vec = ctx["credit_marginal_price"] if for_credit else ctx["eff_marginal_price"]
            task_it_kwh = task_it_kw * (dur_min / 60.0)
            comp_cost = price_vec * task_it_kwh

        total_cost = tx_total + comp_cost
        return total_cost, tx_cost, tx_delay_s

    def _estimate_post_defer_slack_min(
        self,
        task,
        ctx: dict,
        can_fit: np.ndarray,
        tx_delay_s: np.ndarray,
    ) -> np.ndarray:
        """Estimated remaining SLA slack (minutes) at each DC if `task` defers by 1 step."""
        remaining_min = (task.sla_deadline - self.current_time).total_seconds() / 60.0
        trans_min = tx_delay_s / 60.0
        queue_min = np.where(
            can_fit,
            0.0,
            float(self.timestep_min)
            * (1.0 + (ctx["virt_pending_gpu"] + float(task.gpu_req)) / np.maximum(0.25 * self.total_gpus, 1.0)),
        )
        return (remaining_min - float(self.timestep_min)) - float(task.duration) - trans_min - queue_min

    def compute_task_action_mask(
        self,
        task,
        ctx: dict,
        tx_delay_s: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute physical capacity + SLA-deadline feasibility mask for a single task.

        Returns:
          action_mask: bool [act_dim] (guaranteed at least one True)
          can_fit:     bool [num_dcs] immediate virtual-capacity fit indicator
        """
        can_fit = (
            (ctx["virt_cpu"] >= task.cores_req)
            & (ctx["virt_gpu"] >= task.gpu_req)
            & (ctx["virt_mem"] >= task.mem_req)
        )
        if not self.use_feasibility_mask:
            return np.ones(self.act_dim, dtype=bool), can_fit

        if tx_delay_s is None:
            origin_idx = self.dc_id_to_idx[task.origin_dc_id]
            tx_delay_s = self.tx_delay_slope[origin_idx] * task.bandwidth_gb + self.tx_delay_intercept[origin_idx]

        remaining_min = (task.sla_deadline - self.current_time).total_seconds() / 60.0
        meets_deadline = (tx_delay_s / 60.0 + float(task.duration)) <= (remaining_min + 1e-6)

        dc_mask = can_fit & meets_deadline
        if not np.any(dc_mask):
            dc_mask = can_fit.copy()
        if not np.any(dc_mask):
            dc_mask = meets_deadline.copy()
        if not np.any(dc_mask):
            dc_mask = np.ones(self.num_dcs, dtype=bool)

        if self.disable_defer_action:
            return dc_mask, can_fit

        horizon_remaining_min = (self.end_utc - self.current_time).total_seconds() / 60.0
        within_episode = (horizon_remaining_min - float(task.duration)) > (float(self.timestep_min) + 1e-6)

        if self.use_dynamic_sla_mask:
            post_slack = self._estimate_post_defer_slack_min(task, ctx, can_fit, tx_delay_s)
            req_buffer_min = max(float(self.timestep_min), min(45.0, 0.12 * float(task.duration)))
            can_defer = within_episode and bool(np.any(post_slack >= req_buffer_min))
        else:
            defer_safety_min = 2.0 * float(self.timestep_min)
            can_defer = (
                (remaining_min - float(task.duration)) > (defer_safety_min + 1e-6)
                and within_episode
            )

        action_mask = np.empty(self.act_dim, dtype=bool)
        action_mask[0] = bool(can_defer)
        action_mask[1:] = dc_mask
        return action_mask, can_fit

    def build_task_obs_and_mask(self, task, ctx: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build normalized Actor observation, physical feasibility mask, and per-DC
        estimated cost vector for a single task using current virtual DC state.
        """
        origin_idx = self.dc_id_to_idx[task.origin_dc_id]
        origin_oh = np.zeros(self.num_dcs, dtype=np.float32)
        origin_oh[origin_idx] = 1.0

        now = self.current_time
        slack_ratio = ((task.sla_deadline - now).total_seconds() / 60.0 - task.duration) / max(task.duration, 15.0)
        task_num = np.array([
            min(task.cores_req / 500.0, 5.0),
            min(task.gpu_req / 100.0, 5.0),
            min(task.duration / 360.0, 5.0),
            float(np.clip(slack_ratio, -1.0, 5.0)),
            float(np.clip(task.bandwidth_gb / 20.0, 0.0, 5.0)),
        ], dtype=np.float32)

        dc_total_cost, tx_cost_est, tx_delay_est = self.estimate_task_dc_costs(task, ctx, for_credit=False, defer_steps=0)
        action_mask, can_fit = self.compute_task_action_mask(task, ctx, tx_delay_s=tx_delay_est)
        dc_mask = action_mask if self.disable_defer_action else action_mask[1:]
        feasible_costs = dc_total_cost[dc_mask] if np.any(dc_mask) else dc_total_cost
        best_feasible_cost = float(np.min(feasible_costs))
        denom = max(best_feasible_cost, 0.5)
        rel_excess_cost = np.clip((dc_total_cost - best_feasible_cost) / denom, 0.0, 5.0)

        dc_feat = np.zeros((self.num_dcs, self.per_dc_actor_dim), dtype=np.float32)
        dc_feat[:, 0] = ctx["virt_cpu"] / np.maximum(self.total_cores, 1.0)
        dc_feat[:, 1] = ctx["virt_gpu"] / np.maximum(self.total_gpus, 1.0)
        dc_feat[:, 2] = ctx["virt_mem"] / np.maximum(self.total_mem, 1.0)
        dc_feat[:, 3] = np.clip(ctx["virt_pending_gpu"] / np.maximum(self.total_gpus, 1.0), 0.0, 3.0)
        dc_feat[:, 4] = np.clip(tx_cost_est / 1.0, 0.0, 5.0)
        dc_feat[:, 5] = np.clip(tx_delay_est / 900.0, 0.0, 3.0)
        dc_feat[:, 6:10] = ctx["env_feat"]
        dc_feat[:, 10:13] = ctx["fb_feat"]
        dc_feat[:, 13] = can_fit.astype(np.float32)
        dc_feat[:, 14] = rel_excess_cost.astype(np.float32)

        if self.use_multi_period_sp:
            next_cost_1, _, _ = self.estimate_task_dc_costs(task, ctx, for_credit=False, defer_steps=1)
            rel_defer_saving = np.clip((dc_total_cost - next_cost_1) / denom, -2.0, 2.0)
            dc_feat[:, 15] = rel_defer_saving.astype(np.float32)

        obs = np.concatenate([ctx["time_feat"], origin_oh, task_num, dc_feat.ravel()]).astype(np.float32)
        return obs, action_mask, dc_total_cost

    def build_task_obs(self, task, ctx: dict) -> np.ndarray:
        """Backward-compatible helper returning only the normalized Actor observation."""
        obs, _, _ = self.build_task_obs_and_mask(task, ctx)
        return obs

    def record_task_decision(
        self,
        task,
        action: int,
        ctx: dict,
        step_idx: int,
        task_pos: int,
        action_mask: np.ndarray,
        dc_total_cost: np.ndarray,
        action_probs: Optional[np.ndarray] = None,
    ) -> None:
        """Record per-task decision metadata for lifecycle (v2) or incremental counterfactual (v3) credit."""
        uid = getattr(task, "_hrl_uid", None)
        if uid is None or uid not in self.task_records:
            return
        rec = self.task_records[uid]

        # Recompute cost vector under credit pricing if forward state SP != backward credit SP
        if (self.use_credit_sp != self.use_state_sp) or self.credit_mode == "incremental":
            cred_costs_now, _, tx_delay_s = self.estimate_task_dc_costs(task, ctx, for_credit=True, defer_steps=0)
        else:
            cred_costs_now = dc_total_cost
            tx_delay_s = None

        dc_mask = action_mask if self.disable_defer_action else action_mask[1:]
        feasible_costs = cred_costs_now[dc_mask] if np.any(dc_mask) else cred_costs_now
        best_now = float(np.min(feasible_costs))

        if rec["baseline_cost_usd"] is None:
            rec["baseline_cost_usd"] = best_now

        dc_idx = int(action) if self.disable_defer_action else (int(action) - 1)
        chosen_dispatch_cost = float(cred_costs_now[dc_idx]) if dc_idx >= 0 else None
        if chosen_dispatch_cost is not None:
            rec["dispatch_cost_usd"] = chosen_dispatch_cost

        if self.credit_mode == "incremental":
            cred_costs_next1, _, tx_d = self.estimate_task_dc_costs(task, ctx, for_credit=True, defer_steps=1)
            if tx_delay_s is None:
                tx_delay_s = tx_d
            can_fit = (
                (ctx["virt_cpu"] >= task.cores_req)
                & (ctx["virt_gpu"] >= task.gpu_req)
                & (ctx["virt_mem"] >= task.mem_req)
            )
            post_slack = self._estimate_post_defer_slack_min(task, ctx, can_fit, tx_delay_s)
            max_post_slack = float(np.max(post_slack))
            tight_ratio = max(0.0, 1.0 - max_post_slack / 90.0)
            risk_cost = self.defer_hold_rate * best_now + self.defer_risk_coef * (tight_ratio ** 2)

            feasible_next1 = cred_costs_next1[dc_mask] if np.any(dc_mask) else cred_costs_next1
            pred_best_next = float(np.min(feasible_next1))

            # State-only prior Q(s, a') across all actions -> unbiased policy-gradient baseline b(s)
            if self.disable_defer_action:
                q_prior = -cred_costs_now
            else:
                q_prior = np.empty(self.act_dim, dtype=np.float64)
                q_prior[0] = -(pred_best_next + risk_cost)
                q_prior[1:] = -cred_costs_now

            if action_probs is not None and action_probs.shape == q_prior.shape:
                state_baseline = float(np.dot(action_probs, q_prior))
            else:
                state_baseline = -best_now

            rec["decisions"].append({
                "step_idx": int(step_idx),
                "task_pos": int(task_pos),
                "is_defer": bool(dc_idx < 0),
                "best_now": best_now,
                "pred_best_next": pred_best_next,
                "risk_cost": risk_cost,
                "chosen_cost": chosen_dispatch_cost,
                "state_baseline": state_baseline,
            })
        else:
            rec["decisions"].append((int(step_idx), int(task_pos)))

    def apply_virtual_reservation(self, task, action: int, ctx: dict) -> None:
        """Immediately deduct virtual capacity in ctx when task is assigned to a DC."""
        dc_idx = action if self.disable_defer_action else (action - 1)
        if dc_idx < 0:
            return
        if (
            ctx["virt_cpu"][dc_idx] >= task.cores_req
            and ctx["virt_gpu"][dc_idx] >= task.gpu_req
            and ctx["virt_mem"][dc_idx] >= task.mem_req
        ):
            ctx["virt_cpu"][dc_idx] -= task.cores_req
            ctx["virt_gpu"][dc_idx] -= task.gpu_req
            ctx["virt_mem"][dc_idx] -= task.mem_req
        else:
            ctx["virt_pending_gpu"][dc_idx] += task.gpu_req

    def _mark_task_sla_violated(self, task) -> None:
        uid = getattr(task, "_hrl_uid", None)
        if uid is not None and uid in self.task_records:
            self.task_records[uid]["sla_violated"] = True

    def get_task_lifecycle_advantages(self, step_task_counts: List[int]) -> List[np.ndarray]:
        """
        Compute per-task credit advantages:
          - `lifecycle` (v2): A_life(i) = baseline_cost(t0) - (dispatch_cost + beta * I[viol]) stamped on all decisions.
          - `incremental` (v3): Telescoping 1-step TD counterfactual advantage q_realized(t_k, a_k) - b(s_{t_k, i}),
            with exact SLA penalty conservation across a task's decision sequence.
        """
        per_step = [np.zeros(k, dtype=np.float32) for k in step_task_counts]

        if self.credit_mode == "lifecycle":
            for rec in self.task_records.values():
                decisions = rec["decisions"]
                if not decisions:
                    continue
                base = rec["baseline_cost_usd"]
                if base is None:
                    continue
                disp = rec["dispatch_cost_usd"]
                if disp is None:
                    disp = base
                realized = float(disp) + (self.sla_penalty_usd if rec["sla_violated"] else 0.0)
                adv_val = float(base - realized)
                for s_idx, t_pos in decisions:
                    if 0 <= s_idx < len(per_step) and 0 <= t_pos < per_step[s_idx].shape[0]:
                        per_step[s_idx][t_pos] = adv_val
            return per_step

        # V3 Incremental Counterfactual Credit Decomposition
        for rec in self.task_records.values():
            decisions = rec["decisions"]
            m_total = len(decisions)
            if m_total == 0:
                continue

            total_sla_pen = self.sla_penalty_usd if rec["sla_violated"] else 0.0
            if total_sla_pen > 0.0:
                exps = 0.70 ** np.arange(m_total - 1, -1, -1, dtype=np.float64)
                sla_shares = total_sla_pen * (exps / np.sum(exps))
            else:
                sla_shares = np.zeros(m_total, dtype=np.float64)

            for k_idx, d_rec in enumerate(decisions):
                s_idx = d_rec["step_idx"]
                t_pos = d_rec["task_pos"]
                if not (0 <= s_idx < len(per_step) and 0 <= t_pos < per_step[s_idx].shape[0]):
                    continue

                if d_rec["is_defer"]:
                    if k_idx + 1 < m_total:
                        next_best = decisions[k_idx + 1]["best_now"]
                    elif rec["forced_cost_usd"] is not None:
                        next_best = rec["forced_cost_usd"]
                    elif rec["dispatch_cost_usd"] is not None:
                        next_best = rec["dispatch_cost_usd"]
                    else:
                        next_best = d_rec["pred_best_next"]
                    q_real = -(float(next_best) + float(d_rec["risk_cost"]) + float(sla_shares[k_idx]))
                else:
                    c_disp = d_rec["chosen_cost"] if d_rec["chosen_cost"] is not None else d_rec["best_now"]
                    q_real = -(float(c_disp) + float(sla_shares[k_idx]))

                per_step[s_idx][t_pos] = float(q_real - d_rec["state_baseline"])

        return per_step

    def step(self, actions: List[int], ctx: dict) -> Tuple[Optional[dict], float, bool, dict]:
        """
        Execute all task actions for current step, advance DatacenterClusterManager
        (including lower-layer convex MPC if enabled), settle exact physical costs & SLA,
        and return (next_ctx, reward, done, info).
        """
        t_step_start = perf_counter()
        decision_tasks = ctx["decision_tasks"]
        forced_tasks = ctx["forced_tasks"]
        if len(actions) != len(decision_tasks):
            raise ValueError(f"Expected {len(decision_tasks)} actions, got {len(actions)}")

        step_sla_viol = 0

        # 1. Forced overdue tasks -> route immediately to origin DC, charge SLA penalty once
        for task in forced_tasks:
            origin_idx = self.dc_id_to_idx[task.origin_dc_id]
            origin_name = self.dc_id_to_name[task.origin_dc_id]
            uid = getattr(task, "_hrl_uid", None)
            if uid is not None and uid in self.task_records:
                dc_costs, _, _ = self.estimate_task_dc_costs(task, ctx, for_credit=True, defer_steps=0)
                f_cost = float(dc_costs[origin_idx])
                self.task_records[uid]["forced_cost_usd"] = f_cost
                if self.task_records[uid]["dispatch_cost_usd"] is None:
                    self.task_records[uid]["dispatch_cost_usd"] = f_cost
            self.cluster.route_task(task, origin_name, self.current_time)
            self.totals["routed"] += 1
            if not getattr(task, "_hrl_sla_penalized", False):
                task._hrl_sla_penalized = True
                self._mark_task_sla_violated(task)
                step_sla_viol += 1

        # 2. Agent-decided tasks
        for task, act in zip(decision_tasks, actions):
            mapped = (int(act) + 1) if self.disable_defer_action else int(act)
            if mapped == 0:
                task.temporarily_deferred = True
                task._hrl_was_deferred = True
                self.deferred_tasks.append(task)
                self.totals["defer_decisions"] += 1
                self.deferred_unique_ids.add(id(task))
            else:
                dc_name = self.dc_names[mapped - 1]
                self.cluster.route_task(task, dc_name, self.current_time)
                self.totals["routed"] += 1

        # 3. Step physical cluster & lower-layer convex MPC
        results = self.cluster.step(self.current_time)
        step_elapsed_ms = 1000.0 * (perf_counter() - t_step_start)
        self.step_times_ms.append(step_elapsed_ms)

        tx_usd = float(results["transmission_cost_total_usd"])
        tx_co2_kg = float(results["transmission_emissions_total_kg"])
        tx_kwh = float(results["transmission_energy_total_kwh"])
        self.totals["tx_usd"] += tx_usd
        self.totals["tx_co2_kg"] += tx_co2_kg
        self.totals["tx_kwh"] += tx_kwh

        step_elec_usd = 0.0
        step_wear_usd = 0.0
        step_dc_co2_kg = 0.0
        step_mpc_ms = 0.0
        step_solve_ms = 0.0

        for idx, name in enumerate(self.dc_names):
            info = results["datacenter_infos"][name]
            dc_info = info["agent_dc"]
            common = info["__common__"]
            bat_info = info["agent_bat"]

            setpoint = float(dc_info["dc_crac_setpoint"])
            it_kw = float(dc_info["dc_ITE_total_power_kW"])
            facility_kw = float(dc_info["dc_total_power_kW"])
            grid_kwh = float(common["energy_consumption_kwh"])
            elec_usd = float(common["energy_cost_USD"])
            dc_co2_kg = float(common["carbon_emissions_kg"])
            price_kwh = float(common["price_USD_kwh"])
            ci_kg = float(common["ci"]) / 1000.0
            self.eff_price_samples.append(price_kwh + self.carbon_price * ci_kg)

            step_elec_usd += elec_usd
            step_dc_co2_kg += dc_co2_kg

            self.totals["grid_kwh"] += grid_kwh
            self.totals["elec_usd"] += elec_usd
            self.totals["dc_co2_kg"] += dc_co2_kg
            self.totals["facility_kwh"] += facility_kw * self.dt_h
            self.totals["it_kwh"] += it_kw * self.dt_h
            self.totals["water_m3"] += float(dc_info["dc_water_usage"]) / 1000.0
            self.setpoints.append(setpoint)

            if self.use_lower_mpc:
                z_temp = float(dc_info["dc_zone_temperature_c"])
                self.last_zone_temp[idx] = z_temp
                self.temp_errors_c.append(abs(z_temp - float(dc_info["dc_mpc_predicted_zone_c"])))
                sp_traj = np.asarray(
                    dc_info.get(
                        "dc_mpc_shadow_price_traj_usd_per_kwh_it",
                        np.full(MPC_HORIZON, float(dc_info["dc_mpc_shadow_price_usd_per_kwh_it"])),
                    ),
                    dtype=np.float64,
                )
                # Shift 16-step trajectory by +1 step so index 0 aligns with upcoming step t+1 (eliminating 1-step lag)
                self.last_shadow_price_traj[idx, :-1] = sp_traj[1:]
                self.last_shadow_price_traj[idx, -1] = sp_traj[-1]
                sp_val = (
                    float(self.last_shadow_price_traj[idx, 0])
                    if self.use_multi_period_sp
                    else float(dc_info["dc_mpc_shadow_price_usd_per_kwh_it"])
                )
                self.last_shadow_price[idx] = sp_val
                self.shadow_prices_history.append(sp_val)
                step_mpc_ms += float(dc_info["dc_mpc_control_ms"])
                step_solve_ms += float(dc_info["dc_mpc_solve_ms"])
                self.totals["tight_limit_slack"] += int(float(dc_info["dc_mpc_thermal_slack_c"]) > 1e-7)
                self.totals["thermal_dual_active"] += int(float(dc_info["dc_mpc_thermal_sensitivity"]) > 1e-7)

                wear_usd = float(bat_info["bat_degradation_usd"])
                step_wear_usd += wear_usd
                self.totals["wear_usd"] += wear_usd
                charge = float(bat_info["bat_charge_kw"])
                discharge = float(bat_info["bat_discharge_kw"])
                self.totals["charge_kwh"] += charge * self.dt_h
                self.totals["discharge_kwh"] += discharge * self.dt_h
                self.totals["charge_steps"] += int(charge > 1e-7)
                self.totals["discharge_steps"] += int(discharge > 1e-7)
                self.totals["simultaneous_steps"] += int(charge > 1e-7 and discharge > 1e-7)
                soc = float(bat_info["bat_soc"])
                self.last_soc[idx] = soc
                self.soc_values.append(soc)
            else:
                if "dc_zone_temperature_c" in dc_info:
                    self.last_zone_temp[idx] = dc_info["dc_zone_temperature_c"]
                else:
                    self.last_zone_temp[idx] = self.thermal.advance(
                        self.last_zone_temp[idx], setpoint, it_kw, self.rated_it_kw[idx]
                    )
                inst_pue = facility_kw / max(it_kw, 1e-6)
                sp_val = (price_kwh + self.carbon_price * ci_kg) * inst_pue
                self.last_shadow_price[idx] = sp_val
                self.last_shadow_price_traj[idx] = sp_val

            self.zone_temperatures.append(float(self.last_zone_temp[idx]))
            self.min_inlet_samples.append(dc_info.get("dc_min_inlet_c", self.last_zone_temp[idx]))
            self.max_inlet_samples.append(dc_info.get("dc_max_inlet_c", self.last_zone_temp[idx]))
            if "dc_mpc_predicted_hvac_kw" in dc_info:
                self.totals["hvac_kwh"] += dc_info["dc_HVAC_total_power_kW"] * self.dt_h
                self.totals["hvac_abs_err_kwh"] += abs(
                    dc_info["dc_mpc_predicted_hvac_kw"] - dc_info["dc_HVAC_total_power_kW"]) * self.dt_h

            for task in common["tasks_finished_this_step_objects"]:
                self.totals["finished"] += 1
                if not task.sla_met:
                    self.sla_causes[classify_sla_cause(task)] += 1
                    if getattr(task, "_hrl_was_deferred", False):
                        self.deferred_phys_causes[classify_physical_sla_subcause(task)] += 1
                    self._mark_task_sla_violated(task)
                    if not getattr(task, "_hrl_sla_penalized", False):
                        task._hrl_sla_penalized = True
                        step_sla_viol += 1

        if self.use_lower_mpc:
            self.mpc_times_ms.append(step_mpc_ms)
            self.solve_times_ms.append(step_solve_ms)

        # Advance clock
        self.step_idx += 1
        self.current_time = self.start_utc + self.step_idx * self.step_delta
        done = self.step_idx >= self.max_steps

        # 4. Terminal episode-end overdue check (blocks defer-past-episode-end reward hacking)
        end_overdue_unpenalized = 0
        if done:
            end_overdue_total = 0
            all_unfinished = (
                list(self.deferred_tasks)
                + [t for _, t, _ in self.cluster.in_transit_tasks]
                + [t for dc in self.dcs for t in dc.pending_tasks]
                + [t for dc in self.dcs for t in dc.running_tasks]
            )
            for task in all_unfinished:
                is_overdue = (
                    (task.finish_time is not None and task.finish_time > task.sla_deadline)
                    or (self.current_time > task.sla_deadline)
                )
                if is_overdue:
                    end_overdue_total += 1
                    self._mark_task_sla_violated(task)
                    if not getattr(task, "_hrl_sla_penalized", False):
                        task._hrl_sla_penalized = True
                        end_overdue_unpenalized += 1
            self.totals["end_overdue_unfinished"] = end_overdue_total
            step_sla_viol += end_overdue_unpenalized

        self.totals["penalized_sla_events"] += step_sla_viol

        # Unified physical USD step cost & reward
        step_co2_kg = step_dc_co2_kg + tx_co2_kg
        step_total_cost_usd = (
            step_elec_usd
            + step_wear_usd
            + tx_usd
            + self.carbon_price * step_co2_kg
            + self.sla_penalty_usd * step_sla_viol
        )
        reward = -step_total_cost_usd / self.reward_scale

        if not done:
            self._load_tasks_for_current_step()
            next_ctx = self.get_step_context()
        else:
            next_ctx = None

        step_info = {
            "step_cost_usd": step_total_cost_usd,
            "step_elec_usd": step_elec_usd,
            "step_wear_usd": step_wear_usd,
            "step_tx_usd": tx_usd,
            "step_co2_kg": step_co2_kg,
            "step_sla_viol": step_sla_viol,
        }
        return next_ctx, float(reward), done, step_info

    def _compute_remaining_backlog_it_kwh(self) -> float:
        """Compute committed remaining IT energy (kWh) of all unfinished tasks at window end."""
        rem_it_kwh = 0.0
        now = self.current_time
        for idx, dc in enumerate(self.dcs):
            for task in dc.running_tasks:
                if task.finish_time is not None and task.finish_time > now:
                    rem_h = (task.finish_time - now).total_seconds() / 3600.0
                else:
                    rem_h = 0.0
                if rem_h > 0.0:
                    rem_it_kwh += float(self.task_it_power_kw(task)[idx]) * rem_h
            for task in dc.pending_tasks:
                rem_it_kwh += float(self.task_it_power_kw(task)[idx]) * (float(task.duration) / 60.0)
        for _, task, dc_name in self.cluster.in_transit_tasks:
            idx = self.dc_names.index(dc_name)
            rem_it_kwh += float(self.task_it_power_kw(task)[idx]) * (float(task.duration) / 60.0)
        for task in self.deferred_tasks:
            idx = self.dc_id_to_idx[task.origin_dc_id]
            rem_it_kwh += float(self.task_it_power_kw(task)[idx]) * (float(task.duration) / 60.0)
        return rem_it_kwh

    def get_episode_summary(self, scenario: str, upper_strategy: str, seed: Optional[int] = None) -> dict:
        unfinished_running = sum(len(dc.running_tasks) for dc in self.dcs)
        unfinished_pending = sum(len(dc.pending_tasks) for dc in self.dcs)
        unfinished_transit = len(self.cluster.in_transit_tasks)
        unfinished_deferred = len(self.deferred_tasks)

        finished_violations = sum(self.sla_causes.values())
        end_overdue = int(self.totals["end_overdue_unfinished"])
        total_violations = finished_violations + end_overdue
        co2_kg = self.totals["dc_co2_kg"] + self.totals["tx_co2_kg"]
        carbon_usd = self.carbon_price * co2_kg
        operating_usd = self.totals["elec_usd"] + self.totals["wear_usd"] + self.totals["tx_usd"] + carbon_usd
        sla_usd = self.sla_penalty_usd * total_violations
        total_combined_usd = operating_usd + sla_usd

        # SoC inventory adjustment: value (initial - final) stored energy at mean effective price
        final_stored_kwh = (
            sum(dc.continuous_battery.energy_kwh for dc in self.dcs) if self.use_lower_mpc else 0.0
        )
        mean_eff_price = float(np.mean(self.eff_price_samples)) if self.eff_price_samples else 0.0
        soc_delta_usd = (self.initial_stored_kwh - final_stored_kwh) * mean_eff_price if self.use_lower_mpc else 0.0
        soc_adjusted_cost_usd = total_combined_usd + soc_delta_usd

        avg_pue = self.totals["facility_kwh"] / max(self.totals["it_kwh"], 1e-9)
        rem_backlog_it_kwh = self._compute_remaining_backlog_it_kwh()
        backlog_liability_usd = rem_backlog_it_kwh * avg_pue * mean_eff_price
        work_and_soc_adjusted_cost_usd = soc_adjusted_cost_usd + backlog_liability_usd

        overshoot = np.asarray(self.max_inlet_samples, dtype=np.float64) - self.thermal.maximum_c
        overshoot = overshoot[overshoot > 1e-7]
        quartiles = np.quantile(overshoot, [0.25, 0.5, 0.75]) if overshoot.size else [None, None, None]

        arrived = max(1, int(self.totals["arrived"]))
        finished = max(1, int(self.totals["finished"]))

        return {
            "Scenario": scenario,
            "Physics_Mode": self.sim_config["physics_mode"],
            "Zone_Upper_Limit_C": self.thermal.maximum_c,
            "Cold_Violation_Count": int(np.sum(np.asarray(self.min_inlet_samples) < 18 - 1e-7)),
            "Min_Inlet_Sample_C": min(self.min_inlet_samples, default=None),
            "Max_Inlet_Sample_C": max(self.max_inlet_samples, default=None),
            "MPC_HVAC_WAPE_Pct": (100 * self.totals["hvac_abs_err_kwh"] / self.totals["hvac_kwh"]
                                  if self.totals["hvac_kwh"] else None),
            "Upper_Strategy": upper_strategy,
            "Carbon_Price_USD_per_kg": self.carbon_price,
            "Steps": self.step_idx,
            "Seed": self.base_seed if seed is None else int(seed),
            "Start_UTC": self.start_utc.isoformat(),
            "Total_Combined_Cost_USD": total_combined_usd,
            "SoC_Adjusted_Cost_USD": soc_adjusted_cost_usd,
            "Work_And_SoC_Adjusted_Cost_USD": work_and_soc_adjusted_cost_usd,
            "Remaining_Backlog_IT_MWh": rem_backlog_it_kwh / 1000.0,
            "Operating_Cost_Incl_Carbon_USD": operating_usd,
            "Electricity_Cost_USD": self.totals["elec_usd"],
            "Battery_Degradation_USD": self.totals["wear_usd"],
            "TX_Cost_USD": self.totals["tx_usd"],
            "Carbon_Cost_USD": carbon_usd,
            "SLA_Penalty_USD": sla_usd,
            "Total_CO2_t": co2_kg / 1000.0,
            "DC_CO2_t": self.totals["dc_co2_kg"] / 1000.0,
            "TX_CO2_t": self.totals["tx_co2_kg"] / 1000.0,
            "Total_Energy_MWh": (self.totals["grid_kwh"] + self.totals["tx_kwh"]) / 1000.0,
            "DC_Grid_Energy_MWh": self.totals["grid_kwh"] / 1000.0,
            "TX_Energy_MWh": self.totals["tx_kwh"] / 1000.0,
            "Facility_Energy_MWh": self.totals["facility_kwh"] / 1000.0,
            "IT_Energy_MWh": self.totals["it_kwh"] / 1000.0,
            "Average_PUE": avg_pue,
            "Water_m3": self.totals["water_m3"],
            "Thermal_Violation_Count": int(overshoot.size),
            "Max_Zone_Temp_C": max(self.zone_temperatures) if self.zone_temperatures else None,
            "Thermal_Exceedance_Q1_C": float(quartiles[0]) if quartiles[0] is not None else None,
            "Thermal_Exceedance_Q2_C": float(quartiles[1]) if quartiles[1] is not None else None,
            "Thermal_Exceedance_Q3_C": float(quartiles[2]) if quartiles[2] is not None else None,
            "MPC_Tight_Limit_Slack_Site_Steps": int(self.totals["tight_limit_slack"]),
            "MPC_Active_Thermal_Dual_Site_Steps": int(self.totals["thermal_dual_active"]),
            "MPC_Max_Zone_Prediction_Error_C": max(self.temp_errors_c, default=0.0) if self.use_lower_mpc else None,
            "Min_Setpoint_C": min(self.setpoints) if self.setpoints else None,
            "Average_Setpoint_C": float(np.mean(self.setpoints)) if self.setpoints else None,
            "Max_Setpoint_C": max(self.setpoints) if self.setpoints else None,
            "SLA_Violation_All_Pct": 100.0 * total_violations / arrived,
            "SLA_Violation_Finished_Pct": 100.0 * finished_violations / finished,
            "SLA_Violation_Count": total_violations,
            "SLA_Finished_Violation_Count": finished_violations,
            "SLA_End_Overdue_Unfinished_Count": end_overdue,
            **{f"SLA_{cause}_Count": int(self.sla_causes[cause]) for cause in SLA_CAUSES},
            "SLA_explicit_defer_Count": int(self.sla_causes["explicit_defer"]),
            "SLA_defer_phys_transit_Count": int(
                self.deferred_phys_causes["transit_only"] + self.deferred_phys_causes["transit_dom_mixed"]
            ),
            "SLA_defer_phys_queue_Count": int(
                self.deferred_phys_causes["queue_only"] + self.deferred_phys_causes["queue_dom_mixed"]
            ),
            "Explicit_Defer_Decisions": int(self.totals["defer_decisions"]),
            "Explicit_Defer_Unique_Tasks": len(self.deferred_unique_ids),
            "Arrived_Tasks": int(self.totals["arrived"]),
            "Routed_Tasks": int(self.totals["routed"]),
            "Finished_Tasks": int(self.totals["finished"]),
            "Unfinished_Running": unfinished_running,
            "Unfinished_Pending": unfinished_pending,
            "Unfinished_In_Transit": unfinished_transit,
            "Unfinished_Deferred": unfinished_deferred,
            "Battery_Charge_kWh": self.totals["charge_kwh"],
            "Battery_Discharge_kWh": self.totals["discharge_kwh"],
            "Battery_Charge_Site_Steps": int(self.totals["charge_steps"]),
            "Battery_Discharge_Site_Steps": int(self.totals["discharge_steps"]),
            "Battery_Simultaneous_Site_Steps": int(self.totals["simultaneous_steps"]),
            "Battery_Min_SoC": min(self.soc_values) if self.soc_values else None,
            "Battery_Max_SoC": max(self.soc_values) if self.soc_values else None,
            "Battery_Initial_Stored_kWh": self.initial_stored_kwh if self.use_lower_mpc else None,
            "Battery_Final_Stored_kWh": final_stored_kwh if self.use_lower_mpc else None,
            "Average_Step_ms": float(np.mean(self.step_times_ms)) if self.step_times_ms else None,
            "Average_5_Site_MPC_ms": float(np.mean(self.mpc_times_ms)) if self.use_lower_mpc else None,
            "Average_5_Site_MPC_Solve_ms": float(np.mean(self.solve_times_ms)) if self.use_lower_mpc else None,
        }
