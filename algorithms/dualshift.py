"""DualShift: Two-Timescale Online Primal-Dual Spatiotemporal Carbon-Aware Scheduler.

Solves Capacitated Multi-Resource End-to-End Spatiotemporal Online Allocation with Deadlines (CM-SOAD):
  - M1 (DG-E2E): End-to-end marginal carbon (compute + calibrated mPUE + exact WAN transfer CO2)
                 with hard WAN-delay SLA feasibility gating.
  - M2 (PD-Shadow): Two-timescale coupled spatiotemporal shadow pricing:
      * Fast timescale: Buchbinder-Naor exponential packing barrier over a 24h 3-layer rolling
        occupancy calendar (running + in-transit/pending + Gauss-Seidel soft-booked deferred jobs).
      * Slow timescale: Agrawal-Devanur diurnal mirror ascent tracking recurring hour-of-day
        heterogeneous CPU/GPU/MEM congestion without offline retraining.
  - M3a (Deadline-Guard): Queue-wait-aware deadline-cliff safety barrier preventing deferred jobs
                          from colliding into saturated queues near their SLA deadlines.
  - M3b (Online-BiasCal): Optional strictly causal EWMA residual de-biasing & horizon uncertainty
                          margin for cross-year grid decarbonization drift.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data.network_cost.network_delay import get_transmission_delay
from envs.sustaindc.datacenter_model import calibrated_hvac_power_w
from utils.transmission_region_mapper import map_location_to_region

# Physical IT marginal power constants under calibrated physics_mode
CALIBRATED_W_PER_CORE = 5.2      # Midpoint incremental CPU W/core (4.4 W low load -> 5.9 W mid-high load)
CALIBRATED_W_PER_GPU = 240.0     # Midpoint V100 incremental W/GPU along log2(1+u)
WAN_KWH_PER_GB = 0.06            # Exact SustainCluster inter-DC WAN transfer energy intensity (kWh/GB)
MAX_FORECAST_HORIZON_H = 24
CALENDAR_SLOTS = 144             # 36 hours at 15-minute resolution (12h max defer + 24h execution)
ECI_SLOTS = 240                  # 60 hours at 15-minute resolution for unbiased exact-duration CO2 sums


@dataclass
class DualShiftConfig:
    """Configuration & clean ablation switches for DualShiftScheduler."""
    # Core ablation switches
    use_data_gravity: bool = True        # M1: WAN transfer CO2 + hard WAN-SLA feasibility gate
    use_fast_barrier: bool = True        # M2a: Buchbinder-Naor exponential soft-booked packing barrier
    use_diurnal_dual: bool = True        # M2b: Cross-day diurnal mirror ascent shadow price
    use_deadline_guard: bool = True      # M3a: Queue-wait-aware deadline-cliff protection
    use_forecast_calibrator: bool = False  # M3b: Online EWMA residual bias + uncertainty margin

    # Regime controls
    allow_defer: bool = True
    max_defer_hours: int = 12

    # Two-timescale primal-dual parameters (dimensionless, physically scaled by L_r)
    theta_barrier: float = 4.0           # Exponential barrier sharpness (Buchbinder-Naor)
    u_cap_exp: float = 1.35              # Cap utilization inside exp() to prevent overflow
    barrier_scale: float = 1.0           # Multiplier on physical price scale L_r (1.0 = exact theoretical L_r)
    diurnal_target_util: float = 0.78    # Target hourly utilization rho_target for slow dual ascent
    diurnal_lr: float = 0.15             # Slow dual mirror ascent learning rate eta_d
    diurnal_max_frac: float = 0.50       # Cap slow diurnal shadow price at 0.5 * L_r

    # Deadline-cliff guard parameters
    min_safe_slack_s: float = 1800.0     # Minimum 30-min slack buffer before disabling deferral
    queue_wait_mult: float = 2.0         # Multiply estimated DC queue wait when checking deadline cliff
    defer_tie_break_kg_per_h: float = 1e-4  # Tiny tie-break preferring immediate start on equal score

    # Online forecast calibrator parameters (M3b)
    ewma_alpha: float = 0.08             # Causal EWMA smoothing factor for residual bias & MAE
    uncertainty_gamma: float = 0.15      # Conservative uncertainty weight gamma * sigma_{j,h}
    calibrator_warmup_hours: int = 72    # Strictly causal pre-window warmup hours (<= t)

    # Optional multi-objective cost weight (USD -> kgCO2 equivalent; 0.0 = pure carbon minimization)
    cost_weight: float = 0.0

    # Refresh cadence for vectorized shadow-price prefix sums (every N task commits within a step)
    price_refresh_batch: int = 12


class OnlineForecastCalibrator:
    """
    Strictly causal online residual de-biasing and uncertainty tracker (M3b).

    At every hour t, observes exact realized CI_j(t) and computes realized errors against
    past predictions issued at (t - h) for h = 1..24:
        e_{j,h} = CI_j(t) - CI_hat_j(t - h, h)
    Updates EWMA bias b_{j,h} and EWMA absolute residual sigma_{j,h}, outputting:
        CI_tilde_j(t + h) = max(1.0, CI_hat_j(t, h) + b_{j,h}) + gamma * sigma_{j,h}
    for h >= 1, while keeping h = 0 exact (CI_tilde_j(t, 0) = CI_j(t)).
    """

    def __init__(self, locations: List[str], alpha: float = 0.08, gamma: float = 0.15, warmup_hours: int = 72):
        self.locations = list(locations)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.warmup_hours = int(max(0, warmup_hours))
        self.bias = {loc: np.zeros(MAX_FORECAST_HORIZON_H + 1, dtype=np.float64) for loc in self.locations}
        self.sigma = {loc: np.zeros(MAX_FORECAST_HORIZON_H + 1, dtype=np.float64) for loc in self.locations}
        self._last_hour_seen = -1

    def reset(self):
        for loc in self.locations:
            self.bias[loc].fill(0.0)
            self.sigma[loc].fill(0.0)
        self._last_hour_seen = -1

    def observe_and_calibrate(self, forecast_dict: Dict[str, np.ndarray], h_idx: int) -> Dict[str, np.ndarray]:
        """Update strictly causal residual stats if hour advanced, and return calibrated 25-step rows."""
        if h_idx != self._last_hour_seen:
            # On first step, warm up strictly causally over [h_idx - warmup_hours, h_idx] (only past <= t)
            if self._last_hour_seen < 0:
                start_h = max(MAX_FORECAST_HORIZON_H, h_idx - self.warmup_hours)
            else:
                start_h = self._last_hour_seen + 1
            for cur_h in range(max(MAX_FORECAST_HORIZON_H, start_h), h_idx + 1):
                for loc in self.locations:
                    table = forecast_dict[loc]
                    realized = float(table[cur_h, 0])
                    b = self.bias[loc]
                    s = self.sigma[loc]
                    for lead in range(1, MAX_FORECAST_HORIZON_H + 1):
                        prev_h = cur_h - lead
                        if prev_h < 0:
                            continue
                        err = realized - float(table[prev_h, lead])
                        b[lead] = (1.0 - self.alpha) * b[lead] + self.alpha * err
                        s[lead] = (1.0 - self.alpha) * s[lead] + self.alpha * abs(err)
            self._last_hour_seen = h_idx

        out = {}
        for loc in self.locations:
            raw = forecast_dict[loc][h_idx].astype(np.float64)
            cal = raw.copy()
            # h = 0 is exact current CI; calibrate h = 1..24
            cal[1:] = np.maximum(1.0, raw[1:] + self.bias[loc][1:]) + self.gamma * self.sigma[loc][1:]
            out[loc] = cal
        return out


class SpatiotemporalResourceCalendar:
    """
    Rolling 24h (96 x 15-min slots) multi-resource occupancy calendar across all DCs.

    Tracks 3 layers:
      1. base_occ:  Exact running_tasks (remaining duration) + in_transit_tasks + pending_tasks
                    + same-step immediately dispatched reservations.
      2. book_occ:  Gauss-Seidel soft-booked future reservations of currently deferred tasks.
      3. cap:       Total (cores, gpus, mem) capacity per DC.
    """

    def __init__(self, n_dc: int, caps_c: np.ndarray, caps_g: np.ndarray, caps_m: np.ndarray):
        self.n_dc = n_dc
        self.H = CALENDAR_SLOTS
        # Shape: (3, n_dc, H) for [CPU, GPU, MEM]
        self.caps = np.stack([caps_c, caps_g, caps_m], axis=0).astype(np.float64)  # (3, n_dc)
        self.inv_caps = 1.0 / np.maximum(self.caps, 1e-9)
        self.base_occ = np.zeros((3, n_dc, self.H), dtype=np.float64)
        self.book_occ = np.zeros((3, n_dc, self.H), dtype=np.float64)

    def reset(self):
        self.base_occ.fill(0.0)
        self.book_occ.fill(0.0)

    def sync_from_cluster(self, dcs_list: list, in_transit_tasks: list, dc_name_to_idx: Dict[str, int], cur_epoch: float):
        """Rebuild exact base_occ from running, pending, and in-transit tasks; shift book_occ left by 1 slot."""
        H = self.H
        diff = np.zeros((3, self.n_dc, H + 1), dtype=np.float64)

        for j, (dc_name, dc) in enumerate(dcs_list):
            # 1. Exact running tasks with known finish_time
            for t in dc.running_tasks:
                rem_s = t.finish_time.timestamp() - cur_epoch
                if rem_s <= 0.0:
                    continue
                rem_k = min(H, max(1, int(math.ceil(rem_s / 900.0))))
                diff[0, j, 0] += t.cores_req
                diff[0, j, rem_k] -= t.cores_req
                diff[1, j, 0] += t.gpu_req
                diff[1, j, rem_k] -= t.gpu_req
                diff[2, j, 0] += t.mem_req
                diff[2, j, rem_k] -= t.mem_req

            # 2. Queued pending backlog (immediate head-of-line pressure)
            for t in dc.pending_tasks:
                dur_k = min(H, max(1, int(math.ceil(max(15.0, float(t.duration)) / 15.0))))
                diff[0, j, 0] += t.cores_req
                diff[0, j, dur_k] -= t.cores_req
                diff[1, j, 0] += t.gpu_req
                diff[1, j, dur_k] -= t.gpu_req
                diff[2, j, 0] += t.mem_req
                diff[2, j, dur_k] -= t.mem_req

        # 3. In-transit WAN tasks arriving in future slots
        for arrival_ts, t, dc_name in in_transit_tasks:
            j = dc_name_to_idx.get(dc_name)
            if j is None:
                continue
            arr_k = max(0, int(math.ceil((arrival_ts.timestamp() - cur_epoch) / 900.0)))
            if arr_k >= H:
                continue
            dur_k = max(1, int(math.ceil(max(15.0, float(t.duration)) / 15.0)))
            en_k = min(H, arr_k + dur_k)
            diff[0, j, arr_k] += t.cores_req
            diff[0, j, en_k] -= t.cores_req
            diff[1, j, arr_k] += t.gpu_req
            diff[1, j, en_k] -= t.gpu_req
            diff[2, j, arr_k] += t.mem_req
            diff[2, j, en_k] -= t.mem_req

        self.base_occ = np.maximum(0.0, np.cumsum(diff[:, :, :H], axis=2))
        # Shift previous step's soft-booking calendar left by 1 slot (time advanced 15 min)
        self.book_occ[:, :, :-1] = self.book_occ[:, :, 1:]
        self.book_occ[:, :, -1] = 0.0

    def add_base(self, j: int, st_k: int, en_k: int, c: float, g: float, m: float):
        if st_k >= self.H:
            return
        en = min(self.H, en_k)
        if en <= st_k:
            return
        self.base_occ[0, j, st_k:en] += c
        self.base_occ[1, j, st_k:en] += g
        self.base_occ[2, j, st_k:en] += m

    def add_booking(self, j: int, st_k: int, en_k: int, c: float, g: float, m: float):
        if st_k >= self.H:
            return
        en = min(self.H, en_k)
        if en <= st_k:
            return
        self.book_occ[0, j, st_k:en] += c
        self.book_occ[1, j, st_k:en] += g
        self.book_occ[2, j, st_k:en] += m

    def release_booking(self, j: int, st_k: int, en_k: int, c: float, g: float, m: float):
        if st_k >= self.H:
            return
        st = max(0, st_k)
        en = min(self.H, en_k)
        if en <= st:
            return
        self.book_occ[0, j, st:en] = np.maximum(0.0, self.book_occ[0, j, st:en] - c)
        self.book_occ[1, j, st:en] = np.maximum(0.0, self.book_occ[1, j, st:en] - g)
        self.book_occ[2, j, st:en] = np.maximum(0.0, self.book_occ[2, j, st:en] - m)

    def get_total_util(self) -> np.ndarray:
        """Return total projected utilization u[r, j, k] of shape (3, n_dc, H)."""
        return (self.base_occ + self.book_occ) * self.inv_caps[:, :, None]


class TwoTimescaleDualPricer:
    """
    Computes physically scaled two-timescale spatiotemporal shadow prices:
        lam[r, j, k] = diurnal_lam[r, j, hod(k)] + Phi_r(u[r, j, k])
    in exact units of kgCO2 / (resource_unit * 15-min slot).
    """

    def __init__(self, n_dc: int, caps_c: np.ndarray, caps_m: np.ndarray, cfg: DualShiftConfig):
        self.n_dc = n_dc
        self.cfg = cfg
        # Slow-timescale diurnal dual table: (3, n_dc, 24) in kgCO2 / (unit * 15m-slot)
        self.diurnal_lam = np.zeros((3, n_dc, 24), dtype=np.float64)
        self._mem_scale_ratio = np.mean(caps_c / np.maximum(caps_m, 1.0))
        self._last_updated_hour_key = None
        self._hour_util_accum = np.zeros((3, n_dc), dtype=np.float64)
        self._hour_util_count = 0

    def reset(self):
        self.diurnal_lam.fill(0.0)
        self._last_updated_hour_key = None
        self._hour_util_accum.fill(0.0)
        self._hour_util_count = 0

    def compute_physical_L(self, ci_spread_kg_kwh: float, mean_mpue: float = 1.24) -> np.ndarray:
        """Exact theoretical single-slot physical carbon value ceiling L_r (kgCO2 / unit / 15m-slot)."""
        base = max(0.05, ci_spread_kg_kwh) * mean_mpue * 0.25 * self.cfg.barrier_scale
        L_c = base * (CALIBRATED_W_PER_CORE / 1000.0)
        L_g = base * (CALIBRATED_W_PER_GPU / 1000.0)
        L_m = L_c * self._mem_scale_ratio  # Protects against RAM exhaustion on same carbon scale
        return np.array([L_c, L_g, L_m], dtype=np.float64)

    def record_realized_step_and_update_diurnal(
        self, dcs_list: list, cur_ts: pd.Timestamp, ci_spread_kg_kwh: float, mean_mpue: float
    ):
        """Accumulate realized utilization and perform slow diurnal mirror ascent at each hour boundary."""
        if not self.cfg.use_diurnal_dual:
            return
        hour_key = (cur_ts.dayofyear, cur_ts.hour)
        if self._last_updated_hour_key is not None and hour_key != self._last_updated_hour_key and self._hour_util_count > 0:
            prev_hod = self._last_updated_hour_key[1]
            avg_u = self._hour_util_accum / self._hour_util_count
            L_vec = self.compute_physical_L(ci_spread_kg_kwh, mean_mpue)
            max_diurnal = self.cfg.diurnal_max_frac * L_vec[:, None]
            grad = avg_u - self.cfg.diurnal_target_util
            self.diurnal_lam[:, :, prev_hod] = np.clip(
                self.diurnal_lam[:, :, prev_hod] + (self.cfg.diurnal_lr * L_vec[:, None]) * grad,
                0.0,
                max_diurnal,
            )
            self._hour_util_accum.fill(0.0)
            self._hour_util_count = 0

        self._last_updated_hour_key = hour_key
        for j, (_, dc) in enumerate(dcs_list):
            self._hour_util_accum[0, j] += (dc.total_cores - dc.available_cores) / max(dc.total_cores, 1e-9)
            self._hour_util_accum[1, j] += (dc.total_gpus - dc.available_gpus) / max(dc.total_gpus, 1e-9)
            self._hour_util_accum[2, j] += (dc.total_mem_GB - dc.available_mem) / max(dc.total_mem_GB, 1e-9)
        self._hour_util_count += 1

    def compute_price_prefix_sums(
        self, total_util: np.ndarray, cur_hod: int, cur_min: int, ci_spread_kg_kwh: float, mean_mpue: float
    ) -> np.ndarray:
        """
        Return cumulative sum array `price_cs` of shape (3, n_dc, H + 1) so that the total
        shadow price over slots [st_k, en_k) for resource r at DC j is:
            price_cs[r, j, en_k] - price_cs[r, j, st_k]
        """
        H = total_util.shape[2]
        lam = np.zeros_like(total_util)
        L_vec = self.compute_physical_L(ci_spread_kg_kwh, mean_mpue)

        if self.cfg.use_fast_barrier:
            theta = self.cfg.theta_barrier
            denom = math.expm1(theta)
            u_clamped = np.clip(total_util, 0.0, self.cfg.u_cap_exp)
            fast_phi = (L_vec[:, None, None] / denom) * np.expm1(theta * u_clamped)
            lam += fast_phi

        if self.cfg.use_diurnal_dual:
            # Map each future 15-min slot k to its hour-of-day (0..23)
            base_q = cur_hod * 4 + (cur_min // 15)
            hod_idx = ((base_q + np.arange(H)) // 4) % 24
            lam += self.diurnal_lam[:, :, hod_idx]

        price_cs = np.zeros((3, self.n_dc, H + 1), dtype=np.float64)
        price_cs[:, :, 1:] = np.cumsum(lam, axis=2)
        return price_cs


class DualShiftScheduler:
    """
    Complete closed-loop online scheduler implementing DualShift (and all ablation variants).

    Drives `TaskSchedulingEnv` in `manual_rl` mode via `step_dispatch(...)` before `env.step([])`,
    matching exact SustainCluster transmission delay, accounting, and episode boundary rules.
    """

    def __init__(self, cfg: DualShiftConfig, forecast_dict: Dict[str, np.ndarray], year_offsets: Dict[int, int]):
        self.cfg = cfg
        self.forecast_dict = forecast_dict
        self.year_offsets = year_offsets

        self.calendar: Optional[SpatiotemporalResourceCalendar] = None
        self.pricer: Optional[TwoTimescaleDualPricer] = None
        self.calibrator: Optional[OnlineForecastCalibrator] = None
        self.deferred_buffer: List = []
        self.delay_params: Dict[Tuple[int, int], Tuple[float, float]] = {}
        self.tx_cost_per_gb: Dict[Tuple[int, int], float] = {}
        self.total_defer_steps: int = 0
        self.routed_tasks: int = 0
        self.kept_local_count: int = 0
        self.deadline_guarded_count: int = 0

    def reset(self, cluster):
        dcs_list = list(cluster.datacenters.items())
        n_dc = len(dcs_list)
        caps_c = np.array([float(dc.total_cores) for _, dc in dcs_list])
        caps_g = np.array([float(dc.total_gpus) for _, dc in dcs_list])
        caps_m = np.array([float(dc.total_mem_GB) for _, dc in dcs_list])

        self.calendar = SpatiotemporalResourceCalendar(n_dc, caps_c, caps_g, caps_m)
        self.pricer = TwoTimescaleDualPricer(n_dc, caps_c, caps_m, self.cfg)
        self.calibrator = OnlineForecastCalibrator(
            [dc.location for _, dc in dcs_list],
            alpha=self.cfg.ewma_alpha,
            gamma=self.cfg.uncertainty_gamma,
            warmup_hours=self.cfg.calibrator_warmup_hours,
        )
        self.deferred_buffer = []
        self.total_defer_steps = 0
        self.routed_tasks = 0
        self.kept_local_count = 0
        self.deadline_guarded_count = 0

        # Precompute linear WAN delay (s/GB, rtt_s) and egress cost ($/GB) per (src_id, dst_id)
        self.delay_params.clear()
        self.tx_cost_per_gb.clear()
        for _, dc_src in dcs_list:
            src_reg = map_location_to_region(dc_src.location, cluster.cloud_provider)
            for _, dc_dst in dcs_list:
                if dc_src.dc_id == dc_dst.dc_id:
                    self.delay_params[(dc_src.dc_id, dc_dst.dc_id)] = (0.0, 0.0)
                    self.tx_cost_per_gb[(dc_src.dc_id, dc_dst.dc_id)] = 0.0
                else:
                    d0 = get_transmission_delay(dc_src.location, dc_dst.location, cluster.cloud_provider, 0.0)
                    d1 = get_transmission_delay(dc_src.location, dc_dst.location, cluster.cloud_provider, 1.0)
                    self.delay_params[(dc_src.dc_id, dc_dst.dc_id)] = (d1 - d0, d0)
                    dst_reg = map_location_to_region(dc_dst.location, cluster.cloud_provider)
                    self.tx_cost_per_gb[(dc_src.dc_id, dc_dst.dc_id)] = float(
                        cluster.transmission_matrix.loc[src_reg, dst_reg]
                    )

    def _ts_to_global_hour(self, ts: pd.Timestamp) -> int:
        return self.year_offsets[ts.year] + (ts.dayofyear - 1) * 24 + ts.hour

    def _compute_dc_mpues(self, dcs_list: list) -> np.ndarray:
        """Compute instantaneous calibrated marginal PUE per DC (5 lightweight scalar calls/step)."""
        mpues = np.ones(len(dcs_list), dtype=np.float64)
        for j, (_, dc) in enumerate(dcs_list):
            amb_t, _, wb_t, _ = dc.weather_manager.get_current_state()
            u_est = 0.5 * (
                (dc.total_cores - dc.available_cores) / max(dc.total_cores, 1e-9)
                + (dc.total_gpus - dc.available_gpus) / max(dc.total_gpus, 1e-9)
            )
            p_base = max(100e3, float(np.clip(u_est, 0.15, 0.90)) * 1000e3)
            h0, _, _ = calibrated_hvac_power_w(p_base, 1000e3, float(amb_t), float(wb_t))
            h1, _, _ = calibrated_hvac_power_w(p_base + 20e3, 1000e3, float(amb_t), float(wb_t))
            mpues[j] = 1.0 + (h1 - h0) / 20e3
        return mpues

    def _estimate_dc_queue_wait_s(self, dcs_list: list) -> np.ndarray:
        """Estimate expected queue drain wait (seconds) at each DC from pending backlog."""
        waits = np.zeros(len(dcs_list), dtype=np.float64)
        for j, (_, dc) in enumerate(dcs_list):
            if not dc.pending_tasks:
                continue
            pend_gpu_min = 0.0
            pend_cpu_min = 0.0
            for t in dc.pending_tasks:
                d_m = max(15.0, float(t.duration))
                pend_gpu_min += t.gpu_req * d_m
                pend_cpu_min += t.cores_req * d_m
            # Approximate drain rate: active fleet turns over ~50% capacity per avg job duration
            w_g = (pend_gpu_min / max(dc.total_gpus * 0.5, 1.0)) * 60.0
            w_c = (pend_cpu_min / max(dc.total_cores * 0.5, 1.0)) * 60.0
            waits[j] = max(w_g, w_c)
        return waits

    def step_dispatch(self, env, end_epoch: float):
        """Perform one online primal-dual dispatch/defer step before `env.step([])`."""
        cluster = env.cluster_manager
        cur_ts = env.current_time
        cur_epoch = cur_ts.timestamp()
        dcs_list = list(cluster.datacenters.items())
        n_dc = len(dcs_list)
        dc_name_to_idx = {name: j for j, (name, _) in enumerate(dcs_list)}
        dc_id_to_idx = {dc.dc_id: j for j, (_, dc) in enumerate(dcs_list)}

        # 1. Gather arriving + deferred tasks and cache task timestamps once
        new_tasks = list(env.current_tasks)
        env.current_tasks = []
        for t in new_tasks:
            d_min = max(15.0, float(t.duration))
            t._dur_min = d_min
            t._dur_k = max(1, int(math.ceil(d_min / 15.0)))
            t._dur_s = d_min * 60.0
            t._it_kw = (t.cores_req * CALIBRATED_W_PER_CORE + t.gpu_req * CALIBRATED_W_PER_GPU) / 1000.0
            t._sla_epoch = t.sla_deadline.timestamp()
            t._latest_start_epoch = min(t._sla_epoch, end_epoch) - t._dur_s
            t._booking = None

        active_tasks = self.deferred_buffer + new_tasks
        self.deferred_buffer = []

        # 2. Sync rolling 24h calendar with realized running/pending/in-transit tasks
        self.calendar.sync_from_cluster(dcs_list, cluster.in_transit_tasks, dc_name_to_idx, cur_epoch)

        # 3. Get forecast rows (raw or EWMA-calibrated M3b) & instantaneous calibrated mPUE
        h_idx = self._ts_to_global_hour(cur_ts)
        if self.cfg.use_forecast_calibrator:
            f_rows_by_loc = self.calibrator.observe_and_calibrate(self.forecast_dict, h_idx)
        else:
            f_rows_by_loc = {dc.location: self.forecast_dict[dc.location][h_idx] for _, dc in dcs_list}

        mpues = self._compute_dc_mpues(dcs_list)
        mean_mpue = float(mpues.mean())
        curr_cis_kg = np.array([float(f_rows_by_loc[dc.location][0]) / 1000.0 for _, dc in dcs_list])
        ci_spread_kg = float(np.max(curr_cis_kg) - np.min(curr_cis_kg))

        # Slow diurnal dual mirror ascent update (M2b)
        self.pricer.record_realized_step_and_update_diurnal(dcs_list, cur_ts, ci_spread_kg, mean_mpue)

        if not active_tasks:
            return

        # 4. Precompute 15-min effective carbon prefix sums eci_cs[j, k] in kgCO2 / kWh_IT per 15m-slot
        #    over ECI_SLOTS = 240 (60h) so every (off_h, j) candidate integrates over the EXACT same dur_k!
        H = CALENDAR_SLOTS
        H_ECI = ECI_SLOTS
        eci_cs = np.zeros((n_dc, H_ECI + 1), dtype=np.float64)
        tail_eci = np.zeros(n_dc, dtype=np.float64)
        ci_rows_kg = np.zeros((n_dc, MAX_FORECAST_HORIZON_H + 1), dtype=np.float64)
        prices_usd_kwh = np.zeros(n_dc, dtype=np.float64)
        h_map_eci = np.minimum(MAX_FORECAST_HORIZON_H, np.arange(H_ECI) // 4)
        for j, (_, dc) in enumerate(dcs_list):
            row = f_rows_by_loc[dc.location].astype(np.float64) / 1000.0
            ci_rows_kg[j] = row
            eci_cs[j, 1:] = np.cumsum(row[h_map_eci] * mpues[j])
            tail_eci[j] = row[MAX_FORECAST_HORIZON_H] * mpues[j]
            prices_usd_kwh[j] = float(dc.price_manager.get_current_price()) / 1000.0

        def _exact_comp_co2(j_idx: int, st: int, dk: int, e_slot: float) -> float:
            en = st + dk
            if en <= H_ECI:
                return float(eci_cs[j_idx, en] - eci_cs[j_idx, st]) * e_slot
            st_c = min(st, H_ECI)
            in_grid = float(eci_cs[j_idx, H_ECI] - eci_cs[j_idx, st_c])
            extra_slots = en - max(st, H_ECI)
            return (in_grid + extra_slots * float(tail_eci[j_idx])) * e_slot

        # 5. Initial shadow-price prefix sums & DC queue wait estimates
        use_any_shadow = self.cfg.use_fast_barrier or self.cfg.use_diurnal_dual
        price_cs = (
            self.pricer.compute_price_prefix_sums(
                self.calendar.get_total_util(), cur_ts.hour, cur_ts.minute, ci_spread_kg, mean_mpue
            )
            if use_any_shadow
            else None
        )
        dc_waits_s = self._estimate_dc_queue_wait_s(dcs_list)

        # Same-step immediate resource availability tracker (for hard physical admission)
        avail_c = np.array([float(dc.available_cores) for _, dc in dcs_list])
        avail_g = np.array([float(dc.available_gpus) for _, dc in dcs_list])
        avail_m = np.array([float(dc.available_mem) for _, dc in dcs_list])

        # Sort active tasks by ascending remaining slack (EDF: urgent tasks claim scarce slots first!)
        active_tasks.sort(key=lambda t: t._latest_start_epoch)

        max_defer_h = self.cfg.max_defer_hours if self.cfg.allow_defer else 0
        commits_since_refresh = 0
        refresh_batch = max(1, self.cfg.price_refresh_batch)
        cw = self.cfg.cost_weight
        tie_break = self.cfg.defer_tie_break_kg_per_h
        use_dg = self.cfg.use_data_gravity
        use_guard = self.cfg.use_deadline_guard
        min_safe_s = self.cfg.min_safe_slack_s
        q_wait_mult = self.cfg.queue_wait_mult
        min_dc_wait = float(np.min(dc_waits_s))
        global_safe_margin_s = max(min_safe_s, q_wait_mult * min_dc_wait)
        dest_margins_s = [max(min_safe_s, q_wait_mult * float(dc_waits_s[j])) for j in range(n_dc)]
        dc_ids = [dc.dc_id for _, dc in dcs_list]

        # Pre-extract pure Python lists for fast scalar indexing in inner loop
        eci_list = eci_cs.tolist()
        tail_list = tail_eci.tolist()
        ci_rows_list = ci_rows_kg.tolist()
        p0_list = price_cs[0].tolist() if use_any_shadow else None
        p1_list = price_cs[1].tolist() if use_any_shadow else None
        p2_list = price_cs[2].tolist() if use_any_shadow else None

        for task in active_tasks:
            # Gauss-Seidel: release previous step's soft booking (shifted left by 1) before re-evaluating
            if task._booking is not None:
                bj, bst, ben = task._booking
                self.calendar.release_booking(bj, bst - 1, ben - 1, task.cores_req, task.gpu_req, task.mem_req)
                task._booking = None

            dur_k = task._dur_k
            dur_s = task._dur_s
            e_slot_kwh = task._it_kw * 0.25  # kWh per 15-min slot
            c_req = task.cores_req
            g_req = task.gpu_req
            m_req = task.mem_req
            bw_gb = task.bandwidth_gb
            bw_kwh = bw_gb * WAN_KWH_PER_GB
            orig_id = task.origin_dc_id
            orig_j = dc_id_to_idx[orig_id]
            ci_orig_row = ci_rows_list[orig_j]
            rem_sla_s = task._sla_epoch - cur_epoch
            slack_s = task._latest_start_epoch - cur_epoch

            # Queue-wait-aware deadline cliff guard (M3a)
            if use_guard:
                if slack_s <= global_safe_margin_s:
                    max_slack_h = 0
                    self.deadline_guarded_count += 1
                else:
                    max_slack_h = min(max_defer_h, max(0, int((slack_s - global_safe_margin_s * 0.5) // 3600)))
            else:
                max_slack_h = min(max_defer_h, max(0, int(slack_s // 3600)))

            best_score = float("inf")
            best_choice = None  # (off_h, j, tx_k)

            # Best emergency immediate fallback if all DCs fail hard gate
            best_emerg_score = float("inf")
            best_emerg_j = orig_j

            for j in range(n_dc):
                can_now = avail_c[j] >= c_req and avail_g[j] >= g_req and avail_m[j] >= m_req
                slope_s, rtt_s = self.delay_params[(orig_id, dc_ids[j])]
                delay_s = slope_s * bw_gb + rtt_s
                tx_k = int(math.ceil(delay_s / 900.0)) if delay_s >= 900.0 else 0

                # Exact WAN data-gravity carbon & cost penalty (M1)
                if j == orig_j:
                    tx_co2_0 = 0.0
                    tx_cost_usd = 0.0
                else:
                    h_tx0 = tx_k // 4
                    if h_tx0 > MAX_FORECAST_HORIZON_H:
                        h_tx0 = MAX_FORECAST_HORIZON_H
                    tx_co2_0 = (bw_kwh * ci_orig_row[h_tx0]) if use_dg else 0.0
                    tx_cost_usd = bw_gb * self.tx_cost_per_gb[(orig_id, dc_ids[j])]

                dc_elec_usd = (e_slot_kwh * dur_k * mpues[j] * prices_usd_kwh[j]) if cw > 0.0 else 0.0
                cost_term = cw * (dc_elec_usd + tx_cost_usd) if cw > 0.0 else 0.0

                # Hard continuous WAN-SLA feasibility check (M1)
                wan_sla_ok = (not use_dg) or (delay_s + dur_s <= rem_sla_s) or (j == orig_j)

                eci_j = eci_list[j]
                tail_j = tail_list[j]
                en0_eci = tx_k + dur_k
                if en0_eci <= H_ECI:
                    comp_co2_0 = (eci_j[en0_eci] - eci_j[tx_k]) * e_slot_kwh
                else:
                    st_c = tx_k if tx_k < H_ECI else H_ECI
                    comp_co2_0 = ((eci_j[H_ECI] - eci_j[st_c]) + (en0_eci - max(tx_k, H_ECI)) * tail_j) * e_slot_kwh
                e2e_0 = comp_co2_0 + tx_co2_0 + cost_term

                emerg_pen = (0.0 if can_now else 50.0 + dc_waits_s[j] / 60.0) + (0.0 if wan_sla_ok else 100.0)
                if e2e_0 + emerg_pen < best_emerg_score:
                    best_emerg_score = e2e_0 + emerg_pen
                    best_emerg_j = j

                if use_any_shadow:
                    p0_j = p0_list[j]
                    p1_j = p1_list[j]
                    p2_j = p2_list[j]

                # --- Candidate 1: Immediate Dispatch (off_h = 0) ---
                if can_now and wan_sla_ok:
                    sc0 = e2e_0
                    if use_any_shadow:
                        st0_cal = tx_k if tx_k < H - 1 else H - 1
                        en0_cal = en0_eci if en0_eci < H else H
                        sc0 += (
                            (p0_j[en0_cal] - p0_j[st0_cal]) * c_req
                            + (p1_j[en0_cal] - p1_j[st0_cal]) * g_req
                            + (p2_j[en0_cal] - p2_j[st0_cal]) * m_req
                        )
                    if sc0 < best_score:
                        best_score = sc0
                        best_choice = (0, j, tx_k)

                # --- Candidate 2: Deferred Dispatch (off_h = 1..max_h_j) ---
                if max_slack_h >= 1:
                    max_h_j = min(
                        max_slack_h,
                        int(max(0.0, (slack_s - delay_s) // 3600)),
                        max(0, (H - 4 - tx_k) // 4),
                    )
                    if use_guard and max_h_j >= 1:
                        max_h_j = min(max_h_j, max(0, int((slack_s - delay_s - dest_margins_s[j] * 0.5) // 3600)))

                    tx_h_off = tx_k // 4
                    is_remote_dg = use_dg and (j != orig_j)
                    for off_h in range(1, max_h_j + 1):
                        st_k = off_h * 4 + tx_k
                        en_eci = st_k + dur_k
                        if en_eci <= H_ECI:
                            comp_co2 = (eci_j[en_eci] - eci_j[st_k]) * e_slot_kwh
                        else:
                            st_c = st_k if st_k < H_ECI else H_ECI
                            comp_co2 = ((eci_j[H_ECI] - eci_j[st_c]) + (en_eci - max(st_k, H_ECI)) * tail_j) * e_slot_kwh

                        if is_remote_dg:
                            ho = off_h + tx_h_off
                            if ho > MAX_FORECAST_HORIZON_H:
                                ho = MAX_FORECAST_HORIZON_H
                            tx_co2_f = bw_kwh * ci_orig_row[ho]
                        else:
                            tx_co2_f = 0.0

                        sc = comp_co2 + tx_co2_f + cost_term + tie_break * off_h
                        if use_any_shadow:
                            en_cal = en_eci if en_eci < H else H
                            sc += (
                                (p0_j[en_cal] - p0_j[st_k]) * c_req
                                + (p1_j[en_cal] - p1_j[st_k]) * g_req
                                + (p2_j[en_cal] - p2_j[st_k]) * m_req
                            )
                        if sc < best_score:
                            best_score = sc
                            best_choice = (off_h, j, tx_k)

            # Execute primal decision
            if best_choice is not None and best_choice[0] > 0:
                off_h, bj, tx_k = best_choice
                st_k = off_h * 4 + tx_k
                en_k = min(H, st_k + dur_k)
                self.calendar.add_booking(bj, st_k, en_k, task.cores_req, task.gpu_req, task.mem_req)
                task._booking = (bj, st_k, en_k)
                self.deferred_buffer.append(task)
                self.total_defer_steps += 1
            else:
                if best_choice is not None:
                    _, dest_j, tx_k = best_choice
                else:
                    # All DCs currently busy & no feasible future slot found: if still safe slack, defer 1 step
                    if max_slack_h >= 1 and self.cfg.allow_defer:
                        self.deferred_buffer.append(task)
                        self.total_defer_steps += 1
                        continue
                    dest_j = best_emerg_j
                    slope_s, rtt_s = self.delay_params[(task.origin_dc_id, dcs_list[dest_j][1].dc_id)]
                    delay_s = slope_s * task.bandwidth_gb + rtt_s
                    tx_k = int(math.ceil(delay_s / 900.0)) if delay_s >= 900.0 else 0

                dest_name, dest_dc = dcs_list[dest_j]
                avail_c[dest_j] -= task.cores_req
                avail_g[dest_j] -= task.gpu_req
                avail_m[dest_j] -= task.mem_req
                self.calendar.add_base(dest_j, tx_k, min(H, tx_k + dur_k), task.cores_req, task.gpu_req, task.mem_req)
                cluster.route_task(task, dest_name, cur_ts, logger=None)
                self.routed_tasks += 1
                if dest_dc.dc_id == task.origin_dc_id:
                    self.kept_local_count += 1

            # Periodic fast refresh of shadow-price prefix sums within step
            if use_any_shadow:
                commits_since_refresh += 1
                if commits_since_refresh >= refresh_batch:
                    price_cs = self.pricer.compute_price_prefix_sums(
                        self.calendar.get_total_util(), cur_ts.hour, cur_ts.minute, ci_spread_kg, mean_mpue
                    )
                    p0_list = price_cs[0].tolist()
                    p1_list = price_cs[1].tolist()
                    p2_list = price_cs[2].tolist()
                    commits_since_refresh = 0
