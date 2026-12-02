"""Published literature baselines for fair benchmarking against DualShift.

Implements:
  1. StampedeFilterTC26Scheduler:
     Authentic adaptation of IEEE TC 2026 ("Untangling the Carbon-Cost Tradeoffs and Stampede Effect
     Challenges in Cloud Computing", Hanafy et al.):
       - Job Length Filtering: short jobs (duration < min_shift_dur_min, default 60 min) execute locally
         without carbon shifting to cut peak demand stampedes.
       - Carbon Threshold: longer jobs only migrate/defer when predicted CI reduction exceeds
         `ci_threshold_g_kwh` (default 30 g/kWh), with same-step capacity reservation.
  2. Cap80LookaheadScheduler:
     Static 80% utilization cap on top of lookahead routing/deferral (extending Phase 0 Cap80 to
     spatiotemporal deferral).
"""

import math
from typing import Dict, List

import numpy as np
import pandas as pd

from data.network_cost.network_delay import get_transmission_delay

MAX_FORECAST_HORIZON_H = 24


class StampedeFilterTC26Scheduler:
    """IEEE TC 2026 stampede-mitigation baseline (Job Length Filtering + Carbon Threshold)."""

    def __init__(
        self,
        forecast_dict: Dict[str, np.ndarray],
        year_offsets: Dict[int, int],
        allow_defer: bool = True,
        max_defer_hours: int = 12,
        min_shift_dur_min: float = 60.0,
        ci_threshold_g_kwh: float = 30.0,
    ):
        self.forecast_dict = forecast_dict
        self.year_offsets = year_offsets
        self.allow_defer = allow_defer
        self.max_defer_hours = max_defer_hours if allow_defer else 0
        self.min_shift_dur_min = float(min_shift_dur_min)
        self.ci_threshold_g_kwh = float(ci_threshold_g_kwh)

        self.deferred_buffer: List = []
        self.delay_params = {}
        self.total_defer_steps = 0
        self.routed_tasks = 0
        self.kept_local_count = 0

    def reset(self, cluster):
        self.deferred_buffer = []
        self.total_defer_steps = 0
        self.routed_tasks = 0
        self.kept_local_count = 0
        self.delay_params.clear()
        dcs_list = list(cluster.datacenters.items())
        for _, dc_src in dcs_list:
            for _, dc_dst in dcs_list:
                if dc_src.dc_id == dc_dst.dc_id:
                    self.delay_params[(dc_src.dc_id, dc_dst.dc_id)] = (0.0, 0.0)
                else:
                    d0 = get_transmission_delay(dc_src.location, dc_dst.location, cluster.cloud_provider, 0.0)
                    d1 = get_transmission_delay(dc_src.location, dc_dst.location, cluster.cloud_provider, 1.0)
                    self.delay_params[(dc_src.dc_id, dc_dst.dc_id)] = (d1 - d0, d0)

    def _ts_to_global_hour(self, ts: pd.Timestamp) -> int:
        return self.year_offsets[ts.year] + (ts.dayofyear - 1) * 24 + ts.hour

    def step_dispatch(self, env, end_epoch: float):
        cluster = env.cluster_manager
        cur_ts = env.current_time
        cur_epoch = cur_ts.timestamp()
        dcs_list = list(cluster.datacenters.items())
        n_dc = len(dcs_list)
        dc_id_to_idx = {dc.dc_id: j for j, (_, dc) in enumerate(dcs_list)}

        new_tasks = list(env.current_tasks)
        env.current_tasks = []
        for t in new_tasks:
            d_min = max(15.0, float(t.duration))
            t._dur_min = d_min
            t._dur_k = max(1, int(math.ceil(d_min / 15.0)))
            t._latest_start_epoch = min(t.sla_deadline.timestamp(), end_epoch) - d_min * 60.0

        active_tasks = self.deferred_buffer + new_tasks
        self.deferred_buffer = []
        if not active_tasks:
            return

        h_idx = self._ts_to_global_hour(cur_ts)
        max_k_grid = 120
        pref_by_j = []
        for _, dc in dcs_list:
            row = self.forecast_dict[dc.location][h_idx]
            h_map = np.minimum(MAX_FORECAST_HORIZON_H, np.arange(max_k_grid) // 4)
            p = np.zeros(max_k_grid + 1, dtype=np.float64)
            p[1:] = np.cumsum(row[h_map])
            pref_by_j.append(p)

        avail_c = np.array([float(dc.available_cores) for _, dc in dcs_list])
        avail_g = np.array([float(dc.available_gpus) for _, dc in dcs_list])
        avail_m = np.array([float(dc.available_mem) for _, dc in dcs_list])

        future_cache = {}

        for task in active_tasks:
            orig_j = dc_id_to_idx[task.origin_dc_id]
            dur_k = task._dur_k

            # Rule 1 (IEEE TC 2026 Job Length Filtering): short tasks (<60 min) execute locally if feasible
            if task._dur_min < self.min_shift_dur_min:
                dest_j = orig_j
                if not (avail_c[orig_j] >= task.cores_req and avail_g[orig_j] >= task.gpu_req and avail_m[orig_j] >= task.mem_req):
                    # Spill to least-loaded feasible DC only if local full
                    best_j = orig_j
                    best_avail = -1.0
                    for j in range(n_dc):
                        if avail_c[j] >= task.cores_req and avail_g[j] >= task.gpu_req and avail_m[j] >= task.mem_req:
                            if avail_g[j] > best_avail:
                                best_avail = avail_g[j]
                                best_j = j
                    dest_j = best_j
                avail_c[dest_j] -= task.cores_req
                avail_g[dest_j] -= task.gpu_req
                avail_m[dest_j] -= task.mem_req
                cluster.route_task(task, dcs_list[dest_j][0], cur_ts, logger=None)
                self.routed_tasks += 1
                if dest_j == orig_j:
                    self.kept_local_count += 1
                continue

            # Rule 2 (Carbon Threshold): baseline is immediate local execution
            p_orig = pref_by_j[orig_j]
            en_loc = min(max_k_grid, dur_k)
            local_ci = float(p_orig[en_loc]) / max(1, en_loc)
            local_can_now = (
                avail_c[orig_j] >= task.cores_req
                and avail_g[orig_j] >= task.gpu_req
                and avail_m[orig_j] >= task.mem_req
            )

            slack_s = task._latest_start_epoch - cur_epoch
            max_slack_h = min(self.max_defer_hours, max(0, int(slack_s // 3600)))

            best_score = local_ci if local_can_now else float("inf")
            best_choice = (0, orig_j) if local_can_now else None

            for j in range(n_dc):
                dc = dcs_list[j][1]
                can_now = avail_c[j] >= task.cores_req and avail_g[j] >= task.gpu_req and avail_m[j] >= task.mem_req
                slope_s, rtt_s = self.delay_params[(task.origin_dc_id, dc.dc_id)]
                delay_s = slope_s * task.bandwidth_gb + rtt_s
                tx_k = int(math.ceil(delay_s / 900.0)) if delay_s >= 900.0 else 0
                p = pref_by_j[j]

                # Add Carbon Threshold penalty for migrating away from origin or deferring
                if can_now:
                    st0 = min(max_k_grid, tx_k)
                    en0 = min(max_k_grid, tx_k + dur_k)
                    ci0 = float(p[en0] - p[st0]) / max(1, en0 - st0)
                    eff0 = ci0 + (self.ci_threshold_g_kwh if j != orig_j else 0.0)
                    if eff0 < best_score:
                        best_score = eff0
                        best_choice = (0, j)

                allowed_h = min(max_slack_h, int(max(0.0, (slack_s / 3600.0) - tx_k * 0.25 + 1e-6)))
                if allowed_h >= 1:
                    ckey = (j, tx_k, dur_k, allowed_h)
                    cached = future_cache.get(ckey)
                    if cached is None:
                        b_off, b_ci = 1, float("inf")
                        for off_h in range(1, allowed_h + 1):
                            st_k = min(max_k_grid, off_h * 4 + tx_k)
                            en_k = min(max_k_grid, st_k + dur_k)
                            c_val = float(p[en_k] - p[st_k]) / max(1, en_k - st_k) + 0.05 * off_h
                            if c_val < b_ci:
                                b_ci = c_val
                                b_off = off_h
                        cached = (b_off, b_ci)
                        future_cache[ckey] = cached
                    f_off, f_ci = cached
                    eff_f = f_ci + self.ci_threshold_g_kwh
                    if eff_f < best_score:
                        best_score = eff_f
                        best_choice = (f_off, j)

            if best_choice is not None and best_choice[0] > 0:
                self.deferred_buffer.append(task)
                self.total_defer_steps += 1
            else:
                if best_choice is not None:
                    dest_j = best_choice[1]
                elif max_slack_h >= 1 and self.allow_defer:
                    self.deferred_buffer.append(task)
                    self.total_defer_steps += 1
                    continue
                else:
                    dest_j = min(range(n_dc), key=lambda jj: float(pref_by_j[jj][min(max_k_grid, dur_k)]))

                avail_c[dest_j] -= task.cores_req
                avail_g[dest_j] -= task.gpu_req
                avail_m[dest_j] -= task.mem_req
                cluster.route_task(task, dcs_list[dest_j][0], cur_ts, logger=None)
                self.routed_tasks += 1
                if dest_j == orig_j:
                    self.kept_local_count += 1


class Cap80LookaheadScheduler:
    """Static utilization-cap (80%) lookahead baseline for both spatial and spatiotemporal regimes."""

    def __init__(
        self,
        forecast_dict: Dict[str, np.ndarray],
        year_offsets: Dict[int, int],
        allow_defer: bool = True,
        max_defer_hours: int = 12,
        util_cap: float = 0.80,
    ):
        self.forecast_dict = forecast_dict
        self.year_offsets = year_offsets
        self.allow_defer = allow_defer
        self.max_defer_hours = max_defer_hours if allow_defer else 0
        self.util_cap = float(util_cap)

        self.deferred_buffer: List = []
        self.delay_params = {}
        self.total_defer_steps = 0
        self.routed_tasks = 0
        self.kept_local_count = 0

    def reset(self, cluster):
        self.deferred_buffer = []
        self.total_defer_steps = 0
        self.routed_tasks = 0
        self.kept_local_count = 0
        self.delay_params.clear()
        dcs_list = list(cluster.datacenters.items())
        for _, dc_src in dcs_list:
            for _, dc_dst in dcs_list:
                if dc_src.dc_id == dc_dst.dc_id:
                    self.delay_params[(dc_src.dc_id, dc_dst.dc_id)] = (0.0, 0.0)
                else:
                    d0 = get_transmission_delay(dc_src.location, dc_dst.location, cluster.cloud_provider, 0.0)
                    d1 = get_transmission_delay(dc_src.location, dc_dst.location, cluster.cloud_provider, 1.0)
                    self.delay_params[(dc_src.dc_id, dc_dst.dc_id)] = (d1 - d0, d0)

    def _ts_to_global_hour(self, ts: pd.Timestamp) -> int:
        return self.year_offsets[ts.year] + (ts.dayofyear - 1) * 24 + ts.hour

    def step_dispatch(self, env, end_epoch: float):
        cluster = env.cluster_manager
        cur_ts = env.current_time
        cur_epoch = cur_ts.timestamp()
        dcs_list = list(cluster.datacenters.items())
        n_dc = len(dcs_list)
        dc_id_to_idx = {dc.dc_id: j for j, (_, dc) in enumerate(dcs_list)}

        new_tasks = list(env.current_tasks)
        env.current_tasks = []
        for t in new_tasks:
            d_min = max(15.0, float(t.duration))
            t._dur_k = max(1, int(math.ceil(d_min / 15.0)))
            t._latest_start_epoch = min(t.sla_deadline.timestamp(), end_epoch) - d_min * 60.0

        active_tasks = self.deferred_buffer + new_tasks
        self.deferred_buffer = []
        if not active_tasks:
            return

        h_idx = self._ts_to_global_hour(cur_ts)
        max_k_grid = 120
        pref_by_j = []
        for _, dc in dcs_list:
            row = self.forecast_dict[dc.location][h_idx]
            h_map = np.minimum(MAX_FORECAST_HORIZON_H, np.arange(max_k_grid) // 4)
            p = np.zeros(max_k_grid + 1, dtype=np.float64)
            p[1:] = np.cumsum(row[h_map])
            pref_by_j.append(p)

        tot_c = np.array([float(dc.total_cores) for _, dc in dcs_list])
        tot_g = np.array([float(dc.total_gpus) for _, dc in dcs_list])
        tot_m = np.array([float(dc.total_mem_GB) for _, dc in dcs_list])
        avail_c = np.array([float(dc.available_cores) for _, dc in dcs_list])
        avail_g = np.array([float(dc.available_gpus) for _, dc in dcs_list])
        avail_m = np.array([float(dc.available_mem) for _, dc in dcs_list])
        future_cache = {}

        for task in active_tasks:
            orig_j = dc_id_to_idx[task.origin_dc_id]
            dur_k = task._dur_k
            slack_s = task._latest_start_epoch - cur_epoch
            max_slack_h = min(self.max_defer_hours, max(0, int(slack_s // 3600)))

            best_score = float("inf")
            best_choice = None
            best_uncapped_score = float("inf")
            best_uncapped_j = None

            for j in range(n_dc):
                dc = dcs_list[j][1]
                can_now = avail_c[j] >= task.cores_req and avail_g[j] >= task.gpu_req and avail_m[j] >= task.mem_req
                under_cap = (
                    can_now
                    and ((tot_c[j] - avail_c[j] + task.cores_req) / tot_c[j] <= self.util_cap)
                    and ((tot_g[j] - avail_g[j] + task.gpu_req) / tot_g[j] <= self.util_cap)
                    and ((tot_m[j] - avail_m[j] + task.mem_req) / tot_m[j] <= self.util_cap)
                )
                slope_s, rtt_s = self.delay_params[(task.origin_dc_id, dc.dc_id)]
                delay_s = slope_s * task.bandwidth_gb + rtt_s
                tx_k = int(math.ceil(delay_s / 900.0)) if delay_s >= 900.0 else 0
                p = pref_by_j[j]

                st0 = min(max_k_grid, tx_k)
                en0 = min(max_k_grid, tx_k + dur_k)
                ci0 = float(p[en0] - p[st0]) / max(1, en0 - st0)
                if under_cap and ci0 < best_score:
                    best_score = ci0
                    best_choice = (0, j)
                if can_now and ci0 < best_uncapped_score:
                    best_uncapped_score = ci0
                    best_uncapped_j = j

                allowed_h = min(max_slack_h, int(max(0.0, (slack_s / 3600.0) - tx_k * 0.25 + 1e-6)))
                if allowed_h >= 1:
                    ckey = (j, tx_k, dur_k, allowed_h)
                    cached = future_cache.get(ckey)
                    if cached is None:
                        b_off, b_ci = 1, float("inf")
                        for off_h in range(1, allowed_h + 1):
                            st_k = min(max_k_grid, off_h * 4 + tx_k)
                            en_k = min(max_k_grid, st_k + dur_k)
                            c_val = float(p[en_k] - p[st_k]) / max(1, en_k - st_k) + 0.05 * off_h
                            if c_val < b_ci:
                                b_ci = c_val
                                b_off = off_h
                        cached = (b_off, b_ci)
                        future_cache[ckey] = cached
                    f_off, f_ci = cached
                    if f_ci < best_score:
                        best_score = f_ci
                        best_choice = (f_off, j)

            if best_choice is not None and best_choice[0] > 0:
                self.deferred_buffer.append(task)
                self.total_defer_steps += 1
            else:
                if best_choice is not None:
                    dest_j = best_choice[1]
                elif best_uncapped_j is not None:
                    dest_j = best_uncapped_j
                elif max_slack_h >= 1 and self.allow_defer:
                    self.deferred_buffer.append(task)
                    self.total_defer_steps += 1
                    continue
                else:
                    dest_j = min(range(n_dc), key=lambda jj: float(pref_by_j[jj][min(max_k_grid, dur_k)]))

                avail_c[dest_j] -= task.cores_req
                avail_g[dest_j] -= task.gpu_req
                avail_m[dest_j] -= task.mem_req
                cluster.route_task(task, dcs_list[dest_j][0], cur_ts, logger=None)
                self.routed_tasks += 1
                if dest_j == orig_j:
                    self.kept_local_count += 1
