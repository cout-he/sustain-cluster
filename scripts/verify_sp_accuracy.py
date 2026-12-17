"""Physical Mechanism Verification of 16-Step Multi-Period KKT Shadow Pricing vs. Exact MPC Re-Solve.

Directly evaluates how accurately 5 marginal pricing estimators predict the TRUE physical
objective increment Delta J*_{ij} = J*_j(L_j + Delta L_i) - J*_j(L_j) of adding real
heterogeneous tasks (short, medium, and >=2h/4h GPU jobs) to each datacenter:
  - M1: Nominal Grid Price (p_elec + alpha_c * CI)
  - M2: Nominal Price * Fixed PUE (1.23)
  - M3: Nominal Price * Instantaneous Dynamic mPUE
  - M4: Single-Step KKT Shadow Price (v2)
  - M5: 16-Step Multi-Period KKT Shadow Price Trajectory (v3)
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.hierarchical_cluster_env import HierarchicalClusterEnv, MPC_HORIZON, TX_KWH_PER_GB


def parse_args():
    parser = argparse.ArgumentParser(description="Verify multi-period KKT shadow price physical accuracy.")
    parser.add_argument("--start-utc", type=str, default="2023-08-01 05:00:00")
    parser.add_argument("--duration-days", type=int, default=3)
    parser.add_argument("--sample-every-steps", type=int, default=8)
    parser.add_argument("--max-tasks-per-sample", type=int, default=4)
    parser.add_argument("--carbon-price", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-csv", type=str, default="experiment_reports/v3_sp_physical_accuracy.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    env = HierarchicalClusterEnv(
        start_utc=args.start_utc,
        duration_days=args.duration_days,
        use_lower_mpc=True,
        use_shadow_price=True,
        use_multi_period_sp=True,
        carbon_price_usd_per_kg=args.carbon_price,
        disable_defer_action=True,
        seed=args.seed,
    )
    ctx = env.reset(seed=args.seed)
    rng = np.random.default_rng(args.seed)

    records = []
    done = False
    while not done:
        step_idx = ctx["step_idx"]
        tasks = ctx["decision_tasks"]

        if step_idx % args.sample_every_steps == 0 and len(tasks) > 0:
            # Prefer sampling tasks with meaningful duration (>= 45 min) plus general mix
            long_tasks = [t for t in tasks if float(t.duration) >= 60.0 and float(t.gpu_req) > 0]
            pool = long_tasks if len(long_tasks) >= 2 else tasks
            k_pick = min(args.max_tasks_per_sample, len(pool))
            picked = [pool[i] for i in rng.choice(len(pool), size=k_pick, replace=False)]

            # Snapshot exact base MPC solutions & forecasts at current state across all 5 DCs
            base_fc, base_sol = [], []
            for dc in env.dcs:
                saved_recent = None if dc.lower_mpc.recent_loads is None else dc.lower_mpc.recent_loads.copy()
                fc = dc.lower_mpc.forecast(dc)
                dc.lower_mpc.recent_loads = saved_recent
                sol = dc.lower_mpc.solve(fc, dc.zone_temperature_c, dc.continuous_battery.energy_kwh)
                base_fc.append(fc)
                base_sol.append(sol)

            for task in picked:
                origin_idx = env.dc_id_to_idx[task.origin_dc_id]
                bw = float(task.bandwidth_gb)
                tx_cost = env.tx_cost_per_gb[origin_idx] * bw
                tx_delay_s = env.tx_delay_slope[origin_idx] * bw + env.tx_delay_intercept[origin_idx]
                tx_co2_usd = args.carbon_price * (bw * TX_KWH_PER_GB * ctx["ci_kg"][origin_idx])
                tx_total = tx_cost + tx_co2_usd
                tx_total[origin_idx] = 0.0

                it_kw_vec = env.task_it_power_kw(task)
                dur_min = float(task.duration)
                slot_min = float(env.timestep_min)
                a_vec = (tx_delay_s / 60.0) / slot_min
                b_vec = np.minimum(float(MPC_HORIZON), a_vec + dur_min / slot_min)
                k_grid = np.arange(MPC_HORIZON, dtype=np.float64)[None, :]
                # Restrict evaluation strictly to the 4h (16-step) MPC horizon for exact ground-truth Delta J*
                overlap = np.maximum(0.0, np.minimum(b_vec[:, None], k_grid + 1.0) - np.maximum(a_vec[:, None], k_grid))
                in_horizon_kwh = it_kw_vec * env.dt_h * np.sum(overlap, axis=1)
                if np.all(in_horizon_kwh < 1e-4):
                    continue

                true_it_cost = np.zeros(env.num_dcs, dtype=np.float64)
                m1_it = np.zeros(env.num_dcs, dtype=np.float64)
                m2_it = np.zeros(env.num_dcs, dtype=np.float64)
                m3_it = np.zeros(env.num_dcs, dtype=np.float64)
                m4_it = np.zeros(env.num_dcs, dtype=np.float64)
                m5_it = np.zeros(env.num_dcs, dtype=np.float64)

                for j, dc in enumerate(env.dcs):
                    delta_kw_vec = it_kw_vec[j] * overlap[j]
                    sol_pert = dc.lower_mpc.solve(
                        base_fc[j], dc.zone_temperature_c, dc.continuous_battery.energy_kwh, it_delta_kw=delta_kw_vec,
                    )
                    true_it_cost[j] = float(sol_pert.objective_usd - base_sol[j].objective_usd)

                    nom0 = float(base_fc[j].price_usd_per_kwh[0] + args.carbon_price * base_fc[j].carbon_kg_per_kwh[0])
                    mpue0 = float(base_sol[j].marginal_pue)
                    sp0 = float(base_sol[j].shadow_price)
                    sp_traj = base_sol[j].shadow_price_trajectory

                    m1_it[j] = nom0 * in_horizon_kwh[j]
                    m2_it[j] = (nom0 * 1.23) * in_horizon_kwh[j]
                    m3_it[j] = (nom0 * mpue0) * in_horizon_kwh[j]
                    m4_it[j] = sp0 * in_horizon_kwh[j]
                    m5_it[j] = float(np.sum((it_kw_vec[j] * env.dt_h * overlap[j]) * sp_traj))

                true_tot = tx_total + true_it_cost
                best_true_dc = int(np.argmin(true_tot))
                is_long = int(dur_min >= 120.0)

                for m_name, est_it in (
                    ("M1_Nominal_Grid_Price", m1_it),
                    ("M2_Nominal_x_FixedPUE", m2_it),
                    ("M3_Nominal_x_Dynamic_mPUE", m3_it),
                    ("M4_SingleStep_KKT_SP_v2", m4_it),
                    ("M5_MultiPeriod_16Step_KKT_SP_v3", m5_it),
                ):
                    est_tot = tx_total + est_it
                    pick_dc = int(np.argmin(est_tot))
                    rho = float(spearmanr(true_tot, est_tot).statistic)
                    if not np.isfinite(rho):
                        rho = 1.0
                    records.append({
                        "Method": m_name,
                        "Is_Long_Task_ge_2h": is_long,
                        "Duration_min": dur_min,
                        "IT_Abs_Err_USD": float(np.mean(np.abs(est_it - true_it_cost))),
                        "IT_Sq_Err_USD2": float(np.mean((est_it - true_it_cost) ** 2)),
                        "IT_Rel_Err_Pct": float(
                            100.0 * np.sum(np.abs(est_it - true_it_cost)) / max(np.sum(np.abs(true_it_cost)), 1e-6)
                        ),
                        "Top1_Optimal_Site_Match": int(pick_dc == best_true_dc),
                        "Site_Rank_Spearman": rho,
                        "Decision_Regret_USD": float(true_tot[pick_dc] - true_tot[best_true_dc]),
                    })

        # Advance trajectory using multi-period SP greedy routing
        actions = []
        for task in tasks:
            dc_costs, _, tx_delay_s = env.estimate_task_dc_costs(task, ctx)
            dc_mask, _ = env.compute_task_action_mask(task, ctx, tx_delay_s=tx_delay_s)
            act = int(np.argmin(np.where(dc_mask, dc_costs, np.inf)))
            env.apply_virtual_reservation(task, act, ctx)
            actions.append(act)
        ctx, _, done, _ = env.step(actions, ctx)

    raw_df = pd.DataFrame(records)
    summary_rows = []
    for subset_name, sub_df in [("All_Sampled_Tasks", raw_df), ("Long_Tasks_ge_2h", raw_df[raw_df["Is_Long_Task_ge_2h"] == 1])]:
        if sub_df.empty:
            continue
        for method, grp in sub_df.groupby("Method", sort=False):
            summary_rows.append({
                "Subset": subset_name,
                "Method": method,
                "Num_Tasks": len(grp),
                "MAE_USD": float(grp["IT_Abs_Err_USD"].mean()),
                "RMSE_USD": float(np.sqrt(grp["IT_Sq_Err_USD2"].mean())),
                "WMAPE_Pct": float(grp["IT_Rel_Err_Pct"].mean()),
                "Top1_Site_Accuracy_Pct": 100.0 * float(grp["Top1_Optimal_Site_Match"].mean()),
                "Spearman_Rank_Corr": float(grp["Site_Rank_Spearman"].mean()),
                "Mean_Regret_USD_per_Task": float(grp["Decision_Regret_USD"].mean()),
            })

    out_df = pd.DataFrame(summary_rows)
    out_path = Path(args.output_csv)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, float_format="%.6f")
    print(f"\nSaved physical shadow-price accuracy table to: {out_path}\n", flush=True)
    print(out_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
