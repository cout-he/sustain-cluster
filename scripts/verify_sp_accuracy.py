"""Compare 16-step KKT pricing with LP re-solves and optional open-loop replay.

Directly evaluates how accurately 5 marginal pricing estimators predict the model
objective increment Delta J*_{ij} = J*_j(L_j + Delta L_i) - J*_j(L_j) of adding real
heterogeneous tasks (short, medium, and >=2h/4h GPU jobs) to each datacenter:
  - M1: Nominal Grid Price (p_elec + alpha_c * CI)
  - M2: Nominal Price * Fixed PUE (1.23)
  - M3: Nominal Price * Instantaneous Dynamic mPUE
  - M4: Single-Step KKT Shadow Price (v2)
  - M5: 16-Step Multi-Period KKT Shadow Price Trajectory (v3)
"""

import argparse
from copy import copy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.hierarchical_cluster_env import HierarchicalClusterEnv, MPC_HORIZON, TX_KWH_PER_GB


def replay_cost(dc, fc, sol, delta):
    """Nonlinear 4h open-loop replay. No policy or live state is modified.

    Re-evaluate the two LP schedules separately with inlet-dependent IT,
    physical chiller cycling, and feasible battery flow. Compare economic
    costs with terminal battery credit. Track thermal violations separately.
    """
    plant = copy(dc.dc_env.cooling)
    plant.state = plant.state.copy()
    battery = copy(dc.continuous_battery)
    prices = fc.price_usd_per_kwh + dc.lower_mpc.carbon_price * fc.carbon_kg_per_kwh
    cost = 0.
    violates = False
    for t, price in enumerate(prices):
        info = plant.step(fc.loads[t], fc.ambient_c[t], fc.wet_bulb_c[t],
                          sol.zone_c[t], sol.cooling_kw[t], extra_it_kw=delta[t])
        violates |= (info["dc_max_inlet_c"] + plant.p.hotspot_k > 27 + 1e-7
                     or info["dc_min_inlet_c"] < 18 - 1e-7)
        flow = battery.step(max(0., sol.charge_kw[t]) if sol.charge_kw[t] > 1e-7 else 0.,
                            max(0., sol.discharge_kw[t]) if sol.discharge_kw[t] > 1e-7 else 0.,
                            info["dc_total_power_kW"])
        cost += price * flow.grid_kw * battery.timestep_h + flow.degradation_usd
    return cost - battery.energy_kwh * prices.mean() * battery.discharge_efficiency, violates


def parse_args():
    parser = argparse.ArgumentParser(description="Verify multi-period KKT shadow price physical accuracy.")
    parser.add_argument("--start-utc", type=str, default="2023-08-01 05:00:00")
    parser.add_argument("--duration-days", type=int, default=3)
    parser.add_argument("--sample-every-steps", type=int, default=8)
    parser.add_argument("--max-tasks-per-sample", type=int, default=4)
    parser.add_argument("--carbon-price", type=float, default=0.30)
    parser.add_argument("--physics-mode", choices=["calibrated", "cooling_v3"], default="calibrated")
    parser.add_argument("--audit-split", action="store_true",
                        help="Only at sampled states, compare first-step regime LPs. Keep the routing trace fixed.")
    parser.add_argument("--compare-affine", action="store_true",
                        help="Add 16-step shadow prices from a least-squares HVAC line on the same states.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-csv", type=str, default="experiment_reports/v3_sp_physical_accuracy.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.compare_affine and args.physics_mode != "cooling_v3":
        raise ValueError("--compare-affine requires cooling_v3")
    if args.audit_split and (args.physics_mode != "cooling_v3" or
                             args.output_csv == "experiment_reports/v3_sp_physical_accuracy.csv"):
        raise ValueError("--audit-split requires cooling_v3 and an explicit output path")

    def sample_solve(dc, fc, delta=None):
        args0 = (fc, dc.zone_temperature_c, dc.continuous_battery.energy_kwh)
        if args.audit_split:
            from algorithms.cooling_mpc import solve_cooling
            return solve_cooling(dc.lower_mpc, *args0, 0., delta, power_model="split")
        return dc.lower_mpc.solve(*args0, it_delta_kw=delta)

    if args.physics_mode == "cooling_v3" and args.output_csv == "experiment_reports/v3_sp_physical_accuracy.csv":
        args.output_csv = "experiment_reports/cooling_v3_shadow.csv"
    env = HierarchicalClusterEnv(
        physics_mode=args.physics_mode,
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
                sol = sample_solve(dc, fc)
                base_fc.append(fc)
                base_sol.append(sol)

            replay = args.physics_mode == "cooling_v3"
            if replay:
                baseline = [replay_cost(dc, fc, sol, np.zeros(MPC_HORIZON))
                            for dc, fc, sol in zip(env.dcs, base_fc, base_sol)]
            if args.compare_affine:
                from algorithms.cooling_mpc import solve_cooling
                affine_sp = np.array([solve_cooling(
                    dc.lower_mpc, fc, dc.zone_temperature_c, dc.continuous_battery.energy_kwh,
                    0., None, power_model="affine").shadow_price_trajectory
                    for dc, fc in zip(env.dcs, base_fc)])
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
                replay_delta = np.zeros(env.num_dcs)
                violated_pairs = 0
                m1_it = np.zeros(env.num_dcs, dtype=np.float64)
                m2_it = np.zeros(env.num_dcs, dtype=np.float64)
                m3_it = np.zeros(env.num_dcs, dtype=np.float64)
                m4_it = np.zeros(env.num_dcs, dtype=np.float64)
                m5_it = np.zeros(env.num_dcs, dtype=np.float64)

                for j, dc in enumerate(env.dcs):
                    delta_kw_vec = it_kw_vec[j] * overlap[j]
                    sol_pert = sample_solve(dc, base_fc[j], delta_kw_vec)
                    true_it_cost[j] = float(sol_pert.objective_usd - base_sol[j].objective_usd)

                    if replay:
                        replay_usd, violated = replay_cost(dc, base_fc[j], sol_pert, delta_kw_vec)
                        replay_delta[j] = replay_usd - baseline[j][0]
                        violated_pairs += int(violated or baseline[j][1])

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

                methods = [
                    ("M1_Nominal_Grid_Price", m1_it),
                    ("M2_Nominal_x_FixedPUE", m2_it),
                    ("M3_Direct_UPS_PDU" if replay else "M3_Nominal_x_Dynamic_mPUE", m3_it),
                    ("M4_SingleStep_KKT_SP_v2", m4_it),
                    ("M5_MultiPeriod_16Step_KKT_SP_v3", m5_it),
                ]
                if args.compare_affine:
                    methods.append(("M6_Affine_16Step", it_kw_vec * env.dt_h * (overlap*affine_sp).sum(axis=1)))
                for m_name, est_it in methods:
                    est_tot = tx_total + est_it
                    pick_dc = int(np.argmin(est_tot))
                    rho = float(spearmanr(true_tot, est_tot).statistic)
                    if not np.isfinite(rho):
                        rho = 1.0
                    records.append({
                        "Method": m_name,
                        **({
                            "Replay_MAE": np.mean(np.abs(est_it - replay_delta)),
                            "Replay_Top1": int(pick_dc == np.argmin(tx_total + replay_delta)),
                            "Replay_Regret": (tx_total + replay_delta)[pick_dc] - np.min(tx_total + replay_delta),
                            "Replay_Any_Violation_Pct": 100 * violated_pairs / env.num_dcs,
                        } if replay else {}),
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
                "Physics_Mode": args.physics_mode,
                **({"Audit_Power_Model": "split10"} if args.audit_split else {}),
                **({
                    "Replay_MAE_USD": grp["Replay_MAE"].mean(),
                    "Replay_Top1_Pct": 100 * grp["Replay_Top1"].mean(),
                    "Replay_Regret_USD": grp["Replay_Regret"].mean(),
                    "Replay_Pairs_With_Violation_Pct": grp["Replay_Any_Violation_Pct"].mean(),
                } if args.physics_mode == "cooling_v3" else {}),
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
    print(f"\nSaved shadow-price diagnostics to: {out_path}\n", flush=True)
    print(out_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
