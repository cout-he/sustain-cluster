"""Train Upper-Layer Multi-Task PPO coupled with Lower-Layer Convex MPC (Supports v1/v2/v3)."""

import argparse
from pathlib import Path
import sys
from time import perf_counter
from typing import Optional

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.hrl_mpc_ppo import HRLMPCPPOAgent, PPOConfig
from envs.hierarchical_cluster_env import HierarchicalClusterEnv


def str2bool(v: str) -> bool:
    val = str(v).strip().lower()
    if val in ("1", "true", "yes", "y"):
        return True
    if val in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def opt_str2bool(v: Optional[str]) -> Optional[bool]:
    if v is None or str(v).strip().lower() in ("none", "auto", ""):
        return None
    return str2bool(v)


def parse_args():
    parser = argparse.ArgumentParser(description="Train HRL-MPC Upper-Layer Multi-Task PPO (v1/v2/v3).")
    parser.add_argument("--episodes", type=int, default=60, help="Number of 7-day training episodes.")
    parser.add_argument("--lr-decay-episodes", type=int, default=None, help="Episodes over which LR decays to min-lr (defaults to --episodes).")
    parser.add_argument("--eval-every", type=int, default=5, help="Deterministic validation interval (episodes).")
    parser.add_argument("--physics-mode", choices=["calibrated", "cooling_v3"], default="calibrated")
    parser.add_argument("--seed", type=int, default=123, help="Random seed.")
    parser.add_argument("--start-utc", type=str, default="2023-08-01 05:00:00", help="Default single-window episode start UTC.")
    parser.add_argument("--train-windows-utc", type=str, default=None, help="Optional comma-separated training window start UTCs.")
    parser.add_argument("--val-start-utc", type=str, default=None, help="Optional held-out validation window start UTC for best checkpoint selection.")
    parser.add_argument("--duration-days", type=int, default=7, help="Episode duration in days.")
    parser.add_argument("--carbon-price", type=float, default=0.30, help="Carbon price (USD/kgCO2).")
    parser.add_argument("--sla-penalty", type=float, default=10.0, help="SLA violation penalty (USD/task).")
    parser.add_argument("--reward-scale", type=float, default=800.0, help="Fixed step reward divisor.")
    parser.add_argument("--use-lower-mpc", type=str2bool, default=True, help="Enable lower convex MPC.")
    parser.add_argument("--use-shadow-price", type=str2bool, default=True, help="Master shadow-price switch (used if state/credit switches omitted).")
    parser.add_argument("--use-state-sp", type=opt_str2bool, default=None, help="Orthogonal switch: expose KKT shadow price in forward state/features.")
    parser.add_argument("--use-credit-sp", type=opt_str2bool, default=None, help="Orthogonal switch: use KKT shadow price in backward task credit.")
    parser.add_argument("--keep-phys-state", type=str2bool, default=False, help="Keep SoC & thermal margin visible even when forward state SP is off.")
    parser.add_argument("--use-multi-period-sp", type=str2bool, default=False, help="Integrate task cost over 16-step KKT shadow-price trajectory (v3).")
    parser.add_argument("--credit-mode", type=str, default="lifecycle", choices=["lifecycle", "incremental"], help="Task credit mode: lifecycle (v2) or incremental (v3).")
    parser.add_argument("--use-dynamic-sla-mask", type=str2bool, default=False, help="Enable dynamic transit+queue SLA deferral risk mask (v3).")
    parser.add_argument("--use-feasibility-mask", type=str2bool, default=True, help="Enable capacity/deadline feasibility mask.")
    parser.add_argument("--task-credit-weight", type=float, default=0.70, help="Weight on per-task credit decomposition (0..1).")
    parser.add_argument("--forecast-noise", type=float, default=0.0, help="Causal forecast noise std (0.0 = exact forecast).")
    parser.add_argument("--disable-defer", type=str2bool, default=False, help="Disable Defer action.")
    parser.add_argument("--hidden-dim", type=int, default=128, help="MLP hidden layer width.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial actor Adam learning rate.")
    parser.add_argument("--critic-lr", type=float, default=1e-3, help="Initial critic Adam learning rate.")
    parser.add_argument("--min-lr", type=float, default=5e-5, help="Final linear-decay actor learning rate.")
    parser.add_argument("--ent-coef", type=float, default=0.002, help="Entropy bonus coefficient.")
    parser.add_argument("--ppo-epochs", type=int, default=8, help="PPO epochs per update.")
    parser.add_argument("--minibatch-steps", type=int, default=64, help="Steps per PPO mini-batch.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, or cuda.")
    parser.add_argument("--run-name", type=str, default=None, help="Checkpoint subfolder name.")
    parser.add_argument("--output-dir", type=str, default="checkpoints/hrl_mpc_v3", help="Checkpoint root dir.")
    parser.add_argument("--curve-csv", type=str, default=None, help="Output CSV path for training curve.")
    return parser.parse_args()


def main():
    args = parse_args()

    train_windows = (
        [w.strip() for w in args.train_windows_utc.split(",") if w.strip()]
        if args.train_windows_utc
        else None
    )
    val_start_utc = args.val_start_utc.strip() if args.val_start_utc else args.start_utc

    eff_state_sp = args.use_shadow_price if args.use_state_sp is None else args.use_state_sp
    eff_credit_sp = args.use_shadow_price if args.use_credit_sp is None else args.use_credit_sp

    tag = args.run_name
    if not tag:
        sp_tag = f"st{int(eff_state_sp)}_cr{int(eff_credit_sp)}_mp{int(args.use_multi_period_sp)}"
        mpc_tag = "mpc" if args.use_lower_mpc else "nompc"
        tag = f"hrl_{mpc_tag}_{sp_tag}_{args.credit_mode}_c{int(round(args.carbon_price * 100)):03d}_s{args.seed}"

        if args.physics_mode != "calibrated":
            tag = f"{args.physics_mode}_{tag}"

    ckpt_dir = ROOT / args.output_dir / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    curve_path = Path(args.curve_csv) if args.curve_csv else (ROOT / "experiment_reports" / f"ppo_train_curve_{tag}.csv")
    if not curve_path.is_absolute():
        curve_path = ROOT / curve_path
    curve_path.parent.mkdir(parents=True, exist_ok=True)

    env_flags = {
        "physics_mode": args.physics_mode,
        "use_lower_mpc": bool(args.use_lower_mpc),
        "use_shadow_price": bool(args.use_shadow_price),
        "use_state_sp": bool(eff_state_sp),
        "use_credit_sp": bool(eff_credit_sp),
        "keep_phys_state_without_sp": bool(args.keep_phys_state),
        "use_multi_period_sp": bool(args.use_multi_period_sp),
        "credit_mode": str(args.credit_mode),
        "use_dynamic_sla_mask": bool(args.use_dynamic_sla_mask),
        "use_feasibility_mask": bool(args.use_feasibility_mask),
        "disable_defer_action": bool(args.disable_defer),
    }

    env = HierarchicalClusterEnv(
        start_utc=args.start_utc,
        start_windows_utc=train_windows,
        duration_days=args.duration_days,
        carbon_price_usd_per_kg=args.carbon_price,
        sla_penalty_usd=args.sla_penalty,
        reward_scale=args.reward_scale,
        forecast_noise_std=args.forecast_noise,
        seed=args.seed,
        **env_flags,
    )

    ppo_cfg = PPOConfig(
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        critic_lr=args.critic_lr,
        ent_coef=args.ent_coef,
        ppo_epochs=args.ppo_epochs,
        minibatch_steps=args.minibatch_steps,
        task_credit_weight=args.task_credit_weight,
        center_task_advantage=(args.credit_mode == "lifecycle"),
    )
    agent = HRLMPCPPOAgent(
        actor_obs_dim=env.actor_obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        act_dim=env.act_dim,
        config=ppo_cfg,
        device=args.device,
        seed=args.seed,
    )

    print(
        f"[Train] run={tag} | device={agent.device} | episodes={args.episodes} | "
        f"carbon_price={args.carbon_price:.2f} | lower_mpc={args.use_lower_mpc} | "
        f"state_sp={eff_state_sp} | credit_sp={eff_credit_sp} | multi_sp={args.use_multi_period_sp} | "
        f"credit={args.credit_mode}(w={args.task_credit_weight:.2f}) | dyn_mask={args.use_dynamic_sla_mask} | "
        f"train_wins={len(env.start_windows)} | val_win={val_start_utc} | actor_dim={env.actor_obs_dim}",
        flush=True,
    )

    records = []
    best_eval_cost = float("inf")
    cum_train_thermal_viols = 0
    decay_span = max(1, int(args.lr_decay_episodes if args.lr_decay_episodes is not None else args.episodes))
    t_total_start = perf_counter()

    for ep in range(1, args.episodes + 1):
        frac = max(0.0, 1.0 - (ep - 1) / decay_span)
        cur_lr = args.min_lr + frac * (args.lr - args.min_lr)
        agent.set_lr(cur_lr)

        t0 = perf_counter()
        buffer, rollout_stats = agent.rollout_episode(env, seed=args.seed, deterministic=False, collect_buffer=True)
        rollout_sec = perf_counter() - t0
        train_win_iso = env.start_utc.isoformat()
        train_summary = env.get_episode_summary(scenario=f"train_ep{ep}", upper_strategy="hrl_mpc_ppo", seed=args.seed)
        cum_train_thermal_viols += int(train_summary["Thermal_Violation_Count"])

        t1 = perf_counter()
        upd_stats = agent.update(buffer)
        update_sec = perf_counter() - t1

        eval_cost = None
        eval_op_cost = None
        eval_co2 = None
        eval_sla_pct = None
        eval_defer_cnt = None
        eval_therm_viols = None
        is_best = False
        if ep == 1 or ep % args.eval_every == 0 or ep == args.episodes:
            _, _ = agent.rollout_episode(
                env, seed=args.seed, start_utc=val_start_utc, deterministic=True, collect_buffer=False,
            )
            eval_summary = env.get_episode_summary(scenario=f"val_ep{ep}", upper_strategy="hrl_mpc_ppo", seed=args.seed)
            eval_cost = float(eval_summary["Total_Combined_Cost_USD"])
            eval_op_cost = float(eval_summary["Operating_Cost_Incl_Carbon_USD"])
            eval_co2 = float(eval_summary["Total_CO2_t"])
            eval_sla_pct = float(eval_summary["SLA_Violation_All_Pct"])
            eval_defer_cnt = int(eval_summary["Explicit_Defer_Decisions"])
            eval_therm_viols = int(eval_summary["Thermal_Violation_Count"])
            if eval_cost < best_eval_cost:
                best_eval_cost = eval_cost
                is_best = True
                agent.save(
                    ckpt_dir / "best_checkpoint.pt",
                    extra={
                        "episode": ep,
                        "val_start_utc": val_start_utc,
                        "eval_summary": eval_summary,
                        "cum_train_thermal_violations": cum_train_thermal_viols,
                        "env_flags": env_flags,
                        "args": vars(args),
                    },
                )

        if ep % 10 == 0:
            agent.save(
                ckpt_dir / f"ep{ep:03d}_checkpoint.pt",
                extra={
                    "episode": ep,
                    "cum_train_thermal_violations": cum_train_thermal_viols,
                    "env_flags": env_flags,
                    "args": vars(args),
                },
            )

        agent.save(
            ckpt_dir / "latest_checkpoint.pt",
            extra={
                "episode": ep,
                "cum_train_thermal_violations": cum_train_thermal_viols,
                "env_flags": env_flags,
                "args": vars(args),
            },
        )

        rec = {
            "episode": ep,
            "physics_mode": args.physics_mode,
            "train_hvac_wape_pct": train_summary["MPC_HVAC_WAPE_Pct"],
            "train_min_sample_c": train_summary["Min_Inlet_Sample_C"],
            "train_max_sample_c": train_summary["Max_Inlet_Sample_C"],
            "train_cold_violations": train_summary["Cold_Violation_Count"],
            "train_window_utc": train_win_iso,
            "val_window_utc": val_start_utc,
            "lr": cur_lr,
            "train_return": rollout_stats["episode_return"],
            "train_total_cost_usd": train_summary["Total_Combined_Cost_USD"],
            "train_operating_cost_usd": train_summary["Operating_Cost_Incl_Carbon_USD"],
            "train_elec_usd": train_summary["Electricity_Cost_USD"],
            "train_tx_usd": train_summary["TX_Cost_USD"],
            "train_co2_t": train_summary["Total_CO2_t"],
            "train_sla_all_pct": train_summary["SLA_Violation_All_Pct"],
            "train_sla_count": train_summary["SLA_Violation_Count"],
            "train_defer_decisions": train_summary["Explicit_Defer_Decisions"],
            "train_thermal_viols": train_summary["Thermal_Violation_Count"],
            "cum_train_thermal_viols": cum_train_thermal_viols,
            "train_max_zone_c": train_summary["Max_Zone_Temp_C"],
            "policy_loss": upd_stats["policy_loss"],
            "value_loss": upd_stats["value_loss"],
            "entropy": upd_stats["entropy"],
            "approx_kl": upd_stats["approx_kl"],
            "clip_frac": upd_stats["clip_frac"],
            "rollout_sec": rollout_sec,
            "update_sec": update_sec,
            "eval_total_cost_usd": eval_cost,
            "eval_operating_cost_usd": eval_op_cost,
            "eval_co2_t": eval_co2,
            "eval_sla_all_pct": eval_sla_pct,
            "eval_defer_decisions": eval_defer_cnt,
            "eval_thermal_viols": eval_therm_viols,
            "is_best": int(is_best),
        }
        records.append(rec)
        pd.DataFrame(records).to_csv(curve_path, index=False, float_format="%.6f")

        eval_str = (
            f" | VAL cost=${eval_cost:,.1f} op=${eval_op_cost:,.1f} CO2={eval_co2:.2f}t "
            f"SLA={eval_sla_pct:.2f}% Def={eval_defer_cnt} ThV={eval_therm_viols}"
            + (" [BEST]" if is_best else "")
            if eval_cost is not None
            else ""
        )
        print(
            f"Ep {ep:03d}/{args.episodes} [{train_win_iso[:10]}] | ret={rollout_stats['episode_return']:8.2f} "
            f"cost=${train_summary['Total_Combined_Cost_USD']:,.1f} "
            f"TX=${train_summary['TX_Cost_USD']:,.0f} CO2={train_summary['Total_CO2_t']:.2f}t "
            f"SLA={train_summary['SLA_Violation_All_Pct']:.2f}% Defer={train_summary['Explicit_Defer_Decisions']} "
            f"ThV={train_summary['Thermal_Violation_Count']} ent={upd_stats['entropy']:.3f} "
            f"kl={upd_stats['approx_kl']:.4f} ({rollout_sec:.1f}s+{update_sec:.1f}s){eval_str}",
            flush=True,
        )

    total_min = (perf_counter() - t_total_start) / 60.0
    print(
        f"[Done] {tag} finished in {total_min:.2f} min | best_val_cost=${best_eval_cost:,.2f} | "
        f"cum_train_thermal_viols={cum_train_thermal_viols} | ckpt={ckpt_dir / 'best_checkpoint.pt'} | curve={curve_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
