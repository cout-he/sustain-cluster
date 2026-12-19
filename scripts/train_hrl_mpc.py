"""Train Upper-Layer Multi-Task PPO coupled with Lower-Layer Convex MPC (V3 Formal & Pilot Ready)."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Optional

import numpy as np
import pandas as pd
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.hrl_mpc_ppo import HRLMPCPPOAgent, PPOConfig
from envs.hierarchical_cluster_env import (
    HierarchicalClusterEnv,
    V3_TRAIN_WINDOWS_UTC,
    V3_VAL_WINDOW_UTC,
)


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


def _git_commit_short() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _values_equal(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return bool(np.isclose(float(a), float(b), rtol=1e-7, atol=1e-9))
    return a == b


def validate_resume_compatibility(
    saved_extra: dict,
    current_env_flags: dict,
    current_args: dict,
) -> None:
    """Ensure --resume does not silently inherit a checkpoint trained with different experiment settings."""
    mismatches = []
    saved_flags = saved_extra.get("env_flags") or {}
    for k, cur_v in current_env_flags.items():
        if k in saved_flags and not _values_equal(saved_flags[k], cur_v):
            mismatches.append(f"env_flags.{k}: saved={saved_flags[k]!r} != current={cur_v!r}")

    saved_args = saved_extra.get("args") or {}
    if saved_args.get("split_credit", "off") != current_args.get("split_credit", "off"):
        mismatches.append("args.split_credit differs from checkpoint")
    critical_arg_keys = (
        "seed",
        "duration_days",
        "carbon_price",
        "sla_penalty",
        "reward_scale",
        "forecast_noise",
        "hidden_dim",
        "ent_coef",
        "select_metric",
        "train_windows_utc",
        "val_start_utc",
    )
    for k in critical_arg_keys:
        if k in saved_args and k in current_args and not _values_equal(saved_args[k], current_args[k]):
            mismatches.append(f"args.{k}: saved={saved_args[k]!r} != current={current_args[k]!r}")

    if mismatches:
        detail = "\n  - ".join(mismatches)
        raise ValueError(
            "Refusing to resume from incompatible checkpoint (change --run-name or match settings):\n  - "
            + detail
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train HRL-MPC Upper-Layer Multi-Task PPO (V3 defaults: cooling_v3, zero-leakage split, incremental credit)."
    )
    parser.add_argument("--episodes", type=int, default=100, help="Total number of 7-day training episodes.")
    parser.add_argument(
        "--lr-decay-episodes",
        type=int,
        default=None,
        help="Episodes over which LR decays to min-lr (defaults to --episodes).",
    )
    parser.add_argument("--eval-every", type=int, default=5, help="Deterministic validation interval (episodes).")
    parser.add_argument("--seed", type=int, default=123, help="Random seed.")
    parser.add_argument(
        "--start-utc",
        type=str,
        default=V3_TRAIN_WINDOWS_UTC[0],
        help="Fallback single-window start UTC (used only if --train-windows-utc is empty).",
    )
    parser.add_argument(
        "--train-windows-utc",
        type=str,
        default=",".join(V3_TRAIN_WINDOWS_UTC),
        help="Comma-separated training window start UTCs (defaults to zero-leakage 4-season V3 split).",
    )
    parser.add_argument(
        "--val-start-utc",
        type=str,
        default=V3_VAL_WINDOW_UTC,
        help="Held-out validation window start UTC for best checkpoint selection.",
    )
    parser.add_argument("--duration-days", type=int, default=7, help="Episode duration in days.")
    parser.add_argument("--carbon-price", type=float, default=0.30, help="Carbon price (USD/kgCO2).")
    parser.add_argument("--sla-penalty", type=float, default=10.0, help="SLA violation penalty (USD/task).")
    parser.add_argument("--reward-scale", type=float, default=800.0, help="Fixed step reward divisor.")

    # Lower MPC & Price Ablation Switches
    parser.add_argument("--use-lower-mpc", type=str2bool, default=True, help="Enable lower convex MPC.")
    parser.add_argument("--use-state-sp", type=str2bool, default=True, help="Use 16-step KKT shadow price (False = nominal price).")
    parser.add_argument(
        "--nominal-pue",
        type=float,
        default=1.0,
        help="Nominal PUE multiplier when --use-state-sp is false (1.0 = pure grid+carbon).",
    )

    # Split Credit & Masking
    parser.add_argument("--use-dynamic-sla-mask", type=str2bool, default=True, help="Enable transit+queue SLA deferral & fallback mask.")
    parser.add_argument("--use-feasibility-mask", type=str2bool, default=True, help="Enable capacity/deadline feasibility mask.")
    parser.add_argument("--split-credit", choices=["off", "site"], default="site",
                        help="COMA-inspired conditional counterfactual site PPO ('site') or plain step GAE ('off').")
    parser.add_argument("--forecast-noise", type=float, default=0.0, help="Causal forecast noise std (0.0 = exact forecast).")
    parser.add_argument("--disable-defer", type=str2bool, default=False, help="Disable Defer action.")

    # PPO Hyperparameters (Phase-2 pilot recommended defaults)
    parser.add_argument("--hidden-dim", type=int, default=128, help="MLP hidden layer width.")
    parser.add_argument("--lr", type=float, default=5e-4, help="Initial actor Adam learning rate.")
    parser.add_argument("--critic-lr", type=float, default=5e-4, help="Initial critic Adam learning rate.")
    parser.add_argument("--min-lr", type=float, default=5e-5, help="Final linear-decay actor learning rate.")
    parser.add_argument("--ent-coef", type=float, default=0.005, help="Entropy bonus coefficient.")
    parser.add_argument("--ppo-epochs", type=int, default=8, help="PPO epochs per update.")
    parser.add_argument("--minibatch-steps", type=int, default=64, help="Steps per PPO mini-batch.")
    parser.add_argument(
        "--select-metric",
        type=str,
        default="Work_And_SoC_Adjusted_Cost_USD",
        choices=["Work_And_SoC_Adjusted_Cost_USD", "SoC_Adjusted_Cost_USD", "Total_Combined_Cost_USD"],
        help="Validation metric used to select best_checkpoint.pt (F5).",
    )

    # Server Operations: Resume, Logging, Output Paths
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from checkpoint path, or 'auto' to resume from <ckpt_dir>/latest_checkpoint.pt if present.",
    )
    parser.add_argument("--tensorboard", type=str2bool, default=False, help="Enable TensorBoard scalar logging.")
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

    if args.split_credit != "off":
        if args.disable_defer or not (args.use_lower_mpc and args.use_feasibility_mask):
            raise ValueError("Split credit needs masked Defer and lower MPC")

    tag = args.run_name
    if not tag:
        sp_tag = "shadow" if args.use_state_sp else "nominal"
        mpc_tag = "mpc" if args.use_lower_mpc else "nompc"
        tag = f"cooling_v3_hrl_{mpc_tag}_{sp_tag}_split_{args.split_credit}_c{int(round(args.carbon_price * 100)):03d}_s{args.seed}"

    ckpt_dir = ROOT / args.output_dir / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    curve_path = Path(args.curve_csv) if args.curve_csv else (ROOT / "experiment_reports" / f"ppo_train_curve_{tag}.csv")
    if not curve_path.is_absolute():
        curve_path = ROOT / curve_path
    curve_path.parent.mkdir(parents=True, exist_ok=True)

    env_flags = {
        "physics_mode": "cooling_v3",
        "use_lower_mpc": bool(args.use_lower_mpc),
        "use_state_sp": bool(args.use_state_sp),
        "nominal_pue": float(args.nominal_pue),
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
        split_credit=args.split_credit,
    )
    agent = HRLMPCPPOAgent(
        actor_obs_dim=env.actor_obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        act_dim=env.act_dim,
        config=ppo_cfg,
        device=args.device,
        seed=args.seed,
    )

    # Optional full checkpoint resume (F6) — validate config compatibility BEFORE overwriting train_config.json
    records = []
    start_ep = 0
    best_eval_metric = float("inf")
    cum_train_thermal_viols = 0
    resume_path: Optional[Path] = None
    if args.resume:
        if str(args.resume).strip().lower() == "auto":
            cand = ckpt_dir / "latest_checkpoint.pt"
            if cand.exists():
                resume_path = cand
        else:
            cand = Path(args.resume)
            if not cand.is_absolute():
                cand = ROOT / cand
            if not cand.exists():
                raise FileNotFoundError(f"Resume checkpoint not found: {cand}")
            resume_path = cand

    if resume_path is not None:
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        extra = payload.get("extra") or {}
        validate_resume_compatibility(extra, env_flags, vars(args))
        agent = HRLMPCPPOAgent.load(resume_path, device=args.device, seed=args.seed, load_training_state=True)
        start_ep = int(extra.get("episode", 0))
        best_eval_metric = float(extra.get("best_eval_metric", float("inf")))
        cum_train_thermal_viols = int(extra.get("cum_train_thermal_violations", 0))
        env._window_cursor = int(extra.get("window_cursor", start_ep))
        if curve_path.exists():
            prev_df = pd.read_csv(curve_path)
            if "episode" in prev_df.columns:
                prev_df = prev_df[prev_df["episode"] <= start_ep]
                records = prev_df.to_dict(orient="records")
        print(
            f"[Resume] Loaded {resume_path} at ep={start_ep} | best_{args.select_metric}=${best_eval_metric:,.2f} | "
            f"window_cursor={env._window_cursor} | history_rows={len(records)}",
            flush=True,
        )

    # Save full run metadata & hyperparameters (F6) after resume validation succeeds
    config_payload = {
        "run_name": tag,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "resumed_from": str(resume_path) if resume_path is not None else None,
        "resumed_start_ep": int(start_ep),
        "git_commit": _git_commit_short(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "device": str(agent.device),
        "actor_obs_dim": env.actor_obs_dim,
        "critic_obs_dim": env.critic_obs_dim,
        "act_dim": env.act_dim,
        "train_windows_utc": [w.isoformat() for w in env.start_windows],
        "val_start_utc": val_start_utc,
        "env_flags": env_flags,
        "ppo_config": ppo_cfg.__dict__,
        "args": vars(args),
    }
    (ckpt_dir / "train_config.json").write_text(json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Optional TensorBoard writer
    tb_writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        tb_writer = SummaryWriter(log_dir=str(ROOT / "runs" / tag))

    print(
        f"[Train] run={tag} | physics=cooling_v3 | device={agent.device} | eps={start_ep}->{args.episodes} | "
        f"carbon_price={args.carbon_price:.2f} | lower_mpc={args.use_lower_mpc} | state_sp={args.use_state_sp} | "
        f"split_credit={args.split_credit} | dyn_mask={args.use_dynamic_sla_mask} | nom_pue={args.nominal_pue:.2f} | "
        f"select={args.select_metric} | train_wins={len(env.start_windows)} | val_win={val_start_utc} | "
        f"actor_dim={env.actor_obs_dim}",
        flush=True,
    )

    if start_ep >= args.episodes:
        print(f"[Done] {tag} already reached episode {start_ep} >= {args.episodes}.", flush=True)
        if tb_writer is not None:
            tb_writer.close()
        return

    decay_span = max(1, int(args.lr_decay_episodes if args.lr_decay_episodes is not None else args.episodes))
    t_total_start = perf_counter()

    for ep in range(start_ep + 1, args.episodes + 1):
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
        eval_adj_cost = None
        eval_backlog_mwh = None
        eval_op_cost = None
        eval_co2 = None
        eval_sla_pct = None
        eval_defer_cnt = None
        eval_mean_consec_defers = None
        eval_pending_gpu_frac = None
        eval_therm_viols = None
        is_best = False
        val_stats = {}
        if ep == 1 or ep % args.eval_every == 0 or ep == args.episodes:
            _, val_stats = agent.rollout_episode(
                env, seed=args.seed, start_utc=val_start_utc, deterministic=True, collect_buffer=False,
            )
            eval_summary = env.get_episode_summary(scenario=f"val_ep{ep}", upper_strategy="hrl_mpc_ppo", seed=args.seed)
            eval_cost = float(eval_summary["Total_Combined_Cost_USD"])
            eval_adj_cost = float(eval_summary["Work_And_SoC_Adjusted_Cost_USD"])
            eval_backlog_mwh = float(eval_summary["Remaining_Backlog_IT_MWh"])
            eval_op_cost = float(eval_summary["Operating_Cost_Incl_Carbon_USD"])
            eval_co2 = float(eval_summary["Total_CO2_t"])
            eval_sla_pct = float(eval_summary["SLA_Violation_All_Pct"])
            eval_defer_cnt = int(eval_summary["Explicit_Defer_Decisions"])
            eval_mean_consec_defers = float(eval_summary["Mean_Consecutive_Defers"])
            eval_pending_gpu_frac = float(eval_summary["Mean_Pending_GPU_Frac"])
            eval_therm_viols = int(eval_summary["Thermal_Violation_Count"])

            sel_val = float(eval_summary[args.select_metric])
            if not np.isfinite([sel_val, eval_co2, eval_sla_pct, eval_backlog_mwh]).all():
                raise RuntimeError("Non-finite validation result")
            if sel_val < best_eval_metric:
                best_eval_metric = sel_val
                is_best = True
                agent.save(
                    ckpt_dir / "best_checkpoint.pt",
                    extra={
                        "episode": ep,
                        "window_cursor": env._window_cursor,
                        "select_metric": args.select_metric,
                        "best_eval_metric": best_eval_metric,
                        "val_start_utc": val_start_utc,
                        "eval_summary": eval_summary,
                        "cum_train_thermal_violations": cum_train_thermal_viols,
                        "env_flags": env_flags,
                        "args": vars(args),
                    },
                )

        ckpt_extra = {
            "episode": ep,
            "window_cursor": env._window_cursor,
            "select_metric": args.select_metric,
            "best_eval_metric": best_eval_metric,
            "cum_train_thermal_violations": cum_train_thermal_viols,
            "env_flags": env_flags,
            "args": vars(args),
        }
        if ep % 10 == 0:
            agent.save(ckpt_dir / f"ep{ep:03d}_checkpoint.pt", extra=ckpt_extra)
        agent.save(ckpt_dir / "latest_checkpoint.pt", extra=ckpt_extra)

        rec = {
            "episode": ep,
            "physics_mode": "cooling_v3",
            "train_hvac_wape_pct": train_summary["MPC_HVAC_WAPE_Pct"],
            "train_min_sample_c": train_summary["Min_Inlet_Sample_C"],
            "train_max_sample_c": train_summary["Max_Inlet_Sample_C"],
            "train_cold_violations": train_summary["Cold_Violation_Count"],
            "train_window_utc": train_win_iso,
            "val_window_utc": val_start_utc,
            "lr": cur_lr,
            "train_return": rollout_stats["episode_return"],
            "train_total_cost_usd": train_summary["Total_Combined_Cost_USD"],
            "train_work_soc_adj_cost_usd": train_summary["Work_And_SoC_Adjusted_Cost_USD"],
            "train_backlog_it_mwh": train_summary["Remaining_Backlog_IT_MWh"],
            "train_operating_cost_usd": train_summary["Operating_Cost_Incl_Carbon_USD"],
            "train_elec_usd": train_summary["Electricity_Cost_USD"],
            "train_tx_usd": train_summary["TX_Cost_USD"],
            "split_credit": args.split_credit,
            **{k: v for k, v in upd_stats.items() if k.startswith("credit_")},
            **{k: v for k, v in rollout_stats.items() if k.startswith("credit_")},
            **{k: v for k, v in val_stats.items() if k.startswith("eval_")},
            "kl_early_stop": upd_stats["kl_early_stop"],
            "eval_finished": eval_summary["Finished_Tasks"] if val_stats else None,
            "eval_arrived": eval_summary["Arrived_Tasks"] if val_stats else None,
            "eval_dc_co2_t": eval_summary["DC_CO2_t"] if val_stats else None,
            "eval_tx_co2_t": eval_summary["TX_CO2_t"] if val_stats else None,
            "eval_tx_usd": eval_summary["TX_Cost_USD"] if eval_cost is not None else None,
            "eval_sla_penalty_usd": eval_summary["SLA_Penalty_USD"] if eval_cost is not None else None,
            "train_co2_t": train_summary["Total_CO2_t"],
            "train_sla_all_pct": train_summary["SLA_Violation_All_Pct"],
            "train_sla_count": train_summary["SLA_Violation_Count"],
            "train_sla_queue_only": train_summary["SLA_queue_only_Count"],
            "train_sla_explicit_defer": train_summary["SLA_explicit_defer_Count"],
            "train_defer_decisions": train_summary["Explicit_Defer_Decisions"],
            "train_mean_consec_defers": train_summary["Mean_Consecutive_Defers"],
            "train_max_consec_defers": train_summary["Max_Consecutive_Defers"],
            "train_mean_pending_gpu_frac": train_summary["Mean_Pending_GPU_Frac"],
            "train_unavoidable_sla_risk": train_summary["Unavoidable_SLA_Risk_Decisions"],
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
            "eval_work_soc_adj_cost_usd": eval_adj_cost,
            "eval_backlog_it_mwh": eval_backlog_mwh,
            "eval_operating_cost_usd": eval_op_cost,
            "eval_co2_t": eval_co2,
            "eval_sla_all_pct": eval_sla_pct,
            "eval_defer_decisions": eval_defer_cnt,
            "eval_mean_consec_defers": eval_mean_consec_defers,
            "eval_mean_pending_gpu_frac": eval_pending_gpu_frac,
            "eval_thermal_viols": eval_therm_viols,
            "is_best": int(is_best),
        }
        records.append(rec)
        pd.DataFrame(records).to_csv(curve_path, index=False,
                                    float_format="%.12g" if args.split_credit != "off" else "%.6f")

        if tb_writer is not None:
            tb_writer.add_scalar("train/total_cost_usd", rec["train_total_cost_usd"], ep)
            tb_writer.add_scalar("train/work_soc_adj_cost_usd", rec["train_work_soc_adj_cost_usd"], ep)
            tb_writer.add_scalar("train/co2_t", rec["train_co2_t"], ep)
            tb_writer.add_scalar("train/sla_all_pct", rec["train_sla_all_pct"], ep)
            tb_writer.add_scalar("train/defer_decisions", rec["train_defer_decisions"], ep)
            tb_writer.add_scalar("train/entropy", rec["entropy"], ep)
            tb_writer.add_scalar("train/approx_kl", rec["approx_kl"], ep)
            if eval_cost is not None:
                tb_writer.add_scalar("val/total_cost_usd", eval_cost, ep)
                tb_writer.add_scalar("val/work_soc_adj_cost_usd", eval_adj_cost, ep)
                tb_writer.add_scalar("val/co2_t", eval_co2, ep)
                tb_writer.add_scalar("val/sla_all_pct", eval_sla_pct, ep)

        eval_str = (
            f" | VAL adj=${eval_adj_cost:,.1f} raw=${eval_cost:,.1f} CO2={eval_co2:.2f}t "
            f"SLA={eval_sla_pct:.2f}% Def={eval_defer_cnt} ThV={eval_therm_viols}"
            + (" [BEST]" if is_best else "")
            if eval_cost is not None
            else ""
        )
        print(
            f"Ep {ep:03d}/{args.episodes} [{train_win_iso[:10]}] | ret={rollout_stats['episode_return']:8.2f} "
            f"adj=${train_summary['Work_And_SoC_Adjusted_Cost_USD']:,.1f} "
            f"TX=${train_summary['TX_Cost_USD']:,.0f} CO2={train_summary['Total_CO2_t']:.2f}t "
            f"SLA={train_summary['SLA_Violation_All_Pct']:.2f}% Def={train_summary['Explicit_Defer_Decisions']} "
            f"(c={rec['train_mean_consec_defers']:.1f}) "
            f"ThV={train_summary['Thermal_Violation_Count']} ent={upd_stats['entropy']:.3f} "
            f"kl={upd_stats['approx_kl']:.4f} ({rollout_sec:.1f}s+{update_sec:.1f}s){eval_str}",
            flush=True,
        )

    if tb_writer is not None:
        tb_writer.close()

    total_min = (perf_counter() - t_total_start) / 60.0
    print(
        f"[Done] {tag} finished in {total_min:.2f} min | best_{args.select_metric}=${best_eval_metric:,.2f} | "
        f"cum_train_thermal_viols={cum_train_thermal_viols} | ckpt={ckpt_dir / 'best_checkpoint.pt'} | curve={curve_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
