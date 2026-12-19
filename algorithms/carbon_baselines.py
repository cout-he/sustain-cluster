"""Upper policies with identical Cooling V3 accounting. No training or lookahead past MPC."""
import numpy as np


def choose_slot(ci, feasible, last_start, duration_slots=None):
    """Return (site, delay). Earliest slot wins ties, then lowest site index.

    Delayed Greedy minimizes start-slot intensity. The window variant
    minimizes mean intensity across a contiguous execution interval.
    Only full windows are compared; long jobs use the observed horizon now.
    """
    sites, horizon = ci.shape
    scores = ci
    if duration_slots is not None:
        width = min(horizon, max(1, int(np.ceil(duration_slots))))
        scores = np.lib.stride_tricks.sliding_window_view(ci, width, axis=1).mean(axis=-1)
    valid = feasible[:, None] & (np.arange(scores.shape[1]) <= last_start[:, None])
    if not valid.any():
        raise ValueError("No admissible site")
    slot, site = divmod(int(np.argmin(np.where(valid, scores, np.inf).T)), sites)
    return site, slot


def dispatch(env, ctx, policy):
    """Actions follow the native convention 0=Defer, sites 1..N."""
    if env.disable_defer_action or env.forecast_noise_std:
        raise ValueError("These comparisons require the six-action environment and exact forecasts")
    if policy not in {"local", "lowest_ci", "lowest_price", "delayed_greedy", "carbon_window", "sp_greedy", "nominal_greedy"}:
        raise ValueError(f"Unknown baseline: {policy}")
    if policy in ("sp_greedy", "nominal_greedy") and env.use_state_sp != (policy == "sp_greedy"):
        raise ValueError("Greedy cost source does not match policy")
    if policy == "local":
        # No migration or deferral. Busy sites queue their own jobs.
        return [1 + env.dc_id_to_idx[t.origin_dc_id] for t in ctx["decision_tasks"]]
    horizon = ctx["nominal_price_traj"].shape[1]
    ci = np.stack([dc.ci_manager.carbon_smooth[
        (dc.ci_manager.time_step + np.arange(horizon)) % len(dc.ci_manager.carbon_smooth)
    ] for dc in env.dcs]) / 1000.
    price = ctx["nominal_price"] - env.carbon_price * ctx["ci_kg"]
    actions = []
    for task in ctx["decision_tasks"]:
        cost, _, tx = env.estimate_task_dc_costs(task, ctx)
        mask, fit = env.compute_task_action_mask(task, ctx, tx_delay_s=tx)
        allowed = mask[1:]
        if policy in {"delayed_greedy", "carbon_window"}:
            # Re-evaluate each step; no speculative capacity reservation.
            slack = env._estimate_expected_finish_slack_min(task, ctx, fit, tx)
            remaining = env.max_steps - env.step_idx
            limit = min(horizon - 1, remaining - int(np.ceil(task.duration / env.timestep_min)))
            last = np.clip(np.floor((slack + 1e-6)/env.timestep_min), 0, max(0, limit))
            if not mask[0]:
                last.fill(0)
            duration = task.duration/env.timestep_min if policy == "carbon_window" else None
            site, delay = choose_slot(ci, allowed, last, duration)
            action = 0 if delay else 1 + site
        else:
            scores = {"lowest_ci": ci[:, 0], "lowest_price": price,
                      "sp_greedy": cost, "nominal_greedy": cost}[policy]
            action = 1 + int(np.argmin(np.where(allowed, scores, np.inf)))
        env.apply_virtual_reservation(task, action, ctx)
        actions.append(action)
    return actions
