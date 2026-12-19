"""Revisit marginal-carbon probes with real jobs and a frozen scheduling policy."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.carbon_diagnostic import (CKPT, SEED, STEPS, REPORT, V3_TRAIN_WINDOWS_UTC,
                                       digest, evaluation_env, load_actor, read_config)


def decisions(env, ctx, actor, collect=False, override=None):
    actions, candidates = [], []
    for pos, task in enumerate(ctx["decision_tasks"]):
        obs, mask, sp = env.build_task_obs_and_mask(task, ctx)
        action, _ = actor.act(obs, None, deterministic=True, mask=mask)
        if collect and action and mask[1:].sum() >= 2:
            candidates.append((pos, mask[1:], sp))
        if override is not None and pos == override[0]:
            action = override[1]
            if not action or not mask[action]:
                raise ValueError("Intervention must be an eligible site")
        env.apply_virtual_reservation(task, action, ctx)
        actions.append(action)
    return actions, candidates


def update_inputs(digest_obj, env, ctx, first_uid):
    digest_obj.update(ctx["nominal_price_traj"].tobytes())
    digest_obj.update(ctx["ci_kg"].tobytes())
    digest_obj.update(np.array([dc.weather_manager.get_current_state() for dc in env.dcs]).tobytes())
    digest_obj.update(str(env.current_time).encode())
    for t in env.current_tasks:
        if t._hrl_uid >= first_uid:
            digest_obj.update(repr((t._hrl_uid, t.job_name, t.origin_dc_id, t.cores_req,
                                    t.gpu_req, t.mem_req, t.bandwidth_gb, t.duration,
                                    t.arrival_time, t.sla_deadline)).encode())


def rollout(source, context, actor, pos, site, original, horizon, traces=None, *, metrics=()):
    table = source.cluster.tasks
    env, ctx = copy.deepcopy((source, context), {id(table): table})
    env.max_steps = env.step_idx + horizon
    uid = ctx["decision_tasks"][pos]._hrl_uid
    initial_arrived = env._next_task_uid
    future = {}
    first_uid = 0
    digest_obj = hashlib.sha256()
    other_pending = 0
    step_cost = 0.
    for k in range(horizon):
        for t in env.current_tasks:
            if t._hrl_uid >= initial_arrived:
                future[t._hrl_uid] = t
        update_inputs(digest_obj, env, ctx, first_uid)
        first_uid = env._next_task_uid
        actions, _ = decisions(env, ctx, actor, override=(pos, site + 1) if k == 0 else None)
        if k == 0 and (actions[:pos] != original[:pos] or
                       (site + 1 == original[pos] and actions != original)):
            raise RuntimeError("Frozen reference or prefix changed")
        ctx, _, done, info = env.step(actions, ctx)
        if done != (k == horizon - 1):
            raise RuntimeError("Replay horizon mismatch")
        step_cost += info["step_cost_usd"]
        other_pending += sum(t._hrl_uid != uid for dc in env.dcs for t in dc.pending_tasks)
    summary = env.get_episode_summary("replay", "frozen")
    violated = {i for i, rec in env.task_records.items() if rec["sla_violated"]}
    if len(violated) != summary["SLA_Violation_Count"]:
        raise RuntimeError("Per-task SLA ledger does not match the environment total")
    trace = {i: dict(arrival=t.arrival_time, deadline=t.sla_deadline, duration=t.duration,
                     origin=t.origin_dc_id, dest=t.dest_dc_id, deferred=getattr(t, "_hrl_defer_count", 0),
                     queued=t.queue_arrival_time, start=t.start_time, finish=t.finish_time,
                     waits=t.wait_intervals) for i, t in future.items()}
    if traces is not None:
        traces[site] = trace
    missed = {i: attrs for i, attrs in trace.items() if i in violated}
    if len(missed) != sum(i >= initial_arrived for i in violated):
        raise RuntimeError("Future-task SLA audit incomplete")
    return dict(inputs_sha256=digest_obj.hexdigest(), step_cost_usd=step_cost,
                **{key: summary[key] for key in metrics},
                future_violations_json=json.dumps(missed, default=str, sort_keys=True),
                soc_term_usd=summary["SoC_Adjusted_Cost_USD"] - summary["Total_Combined_Cost_USD"],
                work_term_usd=summary["Work_And_SoC_Adjusted_Cost_USD"] - summary["SoC_Adjusted_Cost_USD"],
                adjusted_usd=summary["Work_And_SoC_Adjusted_Cost_USD"],
                raw_usd=summary["Total_Combined_Cost_USD"],
                tx_usd=summary["TX_Cost_USD"], operating_usd=summary["Operating_Cost_Incl_Carbon_USD"],
                own_sla=int(uid in violated), other_sla=len(violated - {uid}),
                future_arrival_sla=sum(i >= initial_arrived for i in violated),
                other_pending_task_steps=other_pending,
                queue_only=summary["SLA_queue_only_Count"])

OUT = REPORT / "closed_loop"
METRICS = ("Total_CO2_t", "TX_CO2_t", "Battery_Final_Stored_kWh", "Remaining_Backlog_IT_MWh",
           "Thermal_Violation_Count", "Finished_Tasks")


def probe_window(index, horizon):
    window = V3_TRAIN_WINDOWS_UTC[index]
    random.seed(SEED)
    np.random.seed(SEED)
    cfg = read_config(ROOT / "configs/credit_pilot.yaml")
    env = evaluation_env("ppo_full", cfg, SEED, window)
    ctx = env.reset(seed=SEED)
    actor, episode = load_actor(CKPT, env)
    checksum = digest(CKPT)
    if episode != 5 or checksum != "c873c1cbb972fd42307cca5a32fa38a4aeffbe27cc66d9bba487c3064040497c":
        raise ValueError("Expected the same frozen actor as the original probes")
    probes = pd.read_csv(REPORT / "probes.csv")
    probes = probes[(probes.window == window) & (probes.delay == 0)]
    if set(probes.step) != set(STEPS):
        raise ValueError("Missing time points")
    # Exploratory follow-up of the largest contributor in the pulse audit.
    if horizon == 88:
        if index != 3:
            raise ValueError("88 steps is reserved for the November follow-up")
        probes = probes[(probes.step == 8) & (probes.uid == 1762)]
        if set(probes.site) != {4, 5}:
            raise ValueError("Expected the original DC4/DC5 comparison")
    steps = set(probes.step)
    rows = []
    for step in range(max(steps)+1):
        if step in steps:
            scratch = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in ctx.items()}
            original, _ = decisions(env, scratch, actor)
            for uid, group in probes[probes.step == step].groupby("uid"):
                rows.extend(intervene(env, ctx, actor, original, uid, group, horizon))
            print(f"Window {index}, step {step}, {len(rows)} branches", flush=True)
        actions, _ = decisions(env, ctx, actor)
        if step in steps and actions != original:
            raise RuntimeError("Intervention changed the reference")
        ctx = env.step(actions, ctx)[0]
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).assign(checkpoint=checksum, horizon=horizon).to_csv(
        OUT / f"h{horizon}_w{index}.csv", index=False)


def intervene(env, ctx, actor, original, uid, group, horizon):
    scratch = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in ctx.items()}
    for pos, task in enumerate(ctx["decision_tasks"]):
        if task._hrl_uid == uid:
            break
        env.apply_virtual_reservation(task, original[pos], scratch)
    else:
        raise RuntimeError("Probe not found")
    obs, mask, sp = env.build_task_obs_and_mask(task, scratch)
    nominal, tx, delay = env.estimate_task_dc_costs(task, scratch, use_shadow=False)
    action, _, p = actor.act_with_probs(obs, None, deterministic=True, mask=mask)
    sites = np.array([env.dc_id_to_idx[s] for s in group.site])
    fits = ((scratch["virt_cpu"] >= task.cores_req) & (scratch["virt_gpu"] >= task.gpu_req)
            & (scratch["virt_mem"] >= task.mem_req))
    slack = env._estimate_post_defer_slack_min(task, scratch, fits, delay)
    np.testing.assert_array_equal(np.sort(sites), np.flatnonzero(mask[1:] & fits & (delay < 900) & (slack >= 0)))
    np.testing.assert_allclose(env.task_it_power_kw(task)[sites]*group.slots*env.dt_h, group.it_kwh)
    if action != original[pos] or not mask[0] or not (group.origin == task.origin_dc_id).all():
        raise RuntimeError("Mismatched prefix")
    mass = p[sites+1].sum()
    state = random.getstate(), np.random.get_state()
    rows = []
    try:
        for site, item in zip(sites, group.itertuples()):
            def run():
                random.setstate(state[0])
                np.random.set_state(state[1])
                return rollout(env, ctx, actor, pos, site, original, horizon, metrics=METRICS)
            result = run()
            if item.step == STEPS[0] and not rows and result != run():
                raise RuntimeError("Non-reproducible intervention")
            rows.append(dict(window=item.window, step=item.step, uid=uid, sample=item.sample,
                             site=item.site, q=p[site+1]/mass, subset_mass=mass/(1-p[0]),
                             defer_prob=p[0], actor_action=action, sp_usd=sp[site],
                             nominal_usd=nominal[site], fee_usd=tx[site], **result))
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
    if len({r["inputs_sha256"] for r in rows}) != 1:
        raise RuntimeError("Exogenous arrivals differ")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(4))
    parser.add_argument("--horizon", type=int, choices=[16, 28, 88], default=16)
    args = parser.parse_args()
    probe_window(args.index, args.horizon)
