"""Uniformly sample disagreements within each training day, before reading outcomes."""
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credit_replay import (CKPT, SEED, V3_TRAIN_WINDOWS_UTC, OUT, evaluation_env,
                                   load_actor, read_config, digest, METRICS, decisions, rollout)


def compare(index):
    window = V3_TRAIN_WINDOWS_UTC[index]
    menu = pd.read_csv(OUT / f"menu_w{index}.csv")
    if (not menu.window.eq(window).all() or not menu.checkpoint.eq(digest(CKPT)).all()
            or menu.total_ties.sum()):
        raise ValueError("Require the same policy and unique minima")
    count = int(menu.loc[menu.dispatch == 1, "total"].sum())
    sample = set(np.random.default_rng([SEED, index]).choice(count, 6, replace=False))
    random.seed(SEED)
    np.random.seed(SEED)
    cfg = read_config(ROOT / "configs/credit_pilot.yaml")
    env = evaluation_env("ppo_full", cfg, SEED, window)
    ctx = env.reset(seed=SEED)
    actor, _ = load_actor(CKPT, env)
    seen, rows = 0, []
    for step in range(96):
        scratch = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in ctx.items()}
        actions, selected = [], []
        for pos, task in enumerate(ctx["decision_tasks"]):
            obs, mask, sp = env.build_task_obs_and_mask(task, scratch)
            a, _ = actor.act(obs, None, deterministic=True, mask=mask)
            sites = np.flatnonzero(mask[1:])
            if a and len(sites) > 1:
                nom = env.estimate_task_dc_costs(task, scratch, use_shadow=False)[0]
                left, right = sites[nom[sites].argmin()], sites[sp[sites].argmin()]
                if left != right:
                    if seen in sample:
                        selected.append((seen, pos, left, right, nom, sp))
                    seen += 1
            env.apply_virtual_reservation(task, a, scratch)
            actions.append(a)
        for ordinal, pos, left, right, nom, sp in selected:
            task = ctx["decision_tasks"][pos]
            state = random.getstate(), np.random.get_state()
            pair = []
            try:
                for rule, site in (("nominal", left), ("shadow", right)):
                    random.setstate(state[0])
                    np.random.set_state(state[1])
                    branch = rollout(env, ctx, actor, pos, site, actions, 16, metrics=METRICS)
                    pair.append(dict(window=window, ordinal=ordinal, population=count, step=step,
                                     uid=task._hrl_uid, duration_min=task.duration, actor_action=actions[pos],
                                     rule=rule, site=env.dcs[site].dc_id, nominal_usd=nom[site],
                                     sp_usd=sp[site], **branch))
            finally:
                random.setstate(state[0])
                np.random.set_state(state[1])
            if pair[0]["inputs_sha256"] != pair[1]["inputs_sha256"]:
                raise RuntimeError("Unmatched external inputs")
            rows.extend(pair)
            print(index, step, ordinal, flush=True)
        ref, _ = decisions(env, ctx, actor)
        if ref != actions:
            raise RuntimeError("Reference changed")
        ctx = env.step(actions, ctx)[0]
    if seen != count or len(rows) != 12:
        raise RuntimeError("Disagreement count mismatch")
    pd.DataFrame(rows).to_csv(OUT / f"disagree_w{index}.csv", index=False)


if __name__ == "__main__":
    compare(int(sys.argv[1]))
