"""Measure price disagreements before acting, under the full site mask."""
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credit_replay import (CKPT, SEED, V3_TRAIN_WINDOWS_UTC, OUT, evaluation_env,
                                   load_actor, read_config, digest)
from envs.hierarchical_cluster_env import TX_KWH_PER_GB


def audit(index):
    window = V3_TRAIN_WINDOWS_UTC[index]
    random.seed(SEED)
    np.random.seed(SEED)
    cfg = read_config(ROOT / "configs/credit_pilot.yaml")
    env = evaluation_env("ppo_full", cfg, SEED, window)
    ctx = env.reset(seed=SEED)
    actor, episode = load_actor(CKPT, env)
    rows = []
    for step in range(96):
        actions = []
        for task in ctx["decision_tasks"]:
            obs, mask, sp = env.build_task_obs_and_mask(task, ctx)
            a, _ = actor.act(obs, None, deterministic=True, mask=mask)
            sites = np.flatnonzero(mask[1:])
            if len(sites) >= 2:
                nominal, fee, _ = env.estimate_task_dc_costs(task, ctx, use_shadow=False)
                origin = env.dc_id_to_idx[task.origin_dc_id]
                tx = fee + env.carbon_price * task.bandwidth_gb * TX_KWH_PER_GB * ctx["ci_kg"][origin]
                tx[origin] = 0.
                record = dict(step=step, uid=task._hrl_uid, dispatch=int(a > 0),
                              local_possible=int(mask[origin+1]), sites=len(sites))
                for mode, deduction in (("total", 0.), ("no_fee", fee), ("compute", tx)):
                    left, right = (nominal-deduction)[sites], (sp-deduction)[sites]
                    if not np.isfinite([left, right]).all():
                        raise ValueError("Nonfinite site cost")
                    x, y = left - left.min() <= 1e-9, right - right.min() <= 1e-9
                    record[mode] = int(not (x & y).any())
                    record[mode+"_ties"] = int(x.sum() > 1 or y.sum() > 1)
                rows.append(record)
            env.apply_virtual_reservation(task, a, ctx)
            actions.append(a)
        ctx = env.step(actions, ctx)[0]
    df = pd.DataFrame(rows)
    out = df.groupby(["step", "dispatch", "local_possible"]).agg(
        decisions=("uid", "size"), **{c: (c, "sum") for c in df.columns[5:]}).reset_index()
    OUT.mkdir(exist_ok=True)
    out.assign(window=window, episode=episode, checkpoint=digest(CKPT)).to_csv(
        OUT / f"menu_w{index}.csv", index=False)
    print(out.groupby("dispatch").sum().to_string())


if __name__ == "__main__":
    audit(int(sys.argv[1]))
