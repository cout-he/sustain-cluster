"""Step-aligned multi-task PPO with feasibility masking and bidirectional KKT credit decomposition."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from algorithms.split_credit import pack_sites, site_scale, split_surrogate

MASK_NEG_INF = -1e9


def _orthogonal_init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class MultiTaskActor(nn.Module):
    """Shared 2-layer MLP scoring discrete actions {Defer, DC1..DCN} per task."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = _orthogonal_init(nn.Linear(obs_dim, hidden_dim), gain=np.sqrt(2.0))
        self.fc2 = _orthogonal_init(nn.Linear(hidden_dim, hidden_dim), gain=np.sqrt(2.0))
        self.head = _orthogonal_init(nn.Linear(hidden_dim, act_dim), gain=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return self.head(h)


class StepCritic(nn.Module):
    """Step-level state-value MLP estimating discounted episode return V(s_t)."""

    def __init__(self, obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = _orthogonal_init(nn.Linear(obs_dim, hidden_dim), gain=np.sqrt(2.0))
        self.fc2 = _orthogonal_init(nn.Linear(hidden_dim, hidden_dim), gain=np.sqrt(2.0))
        self.head = _orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return self.head(h).squeeze(-1)


@dataclass
class PPOConfig:
    hidden_dim: int = 128
    lr: float = 1e-3
    critic_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.002
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 8
    minibatch_steps: int = 64
    target_kl: Optional[float] = 0.05
    split_credit: str = "off"

    def __post_init__(self):
        if self.split_credit not in {"off", "site"}:
            raise ValueError("Unknown split_credit")


class FastNumpyActor:
    """Exact NumPy mirror of MultiTaskActor for microsecond sequential masked task rollout."""

    def __init__(self, actor: MultiTaskActor):
        self.sync_from(actor)

    def sync_from(self, actor: MultiTaskActor) -> None:
        with torch.no_grad():
            self.w1 = actor.fc1.weight.detach().cpu().numpy().astype(np.float32, copy=True).T
            self.b1 = actor.fc1.bias.detach().cpu().numpy().astype(np.float32, copy=True)
            self.w2 = actor.fc2.weight.detach().cpu().numpy().astype(np.float32, copy=True).T
            self.b2 = actor.fc2.bias.detach().cpu().numpy().astype(np.float32, copy=True)
            self.w3 = actor.head.weight.detach().cpu().numpy().astype(np.float32, copy=True).T
            self.b3 = actor.head.bias.detach().cpu().numpy().astype(np.float32, copy=True)

    def logits(self, obs: np.ndarray) -> np.ndarray:
        h = np.tanh(obs @ self.w1 + self.b1)
        h = np.tanh(h @ self.w2 + self.b2)
        return h @ self.w3 + self.b3

    def act_with_probs(
        self,
        obs: np.ndarray,
        rng: np.random.Generator,
        deterministic: bool = False,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[int, float, np.ndarray]:
        z = self.logits(obs).astype(np.float64, copy=True)
        if mask is not None and np.any(mask):
            z = np.where(mask, z, MASK_NEG_INF)
        z_max = float(np.max(z))
        z_shift = z - z_max
        exp_z = np.exp(z_shift)
        if mask is not None and np.any(mask):
            exp_z = np.where(mask, exp_z, 0.0)
        sum_exp = float(np.sum(exp_z))
        probs = exp_z / sum_exp
        if deterministic:
            action = int(np.argmax(z))
        else:
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            action = int(np.searchsorted(cdf, rng.random()))
        log_prob = float(z_shift[action] - np.log(sum_exp))
        return action, log_prob, probs

    def act(
        self,
        obs: np.ndarray,
        rng: np.random.Generator,
        deterministic: bool = False,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[int, float]:
        action, log_prob, _ = self.act_with_probs(obs, rng, deterministic=deterministic, mask=mask)
        return action, log_prob


class StepRolloutBuffer:
    """Stores step-aligned episode trajectories with per-task obs, masks, and lifecycle credit."""

    def __init__(self, actor_obs_dim: int, critic_obs_dim: int, act_dim: int):
        self.actor_obs_dim = actor_obs_dim
        self.critic_obs_dim = critic_obs_dim
        self.act_dim = act_dim
        self.clear()

    def clear(self) -> None:
        self.critic_obs: List[np.ndarray] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []
        self.values: List[float] = []
        self.step_task_obs: List[np.ndarray] = []
        self.step_task_masks: List[np.ndarray] = []
        self.step_task_acts: List[np.ndarray] = []
        self.step_task_logps: List[np.ndarray] = []
        self.site_rows: List[np.ndarray] = []

    def add_step(
        self,
        critic_obs: np.ndarray,
        reward: float,
        done: bool,
        value: float,
        task_obs_list: List[np.ndarray],
        task_mask_list: List[np.ndarray],
        task_act_list: List[int],
        task_logp_list: List[float],
    ) -> None:
        self.critic_obs.append(critic_obs)
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.values.append(float(value))
        if task_obs_list:
            self.step_task_obs.append(np.asarray(task_obs_list, dtype=np.float32))
            self.step_task_masks.append(np.asarray(task_mask_list, dtype=bool))
            self.step_task_acts.append(np.asarray(task_act_list, dtype=np.int64))
            self.step_task_logps.append(np.asarray(task_logp_list, dtype=np.float32))
        else:
            self.step_task_obs.append(np.empty((0, self.actor_obs_dim), dtype=np.float32))
            self.step_task_masks.append(np.empty((0, self.act_dim), dtype=bool))
            self.step_task_acts.append(np.empty((0,), dtype=np.int64))
            self.step_task_logps.append(np.empty((0,), dtype=np.float32))

    def step_task_counts(self) -> List[int]:
        return [arr.shape[0] for arr in self.step_task_obs]

    def __len__(self) -> int:
        return len(self.rewards)


class HRLMPCPPOAgent:
    """Upper-layer multi-task PPO agent with feasibility masking and KKT credit decomposition."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        act_dim: int,
        config: Optional[PPOConfig] = None,
        device: str = "auto",
        seed: int = 123,
    ):
        self.actor_obs_dim = int(actor_obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.act_dim = int(act_dim)
        self.config = config or PPOConfig()

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.rng = np.random.default_rng(seed)

        self.actor = MultiTaskActor(self.actor_obs_dim, self.act_dim, self.config.hidden_dim).to(self.device)
        self.critic = StepCritic(self.critic_obs_dim, self.config.hidden_dim).to(self.device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=self.config.lr,
            eps=1e-5,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=self.config.critic_lr,
            eps=1e-5,
        )
        self.fast_actor = FastNumpyActor(self.actor)

    def set_lr(self, lr: float) -> None:
        ratio = float(lr) / max(1e-12, float(self.config.lr))
        for group in self.actor_optimizer.param_groups:
            group["lr"] = float(lr)
        for group in self.critic_optimizer.param_groups:
            group["lr"] = float(self.config.critic_lr) * ratio

    @torch.no_grad()
    def estimate_value(self, critic_obs: np.ndarray) -> float:
        x = torch.as_tensor(critic_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return float(self.critic(x).item())

    def rollout_episode(
        self,
        env,
        *,
        seed: Optional[int] = None,
        start_utc: Optional[str] = None,
        deterministic: bool = False,
        collect_buffer: bool = True,
    ) -> Tuple[Optional[StepRolloutBuffer], dict]:
        """Run one full episode of masked virtual-reservation routing + lower-layer MPC."""
        self.fast_actor.sync_from(self.actor)
        buffer = StepRolloutBuffer(self.actor_obs_dim, self.critic_obs_dim, self.act_dim) if collect_buffer else None
        split = self.config.split_credit
        multi = matched = remote = routed = 0
        gap = 0.
        diagnostics = {}
        if split != "off" and (env.disable_defer_action or (collect_buffer and deterministic)):
            raise ValueError("Split credit needs a defer action and stochastic training")

        ctx = env.reset(seed=seed) if start_utc is None else env.reset(seed=seed, start_utc=start_utc)
        done = False
        episode_return = 0.0

        while not done:
            step_idx = ctx["step_idx"]
            critic_obs = ctx["critic_obs"]
            value = self.estimate_value(critic_obs) if collect_buffer else 0.0

            decision_tasks = ctx["decision_tasks"]
            task_obs_list: List[np.ndarray] = []
            task_mask_list: List[np.ndarray] = []
            task_act_list: List[int] = []
            task_logp_list: List[float] = []
            route_probs, costs = [], []

            for t_pos, task in enumerate(decision_tasks):
                obs_i, mask_i, dc_costs_i = env.build_task_obs_and_mask(task, ctx)
                act_i, logp_i, probs_i = self.fast_actor.act_with_probs(
                    obs_i, self.rng, deterministic=deterministic, mask=mask_i,
                )
                if not collect_buffer and act_i > 0 and hasattr(env, "dc_id_to_idx"):
                    routed += 1
                    remote += int(act_i - 1 != env.dc_id_to_idx[task.origin_dc_id])
                    if np.count_nonzero(mask_i[1:]) > 1:
                        multi += 1
                        excess = float(dc_costs_i[act_i-1] - min(dc_costs_i[mask_i[1:]]))
                        gap += excess
                        matched += int(excess <= 1e-6)
                if collect_buffer:
                    if split != "off":
                        route_probs.append(probs_i)
                        costs.append(dc_costs_i)
                    task_obs_list.append(obs_i)
                    task_mask_list.append(mask_i)
                    task_logp_list.append(logp_i)
                env.apply_virtual_reservation(task, act_i, ctx)
                task_act_list.append(act_i)

            next_ctx, reward, done, _ = env.step(task_act_list, ctx)
            episode_return += reward
            if collect_buffer:
                if split != "off":
                    if costs:
                        packed = pack_sites(route_probs, costs, task_act_list)
                    else:
                        packed = np.empty((0, 2 + 2*env.num_dcs), dtype=np.float32)
                    buffer.site_rows.append(packed)
                buffer.add_step(
                    critic_obs, reward, done, value,
                    task_obs_list, task_mask_list, task_act_list, task_logp_list,
                )
            ctx = next_ctx

        if not collect_buffer and routed:
            diagnostics.update(eval_remote_pct=100*remote/routed, eval_multi_site_n=multi,
                               eval_min_cost_pct=100*matched/multi if multi else None,
                               eval_site_gap_usd=gap/multi if multi else None)
        stats = {"episode_return": episode_return, "steps": env.step_idx, **diagnostics}
        return buffer, stats

    def compute_gae(self, buffer: StepRolloutBuffer) -> Tuple[np.ndarray, np.ndarray]:
        n = len(buffer)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        gamma = self.config.gamma
        lam = self.config.gae_lambda
        values = buffer.values
        rewards = buffer.rewards
        dones = buffer.dones

        for t in reversed(range(n)):
            next_non_terminal = 0.0 if dones[t] else 1.0
            next_val = 0.0 if (t == n - 1 or dones[t]) else values[t + 1]
            delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + gamma * lam * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + np.asarray(values, dtype=np.float32)
        return advantages, returns

    def update(self, buffer: StepRolloutBuffer) -> Dict[str, float]:
        """Vectorized masked PPO update with optional split spatiotemporal credit."""
        step_advantages, returns = self.compute_gae(buffer)
        adv_std = float(np.std(step_advantages))
        if adv_std > 1e-8:
            step_advantages = (step_advantages - float(np.mean(step_advantages))) / (adv_std + 1e-8)

        task_advs_per_step = [
            np.full(arr.shape[0], step_advantages[t], dtype=np.float32)
            for t, arr in enumerate(buffer.step_task_obs)
        ]
        diagnostics: Dict[str, float] = {}
        split = self.config.split_credit != "off"
        if split:
            if len(buffer.site_rows) != len(buffer):
                raise ValueError("Missing conditional site data")
            scale = site_scale(np.concatenate(buffer.site_rows))
            diagnostics["credit_site_rms_usd"] = scale

        n_steps = len(buffer)
        critic_obs_all = torch.as_tensor(np.asarray(buffer.critic_obs, dtype=np.float32), device=self.device)
        returns_all = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        mb_size = max(1, min(self.config.minibatch_steps, n_steps))
        policy_losses, value_losses, entropies, kls, clip_fracs = [], [], [], [], []
        early_stop = False

        for _ in range(self.config.ppo_epochs):
            perm = self.rng.permutation(n_steps)
            for start in range(0, n_steps, mb_size):
                step_ids = perm[start:start + mb_size]

                obs_chunks = []
                mask_chunks = []
                act_chunks = []
                old_logp_chunks = []
                adv_chunks = []
                weight_chunks = []
                route_chunks = []

                active_steps = 0
                for sid in step_ids:
                    t_obs = buffer.step_task_obs[sid]
                    k_t = t_obs.shape[0]
                    if k_t == 0:
                        continue
                    active_steps += 1
                    obs_chunks.append(t_obs)
                    mask_chunks.append(buffer.step_task_masks[sid])
                    act_chunks.append(buffer.step_task_acts[sid])
                    old_logp_chunks.append(buffer.step_task_logps[sid])
                    adv_chunks.append(task_advs_per_step[sid])
                    if split:
                        route_chunks.append(buffer.site_rows[sid])
                    weight_chunks.append(np.full(k_t, 1.0 / k_t, dtype=np.float32))

                step_ids_t = torch.as_tensor(step_ids, dtype=torch.long, device=self.device)
                values_pred = self.critic(critic_obs_all[step_ids_t])
                value_loss = 0.5 * torch.mean((values_pred - returns_all[step_ids_t]) ** 2)

                if active_steps > 0:
                    mb_obs = torch.as_tensor(np.concatenate(obs_chunks, axis=0), device=self.device)
                    mb_masks = torch.as_tensor(np.concatenate(mask_chunks, axis=0), dtype=torch.bool, device=self.device)
                    mb_acts = torch.as_tensor(np.concatenate(act_chunks, axis=0), device=self.device)
                    mb_old_logp = torch.as_tensor(np.concatenate(old_logp_chunks, axis=0), device=self.device)
                    mb_adv = torch.as_tensor(np.concatenate(adv_chunks, axis=0), device=self.device)
                    mb_w = torch.as_tensor(np.concatenate(weight_chunks, axis=0), device=self.device) / float(active_steps)

                    logits = self.actor(mb_obs)
                    masked_logits = logits.masked_fill(~mb_masks, MASK_NEG_INF)
                    dist = Categorical(logits=masked_logits)
                    new_logp = dist.log_prob(mb_acts)
                    log_ratio = new_logp - mb_old_logp
                    ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))

                    if split:
                        rows = torch.as_tensor(np.concatenate(route_chunks), device=self.device)
                        surrogate = split_surrogate(masked_logits, mb_acts, mb_adv, rows, self.config.clip_eps, scale)
                    else:
                        surr1 = ratio * mb_adv
                        surr2 = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * mb_adv
                        surrogate = torch.minimum(surr1, surr2)
                    policy_loss = -torch.sum(mb_w * surrogate)
                    entropy = torch.sum(mb_w * dist.entropy())

                    with torch.no_grad():
                        approx_kl = float(torch.sum(mb_w * ((ratio - 1.0) - log_ratio)).item())
                        clip_frac = float(
                            torch.sum(mb_w * ((torch.abs(ratio - 1.0) > self.config.clip_eps).float())).item()
                        )
                else:
                    policy_loss = torch.zeros((), device=self.device)
                    entropy = torch.zeros((), device=self.device)
                    approx_kl = 0.0
                    clip_frac = 0.0

                actor_loss = policy_loss - self.config.ent_coef * entropy
                critic_loss = self.config.vf_coef * value_loss
                if not (torch.isfinite(actor_loss) and torch.isfinite(critic_loss)):
                    raise RuntimeError(
                        f"Non-finite PPO loss encountered: actor={actor_loss.item()}, critic={critic_loss.item()}"
                    )

                if active_steps > 0:
                    self.actor_optimizer.zero_grad()
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm, error_if_nonfinite=True)
                    self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm, error_if_nonfinite=True)
                self.critic_optimizer.step()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(approx_kl)
                clip_fracs.append(clip_frac)

                if self.config.target_kl is not None and approx_kl > 1.5 * self.config.target_kl:
                    early_stop = True
                    break
            if early_stop:
                break

        self.fast_actor.sync_from(self.actor)
        return {
            **diagnostics,
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(kls)),
            "clip_frac": float(np.mean(clip_fracs)),
            "kl_early_stop": int(early_stop),
        }

    def save(self, path, extra: Optional[dict] = None) -> None:
        payload = {
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "rng_state": self.rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "actor_obs_dim": self.actor_obs_dim,
            "critic_obs_dim": self.critic_obs_dim,
            "act_dim": self.act_dim,
            "config": self.config.__dict__,
            "extra": extra or {},
        }
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path,
        device: str = "auto",
        seed: int = 123,
        *,
        load_training_state: bool = False,
    ) -> "HRLMPCPPOAgent":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        valid_keys = set(PPOConfig.__dataclass_fields__.keys())
        cfg_dict = {k: v for k, v in payload["config"].items() if k in valid_keys}
        cfg = PPOConfig(**cfg_dict)
        agent = cls(
            actor_obs_dim=payload["actor_obs_dim"],
            critic_obs_dim=payload["critic_obs_dim"],
            act_dim=payload["act_dim"],
            config=cfg,
            device=device,
            seed=seed,
        )
        agent.actor.load_state_dict(payload["actor_state_dict"])
        agent.critic.load_state_dict(payload["critic_state_dict"])
        if load_training_state:
            if "actor_optimizer_state_dict" in payload:
                agent.actor_optimizer.load_state_dict(payload["actor_optimizer_state_dict"])
            if "critic_optimizer_state_dict" in payload:
                agent.critic_optimizer.load_state_dict(payload["critic_optimizer_state_dict"])
            if "rng_state" in payload and payload["rng_state"] is not None:
                agent.rng.bit_generator.state = payload["rng_state"]
            if "torch_rng_state" in payload and payload["torch_rng_state"] is not None:
                try:
                    torch.set_rng_state(payload["torch_rng_state"].cpu())
                except Exception:
                    pass
            if (
                torch.cuda.is_available()
                and payload.get("cuda_rng_state") is not None
            ):
                try:
                    torch.cuda.set_rng_state_all([s.cpu() for s in payload["cuda_rng_state"]])
                except Exception:
                    pass
        agent.fast_actor.sync_from(agent.actor)
        return agent
