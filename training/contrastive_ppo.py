"""Stage 7 Contrastive-PPO Fine-Tuning Pipeline.

Optimizes our from-scratch Contrastive Dual-Encoder (Stage 6 initialized) directly inside
the TempleRun simulator using GAE, clipped PPO surrogate updates on masked dual-encoder
cosine logits, truncation bootstrapping, critic warmup, and ActionOrthogonalityLoss.

Training-only critic weights are stripped from saved inference checkpoints:
  - checkpoints/stage7_world_a.pt (World A, allow_approach_turn=False)
  - checkpoints/stage7_world_b.pt (World B, allow_approach_turn=True)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import templerun_rl.constants as C
import templerun_rl.sim_env as sim
import torch
import torch.nn.functional as F
from torch.optim import Adam

from agents.system1_agent import SystemOneAgent
from data.long_run_generator import load_world_b_config
from game.action_controller import compute_action_mask
from models.contrastive_actor_critic import ContrastiveActorCritic
from models.losses import ActionOrthogonalityLoss
from training.stage6_pretrain import evaluate_policy_on_world


def build_rl_sim_config(
    world: str,
    curriculum_max_start_dist: float = 5000.0,
    curriculum_deep_start_frac: float = 0.35,
    curriculum_dist_power: float = 1.5,
) -> dict[str, Any]:
    """Construct RL environment config matching World A or World B with speed curriculum."""
    w = world.strip().upper()
    if w == "B":
        cfg = load_world_b_config()
    elif w == "A":
        cfg = dict(sim.DEFAULT_SIM_CONFIG)
    else:
        raise ValueError(f"Unknown world {world!r}; expected 'A' or 'B'.")

    cfg["curriculum_max_start_dist"] = float(curriculum_max_start_dist)
    cfg["curriculum_deep_start_frac"] = float(curriculum_deep_start_frac)
    cfg["curriculum_dist_power"] = float(curriculum_dist_power)
    return cfg


def build_rl_env(
    world: str,
    seed: int,
    max_steps: int = 4000,
    curriculum_max_start_dist: float = 5000.0,
    curriculum_deep_start_frac: float = 0.35,
    curriculum_dist_power: float = 1.5,
) -> sim.TempleRunSimEnv:
    """Create TempleRunSimEnv configured with TempleRun-RL dense shaping rewards."""
    w = world.strip().upper()
    cfg = build_rl_sim_config(
        world=w,
        curriculum_max_start_dist=curriculum_max_start_dist,
        curriculum_deep_start_frac=curriculum_deep_start_frac,
        curriculum_dist_power=curriculum_dist_power,
    )
    return sim.TempleRunSimEnv(
        config=cfg,
        seed=seed,
        max_episode_steps=max_steps,
        action_history_len=4,
        action_cost=0.02,
        reaction_bonus=0.1,
        turn_spam_penalty=0.1,
        idle_action_penalty=0.05,
        airborne_action_penalty=0.08,
        strafe_penalty=0.05,
        narrow_hold_bonus=0.18,
        aim_center_weight=1.0,
        turn_buffer_bonus=0.5 if w == "B" else 0.0,
        landing_hazard_penalty=0.30,
    )


def _sim_worker_loop(
    conn: Any,
    world: str,
    worker_seed: int,
    max_steps: int,
    allow_approach: bool,
    curriculum_max_start_dist: float = 5000.0,
    curriculum_deep_start_frac: float = 0.35,
    curriculum_dist_power: float = 1.5,
):
    """Persistent subprocess loop executing one TempleRunSimEnv with auto-reset."""
    env = build_rl_env(
        world=world,
        seed=worker_seed,
        max_steps=max_steps,
        curriculum_max_start_dist=curriculum_max_start_dist,
        curriculum_deep_start_frac=curriculum_deep_start_frac,
        curriculum_dist_power=curriculum_dist_power,
    )
    ep_counter = 0

    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                seed = data if data is not None else worker_seed + ep_counter * 101
                obs, info = env.reset(seed=seed)
                mask = compute_action_mask(obs[:39], allow_approach_turn=allow_approach)
                conn.send((obs.astype(np.float32), mask.astype(bool), info))
            elif cmd == "step":
                next_obs, reward, term, trunc, info = env.step(int(data))
                if term or trunc:
                    terminal_obs = next_obs.copy()
                    ep_dist = float(info.get("raw_state", {}).get("distance", 0.0))
                    ep_counter += 1
                    reset_obs, _ = env.reset(seed=worker_seed + ep_counter * 101)
                    mask = compute_action_mask(reset_obs[:39], allow_approach_turn=allow_approach)
                    conn.send(
                        (
                            reset_obs.astype(np.float32),
                            mask.astype(bool),
                            float(reward),
                            bool(term),
                            bool(trunc),
                            terminal_obs.astype(np.float32),
                            ep_dist,
                        )
                    )
                else:
                    mask = compute_action_mask(next_obs[:39], allow_approach_turn=allow_approach)
                    conn.send(
                        (
                            next_obs.astype(np.float32),
                            mask.astype(bool),
                            float(reward),
                            False,
                            False,
                            None,
                            0.0,
                        )
                    )
            elif cmd == "close":
                conn.close()
                break
    except EOFError:
        pass


class DummySimVecEnv:
    """Single-process synchronous vectorized env matching SubprocSimVecEnv API."""

    def __init__(
        self,
        world: str,
        n_envs: int = 2,
        base_seed: int = 85000,
        max_steps: int = 4000,
        curriculum_max_start_dist: float = 5000.0,
        curriculum_deep_start_frac: float = 0.35,
        curriculum_dist_power: float = 1.5,
    ):
        self.n_envs = n_envs
        self.world = world.strip().upper()
        self.allow_approach = self.world == "B"
        self._envs = [
            build_rl_env(
                world=self.world,
                seed=base_seed + i * 10007,
                max_steps=max_steps,
                curriculum_max_start_dist=curriculum_max_start_dist,
                curriculum_deep_start_frac=curriculum_deep_start_frac,
                curriculum_dist_power=curriculum_dist_power,
            )
            for i in range(n_envs)
        ]
        self._seeds = [base_seed + i * 10007 for i in range(n_envs)]
        self._ep_counts = [0] * n_envs

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        obs_list, mask_list = [], []
        for i, env in enumerate(self._envs):
            obs, _ = env.reset(seed=self._seeds[i] + self._ep_counts[i] * 101)
            obs_list.append(obs.astype(np.float32))
            mask_list.append(compute_action_mask(obs[:39], allow_approach_turn=self.allow_approach))
        return np.stack(obs_list), np.stack(mask_list)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray | None], list[float]]:
        obs_l, mask_l, rew_l, term_l, trunc_l, term_obs_l, ep_dists = [], [], [], [], [], [], []
        for i, (env, act) in enumerate(zip(self._envs, actions, strict=True)):
            next_obs, rew, term, trunc, info = env.step(int(act))
            if term or trunc:
                ep_dists.append(float(info.get("raw_state", {}).get("distance", 0.0)))
                term_obs_l.append(next_obs.astype(np.float32))
                self._ep_counts[i] += 1
                res_obs, _ = env.reset(seed=self._seeds[i] + self._ep_counts[i] * 101)
                obs_l.append(res_obs.astype(np.float32))
                mask_l.append(compute_action_mask(res_obs[:39], allow_approach_turn=self.allow_approach))
            else:
                term_obs_l.append(None)
                obs_l.append(next_obs.astype(np.float32))
                mask_l.append(compute_action_mask(next_obs[:39], allow_approach_turn=self.allow_approach))
            rew_l.append(float(rew))
            term_l.append(bool(term))
            trunc_l.append(bool(trunc))
        return (
            np.stack(obs_l),
            np.stack(mask_l),
            np.asarray(rew_l, dtype=np.float32),
            np.asarray(term_l, dtype=bool),
            np.asarray(trunc_l, dtype=bool),
            term_obs_l,
            ep_dists,
        )

    def close(self) -> None:
        pass


class SubprocSimVecEnv:
    """Multi-process vectorized TempleRunSimEnv for parallel CPU PPO rollouts."""

    def __init__(
        self,
        world: str,
        n_envs: int = 4,
        base_seed: int = 85000,
        max_steps: int = 4000,
        curriculum_max_start_dist: float = 5000.0,
        curriculum_deep_start_frac: float = 0.35,
        curriculum_dist_power: float = 1.5,
    ):
        self.n_envs = n_envs
        self.world = world.strip().upper()
        self.allow_approach = self.world == "B"
        ctx = mp.get_context("spawn")
        self._remotes, self._work_remotes = zip(*[ctx.Pipe() for _ in range(n_envs)], strict=True)
        self._procs = []
        for i, work_remote in enumerate(self._work_remotes):
            p = ctx.Process(
                target=_sim_worker_loop,
                args=(
                    work_remote,
                    self.world,
                    base_seed + i * 10007,
                    max_steps,
                    self.allow_approach,
                    curriculum_max_start_dist,
                    curriculum_deep_start_frac,
                    curriculum_dist_power,
                ),
                daemon=True,
            )
            p.start()
            work_remote.close()
            self._procs.append(p)
        self._closed = False

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        for remote in self._remotes:
            remote.send(("reset", None))
        obs_l, mask_l = [], []
        for remote in self._remotes:
            obs, mask, _ = remote.recv()
            obs_l.append(obs)
            mask_l.append(mask)
        return np.stack(obs_l), np.stack(mask_l)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray | None], list[float]]:
        for remote, act in zip(self._remotes, actions, strict=True):
            remote.send(("step", int(act)))
        obs_l, mask_l, rew_l, term_l, trunc_l, term_obs_l, ep_dists = [], [], [], [], [], [], []
        for remote in self._remotes:
            obs, mask, rew, term, trunc, term_obs, ep_d = remote.recv()
            obs_l.append(obs)
            mask_l.append(mask)
            rew_l.append(rew)
            term_l.append(term)
            trunc_l.append(trunc)
            term_obs_l.append(term_obs)
            if term or trunc:
                ep_dists.append(ep_d)
        return (
            np.stack(obs_l),
            np.stack(mask_l),
            np.asarray(rew_l, dtype=np.float32),
            np.asarray(term_l, dtype=bool),
            np.asarray(trunc_l, dtype=bool),
            term_obs_l,
            ep_dists,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for remote in self._remotes:
            try:
                remote.send(("close", None))
                remote.close()
            except (BrokenPipeError, EOFError, OSError):
                continue
        for p in self._procs:
            p.join(timeout=2.0)


class RunningReturnScaler:
    """Normalizes rewards using running std of discounted returns without zero-shifting."""

    def __init__(self, n_envs: int, gamma: float = 0.99, clip_val: float = 10.0, eps: float = 1e-8):
        self.gamma = gamma
        self.clip_val = clip_val
        self.eps = eps
        self.ret = np.zeros(n_envs, dtype=np.float64)
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def scale(self, rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
        """Update discounted return variance estimate and return clipped scaled rewards."""
        self.ret = self.ret * self.gamma + rewards.astype(np.float64)
        batch_mean = float(np.mean(self.ret))
        batch_var = float(np.var(self.ret))
        batch_count = len(self.ret)

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta**2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

        self.ret[dones] = 0.0
        scaled = rewards / np.sqrt(self.var + self.eps)
        return np.clip(scaled, -self.clip_val, self.clip_val).astype(np.float32)


@dataclass
class PPOConfig:
    """Hyperparameters for Stage 7 Contrastive-PPO."""

    total_timesteps: int = 614_400
    n_envs: int = 4
    n_steps: int = 512
    minibatch_size: int = 256
    update_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.15
    ent_coef_start: float = 0.008
    ent_coef_end: float = 0.0015
    vf_coef: float = 0.5
    ortho_coef: float = 0.02
    max_grad_norm: float = 0.5
    target_kl: float = 0.025
    lr_start: float = 8.0e-5
    lr_end: float = 2.0e-5
    critic_warmup_updates: int = 6
    eval_interval_updates: int = 30
    val_eval_episodes: int = 16
    val_eval_steps: int = 6000
    max_ep_steps: int = 4000
    curriculum_max_start_dist: float = 5000.0
    curriculum_deep_start_frac: float = 0.35
    curriculum_dist_power: float = 1.5
    rl_train_seed: int = 85000
    rl_val_seed: int = 80000


def compute_gae_advantages(
    rewards: np.ndarray,
    values: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    bootstrap_values: np.ndarray,
    last_values: np.ndarray,
    last_terminated: np.ndarray,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE) with exact truncation bootstrapping."""
    n_steps, n_envs = rewards.shape
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = np.zeros(n_envs, dtype=np.float32)

    for t in reversed(range(n_steps)):
        next_vals = last_values if t == n_steps - 1 else values[t + 1]
        step_nonterminal = 1.0 - (terminated[t] | truncated[t]).astype(np.float32)
        trunc_only = truncated[t] & (~terminated[t])
        eff_rew = rewards[t] + np.where(trunc_only, gamma * bootstrap_values[t], 0.0)

        delta = eff_rew + gamma * next_vals * step_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * step_nonterminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


def _collect_rollout(
    vec_env: DummySimVecEnv | SubprocSimVecEnv,
    ac: ContrastiveActorCritic,
    scaler: RunningReturnScaler,
    obs: np.ndarray,
    mask: np.ndarray,
    n_steps: int,
    device: str = "cpu",
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Collect n_steps across n_envs into flat numpy rollout buffers."""
    n_envs = vec_env.n_envs
    obs_buf = np.zeros((n_steps, n_envs, obs.shape[-1]), dtype=np.float32)
    mask_buf = np.zeros((n_steps, n_envs, C.N_ACTIONS), dtype=bool)
    act_buf = np.zeros((n_steps, n_envs), dtype=np.int64)
    logp_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    rew_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    val_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    term_buf = np.zeros((n_steps, n_envs), dtype=bool)
    trunc_buf = np.zeros((n_steps, n_envs), dtype=bool)
    boot_buf = np.zeros((n_steps, n_envs), dtype=np.float32)

    completed_dists: list[float] = []
    cur_obs, cur_mask = obs, mask

    ac.eval()
    for t in range(n_steps):
        obs_buf[t] = cur_obs
        mask_buf[t] = cur_mask

        with torch.inference_mode():
            obs_t = torch.from_numpy(cur_obs).to(device)
            mask_t = torch.from_numpy(cur_mask).to(device)
            actions_t, logp_t, _, val_t, _ = ac.get_action_and_value(obs_t, mask_t)

        acts_np = actions_t.cpu().numpy()
        act_buf[t] = acts_np
        logp_buf[t] = logp_t.cpu().numpy()
        val_buf[t] = val_t.cpu().numpy()

        next_obs, next_mask, raw_rew, term, trunc, term_obs_list, ep_dists = vec_env.step(acts_np)
        completed_dists.extend(ep_dists)

        dones = term | trunc
        rew_buf[t] = scaler.scale(raw_rew, dones)
        term_buf[t] = term
        trunc_buf[t] = trunc

        # Value estimate of terminal_obs on time-limit truncated episodes
        trunc_indices = [i for i in range(n_envs) if trunc[i] and not term[i] and term_obs_list[i] is not None]
        if trunc_indices:
            trunc_obs_arr = np.stack([term_obs_list[i] for i in trunc_indices])  # type: ignore[arg-type]
            with torch.inference_mode():
                t_vals = ac.get_value(torch.from_numpy(trunc_obs_arr).to(device)).cpu().numpy()
            for idx, tv in zip(trunc_indices, t_vals, strict=True):
                boot_buf[t, idx] = float(tv)

        cur_obs, cur_mask = next_obs, next_mask

    with torch.inference_mode():
        last_values = ac.get_value(torch.from_numpy(cur_obs).to(device)).cpu().numpy()

    rollout = {
        "obs": obs_buf,
        "mask": mask_buf,
        "actions": act_buf,
        "log_probs": logp_buf,
        "rewards": rew_buf,
        "values": val_buf,
        "terminated": term_buf,
        "truncated": trunc_buf,
        "bootstrap_values": boot_buf,
        "last_values": last_values,
        "last_terminated": term_buf[-1],
    }
    return rollout, cur_obs, cur_mask, term_buf[-1], completed_dists


def train_contrastive_ppo(
    world: str,
    stage6_checkpoint: str | Path,
    output_inference_path: str | Path,
    cfg: PPOConfig | None = None,
    use_subproc: bool = True,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train Stage 7 Contrastive-PPO starting strictly from Stage 6 actor weights."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = cfg or PPOConfig()
    w = world.strip().upper()
    out_path = Path(output_inference_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    train_ckpt_dir = out_path.parent / "stage7_train"
    train_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize ContrastiveActorCritic from Stage 6
    ac, spec = ContrastiveActorCritic.from_actor_checkpoint(stage6_checkpoint, device="cpu")
    model_config = {
        "state_dim": spec["state_dim"],
        "num_actions": spec["num_actions"],
        "embedding_dim": spec["embedding_dim"],
        "state_hidden_dims": list(spec["state_hidden_dims"]),
        "action_hidden_dim": spec["action_hidden_dim"],
        "action_history_len": spec["action_history_len"],
        "allow_approach_turn": (w == "B"),
        "world": w,
        "stage": "stage7_contrastive_ppo",
    }

    # 2. Validation baseline on isolated 80k+ seeds (separate from 30k final benchmark!)
    val_seed_base = cfg.rl_val_seed + (2000 if w == "A" else 0)
    val_seeds = [val_seed_base + i * 17 for i in range(cfg.val_eval_episodes)]

    init_agent_path = train_ckpt_dir / f"world_{w.lower()}_init.pt"
    ac.save_inference_checkpoint(init_agent_path, model_config=model_config)
    init_eval = evaluate_policy_on_world(
        SystemOneAgent(init_agent_path, deterministic=True),
        world=w,
        seeds=val_seeds,
        max_steps=cfg.val_eval_steps,
    )
    if not out_path.exists() or Path(stage6_checkpoint).resolve() != out_path.resolve():
        ac.save_inference_checkpoint(
            out_path, model_config=model_config, extra_meta={"val_eval": init_eval, "update": 0}
        )
    best_mean = init_eval["mean_dist"]
    best_med = init_eval["median_dist"]

    if verbose:
        print(
            f"\n[Stage 7 World {w}] Init from {stage6_checkpoint} | Val ({len(val_seeds)} seeds): "
            f"mean={init_eval['mean_dist']:.1f}m med={init_eval['median_dist']:.1f}m max={init_eval['max_dist']:.1f}m"
        )

    # 3. Optimizers & Vectorized Environment
    critic_opt = Adam(ac.critic.parameters(), lr=1e-3, eps=1e-5)
    ppo_opt = Adam(
        [
            {"params": ac.actor.parameters(), "lr": cfg.lr_start},
            {"params": ac.critic.parameters(), "lr": max(cfg.lr_start * 2.0, 3e-4)},
        ],
        eps=1e-5,
    )
    ortho_loss_fn = ActionOrthogonalityLoss(target_similarity=0.25)

    train_seed_base = cfg.rl_train_seed + (5000 if w == "A" else 0)
    vec_env: DummySimVecEnv | SubprocSimVecEnv = (
        SubprocSimVecEnv(
            world=w,
            n_envs=cfg.n_envs,
            base_seed=train_seed_base,
            max_steps=cfg.max_ep_steps,
            curriculum_max_start_dist=cfg.curriculum_max_start_dist,
            curriculum_deep_start_frac=cfg.curriculum_deep_start_frac,
            curriculum_dist_power=cfg.curriculum_dist_power,
        )
        if use_subproc and cfg.n_envs > 1
        else DummySimVecEnv(
            world=w,
            n_envs=cfg.n_envs,
            base_seed=train_seed_base,
            max_steps=cfg.max_ep_steps,
            curriculum_max_start_dist=cfg.curriculum_max_start_dist,
            curriculum_deep_start_frac=cfg.curriculum_deep_start_frac,
            curriculum_dist_power=cfg.curriculum_dist_power,
        )
    )

    batch_size = cfg.n_envs * cfg.n_steps
    num_updates = max(1, cfg.total_timesteps // batch_size)
    scaler = RunningReturnScaler(n_envs=cfg.n_envs, gamma=cfg.gamma)
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    try:
        obs, mask = vec_env.reset()

        # Phase 1: Critic Warmup (calibrates V(z_s) before updating Stage 6 actor weights)
        for _w_idx in range(cfg.critic_warmup_updates):
            rollout, obs, mask, _, _ = _collect_rollout(vec_env, ac, scaler, obs, mask, cfg.n_steps)
            adv, ret = compute_gae_advantages(
                rollout["rewards"],
                rollout["values"],
                rollout["terminated"],
                rollout["truncated"],
                rollout["bootstrap_values"],
                rollout["last_values"],
                rollout["last_terminated"],
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
            )
            b_obs = torch.from_numpy(rollout["obs"].reshape(-1, obs.shape[-1]))
            b_ret = torch.from_numpy(ret.reshape(-1))
            ac.train()
            inds = np.arange(batch_size)
            for _ in range(3):
                np.random.shuffle(inds)
                for start in range(0, batch_size, cfg.minibatch_size):
                    mb = inds[start : start + cfg.minibatch_size]
                    with torch.no_grad():
                        z_s = ac.actor.state_encoder(b_obs[mb])
                    v_pred = ac.critic(z_s).squeeze(-1)
                    v_loss = 0.5 * F.mse_loss(v_pred, b_ret[mb])
                    critic_opt.zero_grad()
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), cfg.max_grad_norm)
                    critic_opt.step()

        # Phase 2: Contrastive-PPO Main Training Loop
        recent_dists: list[float] = []
        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1) / max(1, num_updates - 1)
            cur_lr_actor = cfg.lr_end + frac * (cfg.lr_start - cfg.lr_end)
            cur_ent = cfg.ent_coef_end + frac * (cfg.ent_coef_start - cfg.ent_coef_end)
            ppo_opt.param_groups[0]["lr"] = cur_lr_actor
            ppo_opt.param_groups[1]["lr"] = max(cur_lr_actor * 2.0, 1e-4)

            rollout, obs, mask, _, ep_dists = _collect_rollout(vec_env, ac, scaler, obs, mask, cfg.n_steps)
            recent_dists.extend(ep_dists)
            recent_dists = recent_dists[-100:]

            adv, ret = compute_gae_advantages(
                rollout["rewards"],
                rollout["values"],
                rollout["terminated"],
                rollout["truncated"],
                rollout["bootstrap_values"],
                rollout["last_values"],
                rollout["last_terminated"],
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
            )

            b_obs = torch.from_numpy(rollout["obs"].reshape(-1, obs.shape[-1]))
            b_mask = torch.from_numpy(rollout["mask"].reshape(-1, C.N_ACTIONS))
            b_act = torch.from_numpy(rollout["actions"].reshape(-1))
            b_logp = torch.from_numpy(rollout["log_probs"].reshape(-1))
            b_adv = torch.from_numpy(adv.reshape(-1))
            b_ret = torch.from_numpy(ret.reshape(-1))
            b_val = torch.from_numpy(rollout["values"].reshape(-1))

            b_inds = np.arange(batch_size)
            ac.train()
            pg_losses, v_losses, entropies, kls = [], [], [], []
            stop_early = False

            for _epoch in range(cfg.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, cfg.minibatch_size):
                    mb = b_inds[start : start + cfg.minibatch_size]
                    _, new_logp, ent, new_val, actor_out = ac.get_action_and_value(
                        b_obs[mb], b_mask[mb], actions=b_act[mb]
                    )
                    log_ratio = new_logp - b_logp[mb]
                    ratio = log_ratio.exp()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    kls.append(approx_kl)

                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    # Clipped value loss
                    v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()

                    ortho_loss = ortho_loss_fn(actor_out["action_embeddings"])
                    loss = (
                        pg_loss
                        - cur_ent * ent.mean()
                        + cfg.vf_coef * v_loss
                        + cfg.ortho_coef * ortho_loss
                    )

                    ppo_opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ac.parameters(), cfg.max_grad_norm)
                    ppo_opt.step()

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(ent.mean().item()))

                if np.mean(kls) > cfg.target_kl:
                    stop_early = True
                    break

            timesteps = update * batch_size
            if verbose and (update % 10 == 0 or update == num_updates):
                elapsed = time.perf_counter() - t_start
                tr_mean = float(np.mean(recent_dists)) if recent_dists else 0.0
                print(
                    f"[World {w} U={update:4d}/{num_updates} | {timesteps:7d} steps | {elapsed:5.1f}s] "
                    f"train_d={tr_mean:6.1f}m | pg={np.mean(pg_losses):+.4f} vf={np.mean(v_losses):.3f} "
                    f"ent={np.mean(entropies):.3f} kl={np.mean(kls):.4f}{' (kl-stop)' if stop_early else ''} "
                    f"tau={float(ac.actor.temperature.item()):.3f}"
                )

            if update % cfg.eval_interval_updates == 0 or update == num_updates:
                cand_path = train_ckpt_dir / f"world_{w.lower()}_u{update}.pt"
                ac.save_inference_checkpoint(cand_path, model_config=model_config)
                ev = evaluate_policy_on_world(
                    SystemOneAgent(cand_path, deterministic=True),
                    world=w,
                    seeds=val_seeds,
                    max_steps=cfg.val_eval_steps,
                )
                improved = ev["mean_dist"] > best_mean or (
                    abs(ev["mean_dist"] - best_mean) < 25.0 and ev["median_dist"] > best_med
                )
                if improved:
                    best_mean = ev["mean_dist"]
                    best_med = ev["median_dist"]
                    ac.save_inference_checkpoint(
                        out_path,
                        model_config=model_config,
                        extra_meta={"val_eval": ev, "update": update, "timesteps": timesteps},
                    )
                torch.save(
                    {
                        "update": update,
                        "timesteps": timesteps,
                        "actor_critic_state_dict": ac.state_dict(),
                        "model_config": model_config,
                        "val_eval": ev,
                    },
                    train_ckpt_dir / f"world_{w.lower()}_latest.pt",
                )
                if verbose:
                    tag = "NEW BEST -> saved" if improved else "kept best"
                    print(
                        f"  >>> [Val @ {timesteps} steps] mean={ev['mean_dist']:.1f}m "
                        f"med={ev['median_dist']:.1f}m max={ev['max_dist']:.1f}m dt={ev['death_types']} "
                        f"({tag}: best={best_mean:.1f}m)"
                    )
                history.append({"update": update, "timesteps": timesteps, "eval": ev, "improved": improved})
    finally:
        vec_env.close()

    return {
        "world": w,
        "checkpoint": str(out_path),
        "init_eval": init_eval,
        "best_val_mean": best_mean,
        "best_val_median": best_med,
        "total_timesteps": num_updates * batch_size,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 7 Contrastive-PPO Optimization")
    parser.add_argument("--world", choices=["A", "B", "both"], default="both")
    parser.add_argument("--timesteps-a", type=int, default=409_600)
    parser.add_argument("--timesteps-b", type=int, default=614_400)
    parser.add_argument("--init-a", type=str, default="checkpoints/stage6_dagger_a.pt")
    parser.add_argument("--init-b", type=str, default="checkpoints/stage6_dagger_b.pt")
    parser.add_argument("--max-start-dist", type=float, default=5000.0)
    parser.add_argument("--deep-start-frac", type=float, default=0.35)
    parser.add_argument("--dist-power", type=float, default=1.5)
    parser.add_argument("--lr-start", type=float, default=8.0e-5)
    parser.add_argument("--lr-end", type=float, default=2.0e-5)
    parser.add_argument("--ent-start", type=float, default=0.008)
    parser.add_argument("--ent-end", type=float, default=0.0015)
    parser.add_argument("--train-seed", type=int, default=85000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--eval-interval", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    Path("results").mkdir(exist_ok=True)
    summary_path = Path("results/stage7_ppo_summary.json")
    summaries: dict[str, Any] = {}
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            summaries = json.load(f)
    worlds = ["B", "A"] if args.world == "both" else [args.world]

    for w in worlds:
        ts = args.timesteps_b if w == "B" else args.timesteps_a
        stage6_ckpt = Path(args.init_b if w == "B" else args.init_a)
        out_ckpt = Path("checkpoints") / f"stage7_world_{w.lower()}.pt"
        cfg = PPOConfig(
            total_timesteps=ts,
            n_envs=args.n_envs,
            n_steps=args.n_steps,
            eval_interval_updates=args.eval_interval,
            lr_start=args.lr_start,
            lr_end=args.lr_end,
            ent_coef_start=args.ent_start,
            ent_coef_end=args.ent_end,
            curriculum_max_start_dist=args.max_start_dist,
            curriculum_deep_start_frac=args.deep_start_frac,
            curriculum_dist_power=args.dist_power,
            rl_train_seed=args.train_seed,
        )
        summaries[f"world_{w.lower()}"] = train_contrastive_ppo(
            world=w,
            stage6_checkpoint=stage6_ckpt,
            output_inference_path=out_ckpt,
            cfg=cfg,
            use_subproc=True,
            seed=args.seed,
        )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nSaved Stage 7 training summary -> {summary_path}")


if __name__ == "__main__":
    main()
