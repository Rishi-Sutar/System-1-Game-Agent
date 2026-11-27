"""Real-Game Reinforcement Learning Self-Improvement Engine.

Optimizes the Contrastive Dual-Encoder model directly on physical Android phone
trajectories using Contrastive-PPO with ActionOrthogonalityLoss regularization.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import templerun_rl.constants as C
import torch
import torch.nn.functional as F
from templerun_rl.env import TempleRunEnv

from game.action_controller import compute_action_mask
from models.contrastive_actor_critic import ContrastiveActorCritic
from models.losses import ActionOrthogonalityLoss
from models.real_game_buffer import RealGameRolloutBuffer


class RealGameRLTrainer:
    """Online RL self-improvement engine operating on live real-phone rollouts."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        env: Any,
        lr: float = 2e-5,
        buffer_size: int = 1024,
        n_epochs: int = 4,
        batch_size: int = 64,
        clip_range: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.003,
        ortho_coef: float = 0.02,
        save_dir: str | Path = "checkpoints/device_self_improvement",
        allow_approach_turn: bool = True,
        device: str = "cpu",
    ):
        self.env = env
        self.buffer_size = buffer_size
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.clip_range = clip_range
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.ortho_coef = ortho_coef
        self.allow_approach_turn = allow_approach_turn
        self.device = device

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # 1. Load actor-critic wrapper from System 1 contrastive dual-encoder checkpoint
        self.ac, self.spec = ContrastiveActorCritic.from_actor_checkpoint(checkpoint_path, device=device)
        self.optimizer = torch.optim.Adam(self.ac.parameters(), lr=lr)
        self.ortho_loss_fn = ActionOrthogonalityLoss(target_similarity=0.0)

        # 2. Transition buffer
        self.buffer = RealGameRolloutBuffer(
            buffer_size=buffer_size,
            state_dim=self.spec["state_dim"],
            num_actions=self.spec["num_actions"],
            device=device,
        )

        self.current_obs: np.ndarray | None = None
        self.rolling_distances: list[float] = []
        self.best_rolling_mean: float = 0.0

    def collect_rollout(self) -> dict[str, Any]:
        """Collect `buffer_size` real-game steps on physical phone or mock env."""
        self.buffer.reset()
        if self.current_obs is None:
            self.current_obs, _ = self.env.reset()

        ep_dists: list[float] = []
        ep_steps: list[int] = []
        cur_steps = 0
        cur_start_dist = 0.0

        for _ in range(self.buffer_size):
            obs_t = torch.as_tensor(self.current_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            mask_np = compute_action_mask(self.current_obs[:39], allow_approach_turn=self.allow_approach_turn)
            mask_t = torch.as_tensor(mask_np, dtype=torch.bool, device=self.device).unsqueeze(0)

            with torch.no_grad():
                act_t, log_prob_t, _, val_t, _ = self.ac.get_action_and_value(obs_t, mask_t)

            action = int(act_t.item())
            log_prob = float(log_prob_t.item())
            value = float(val_t.item())

            next_obs, reward, term, trunc, info = self.env.step(action)
            cur_steps += 1

            self.buffer.add(
                obs=self.current_obs,
                action=action,
                reward=float(reward),
                terminated=bool(term),
                truncated=bool(trunc),
                log_prob=log_prob,
                value=value,
                mask=mask_np,
            )

            if term or trunc or info.get("degraded", False):
                raw = info.get("raw_state", {})
                dist = float(raw.get("distance", cur_start_dist) or cur_start_dist)
                dist_gained = max(0.0, dist - cur_start_dist)
                ep_dists.append(dist_gained)
                ep_steps.append(cur_steps)
                self.rolling_distances.append(dist_gained)

                # Reset environment for fresh run
                self.current_obs, reset_info = self.env.reset()
                raw_init = reset_info.get("raw_state", {})
                cur_start_dist = float(raw_init.get("distance", 0.0) or 0.0)
                cur_steps = 0
            else:
                self.current_obs = next_obs

        # Bootstrap value for final state
        with torch.no_grad():
            last_obs_t = torch.as_tensor(self.current_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            last_val = float(self.ac.get_value(last_obs_t).item())

        self.buffer.compute_gae(last_val=last_val, last_terminated=False, last_truncated=False)

        return {
            "episodes_completed": len(ep_dists),
            "mean_dist": float(np.mean(ep_dists)) if ep_dists else 0.0,
            "max_dist": float(np.max(ep_dists)) if ep_dists else 0.0,
        }

    def train_epoch(self) -> dict[str, float]:
        """Execute PPO optimization epochs on collected real-game buffer."""
        pg_losses, vf_losses, ent_losses, ortho_losses = [], [], [], []

        for _ in range(self.n_epochs):
            for obs, actions, old_log_probs, advantages, returns, masks in self.buffer.get_batches(self.batch_size):
                _, log_probs, entropy, values, _ = self.ac.get_action_and_value(obs, action_mask=masks, actions=actions)

                # 1. Clipped Surrogate Policy Loss
                ratio = torch.exp(log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * advantages
                pg_loss = -torch.min(surr1, surr2).mean()

                # 2. Value Function Loss
                vf_loss = F.mse_loss(values, returns)

                # 3. Entropy Bonus
                ent_loss = -entropy.mean()

                # 4. Action Orthogonality Loss
                act_embs = self.ac.actor.action_encoder(torch.arange(self.spec["num_actions"], device=self.device))
                ortho_loss = self.ortho_loss_fn(act_embs)

                total_loss = pg_loss + self.vf_coef * vf_loss + self.ent_coef * ent_loss + self.ortho_coef * ortho_loss

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.ac.parameters(), max_norm=0.5)
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ent_losses.append(float(ent_loss.item()))
                ortho_losses.append(float(ortho_loss.item()))

        return {
            "pg_loss": float(np.mean(pg_losses)),
            "vf_loss": float(np.mean(vf_losses)),
            "ent_loss": float(np.mean(ent_losses)),
            "ortho_loss": float(np.mean(ortho_losses)),
        }

    def save_checkpoint(self, path: str | Path, note: str = "") -> Path:
        """Export clean inference-only System 1 checkpoint stripped of critic parameters."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.ac.save_inference_checkpoint(
            p,
            model_config=self.spec,
            extra_meta={
                "trained_on": "Real-Game Android Device RL",
                "rolling_mean_dist": float(np.mean(self.rolling_distances[-10:])) if self.rolling_distances else 0.0,
                "note": note,
            },
        )
        return p


def main():
    p = argparse.ArgumentParser(description="Real-Game RL Self-Improvement Loop for System 1.")
    p.add_argument("--checkpoint", default="checkpoints/stage7_world_b.pt", help="Initial checkpoint")
    p.add_argument("--updates", type=int, default=5, help="Number of self-improvement update iterations")
    p.add_argument("--rollout-steps", type=int, default=1024, help="Steps per rollout on phone")
    p.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    p.add_argument("--device-index", type=int, default=0, help="Device slot (9999/9998)")
    p.add_argument("--step-dt", type=float, default=0.1, help="Control interval")
    p.add_argument("--save-dir", default="checkpoints/device_self_improvement", help="Save directory")
    args = p.parse_args()

    print("=================================================================")
    print("    SYSTEM 1 — REAL-GAME RL SELF-IMPROVEMENT ENGINE")
    print("=================================================================")

    ports = C.device_ports(args.device_index)
    print(f"Connecting to live phone at 127.0.0.1:{ports['state_port']}...")

    env = TempleRunEnv(
        host="127.0.0.1",
        state_port=ports["state_port"],
        action_port=ports["action_port"],
        reward_mode="distance",
        step_dt=args.step_dt,
        frame_stack=1,
        action_history_len=4,
        turn_cooldown=3,
        auto_connect=True,
    )

    trainer = RealGameRLTrainer(
        checkpoint_path=args.checkpoint,
        env=env,
        lr=args.lr,
        buffer_size=args.rollout_steps,
        save_dir=args.save_dir,
    )

    try:
        for u in range(1, args.updates + 1):
            t0 = time.perf_counter()
            print(f"\n>>> [Update {u}/{args.updates}] Collecting {args.rollout_steps} steps on phone...")
            rollout_info = trainer.collect_rollout()
            print(f"    Rollout done ({rollout_info['episodes_completed']} runs | mean={rollout_info['mean_dist']:.1f}m)")

            loss_info = trainer.train_epoch()
            elapsed = time.perf_counter() - t0
            print(
                f"    Trained epoch in {elapsed:.1f}s | pg={loss_info['pg_loss']:+.4f} "
                f"vf={loss_info['vf_loss']:.4f} ent={loss_info['ent_loss']:.4f}"
            )

            # Export clean checkpoint
            latest_path = Path(args.save_dir) / "stage8_device_latest.pt"
            trainer.save_checkpoint(latest_path, note=f"Update {u}")
            print(f"    Saved clean inference checkpoint -> {latest_path}")

    finally:
        env.close()


if __name__ == "__main__":
    main()
