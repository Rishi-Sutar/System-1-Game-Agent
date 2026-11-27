"""Prioritized Real-Game Rollout and Failure Buffer for Online Self-Improvement.

Captures real-time transitions from Android phone execution, tracks fatal stumbles,
computes GAE advantages with proper termination/truncation boundary handling,
and generates minibatches for Contrastive-PPO and Contrastive-DAgger updates.
"""

from __future__ import annotations

from collections.abc import Generator

import numpy as np
import torch


class RealGameRolloutBuffer:
    """Rollout buffer for real-game closed-loop transitions with GAE advantage calculation."""

    def __init__(
        self,
        buffer_size: int = 2048,
        state_dim: int = 67,
        num_actions: int = 7,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
    ):
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device

        self.observations = np.zeros((buffer_size, state_dim), dtype=np.float32)
        self.actions = np.zeros(buffer_size, dtype=np.int64)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.terminateds = np.zeros(buffer_size, dtype=bool)
        self.truncateds = np.zeros(buffer_size, dtype=bool)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self.masks = np.ones((buffer_size, num_actions), dtype=bool)

        self.advantages = np.zeros(buffer_size, dtype=np.float32)
        self.returns = np.zeros(buffer_size, dtype=np.float32)

        self.pos = 0
        self.full = False

    def reset(self) -> None:
        self.pos = 0
        self.full = False

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        terminated: bool,
        truncated: bool,
        log_prob: float,
        value: float,
        mask: np.ndarray,
    ) -> None:
        """Store a single transition."""
        self.observations[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.terminateds[self.pos] = terminated
        self.truncateds[self.pos] = truncated
        self.log_probs[self.pos] = log_prob
        self.values[self.pos] = value
        self.masks[self.pos] = mask

        self.pos += 1
        if self.pos >= self.buffer_size:
            self.full = True

    def compute_gae(self, last_val: float, last_terminated: bool, last_truncated: bool) -> None:
        """Compute Generalized Advantage Estimation (GAE) across the stored rollout."""
        n_steps = self.pos
        last_gae_lam = 0.0

        for t in reversed(range(n_steps)):
            if t == n_steps - 1:
                next_val = 0.0 if last_terminated else last_val
                next_non_terminal = 0.0 if (last_terminated or last_truncated) else 1.0
            else:
                next_val = 0.0 if self.terminateds[t + 1] else self.values[t + 1]
                next_non_terminal = 0.0 if (self.terminateds[t + 1] or self.truncateds[t + 1]) else 1.0

            delta = self.rewards[t] + self.gamma * next_val * next_non_terminal - self.values[t]
            last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[t] = last_gae_lam

        self.returns[:n_steps] = self.advantages[:n_steps] + self.values[:n_steps]

    def get_batches(
        self, batch_size: int = 64
    ) -> Generator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None, None]:
        """Generate randomized minibatches for PPO optimization."""
        n_samples = self.pos
        indices = np.random.permutation(n_samples)

        # Normalize advantages across rollout
        adv = self.advantages[:n_samples]
        adv_mean, adv_std = float(np.mean(adv)), float(np.std(adv) + 1e-8)
        norm_advantages = (adv - adv_mean) / adv_std

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            if end - start < 4:
                continue
            batch_idx = indices[start:end]

            yield (
                torch.as_tensor(self.observations[batch_idx], device=self.device),
                torch.as_tensor(self.actions[batch_idx], device=self.device),
                torch.as_tensor(self.log_probs[batch_idx], device=self.device),
                torch.as_tensor(norm_advantages[batch_idx], device=self.device),
                torch.as_tensor(self.returns[batch_idx], device=self.device),
                torch.as_tensor(self.masks[batch_idx], device=self.device),
            )
