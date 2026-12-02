"""Selective Maneuver-Gated Online RL Trainer.

Optimizes ModularResidualActorCritic using PPO and GAE, with selective gradient
updates: gradients are masked per action branch so weights are updated ONLY
for maneuvers that demonstrate confirmed positive advantage and reward gain
(e.g., updating strafe weights on ridges while keeping turns and jumps locked).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import templerun_rl.constants as C
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.optim import AdamW

from models.residual_rl import ModularResidualActorCritic


@dataclass
class Transition:
    """Single-step transition record."""
    state: np.ndarray
    action: int
    reward: float
    value: float
    log_prob: float
    done: bool
    action_mask: np.ndarray
    maneuver_tag: str  # "strafe", "vert", "turn"
    lane_error: float = 0.0
    terminated: bool = False
    is_ridge: bool = False


class ManeuverContextClassifier:
    """Classifies which maneuver context is active from the 67-dim observation."""

    @staticmethod
    def classify(obs: np.ndarray) -> tuple[str, float]:
        """Return maneuver group ('strafe', 'vert', 'turn') and lane error to target."""
        # 39-dim prefix features
        is_jumping = float(obs[1]) > 0.5
        is_sliding = float(obs[2]) > 0.5
        is_turn = float(obs[11]) > 0.5
        next_is_turn = float(obs[12]) > 0.5
        next_jump = float(obs[15]) > 0.5
        next_slide = float(obs[16]) > 0.5
        next_wide_gap = float(obs[17]) > 0.5

        lane_norm = float(obs[28])
        narrow_norm = float(obs[29])
        next2_narrow_norm = float(obs[34])

        # Active narrow ridge / bridge detection (matches long_run_generator.py threshold)
        is_on_ridge = (0.10 <= narrow_norm <= 0.90) and (abs(narrow_norm - 0.5) > 0.05)
        is_approaching_ridge = (0.10 <= next2_narrow_norm <= 0.90) and (abs(next2_narrow_norm - 0.5) > 0.05)

        target_lane = narrow_norm if is_on_ridge else (next2_narrow_norm if is_approaching_ridge else 0.50)
        lane_error = abs(lane_norm - target_lane)

        if is_turn or next_is_turn:
            return "turn", lane_error
        if is_jumping or is_sliding or next_jump or next_slide or next_wide_gap:
            return "vert", lane_error
        # On narrow ridges or track centering:
        return "strafe", lane_error


class SelectiveOnlineRLTrainer:
    """PPO-based Online Trainer that selectively updates improved maneuver branches."""

    def __init__(
        self,
        model: ModularResidualActorCritic,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        min_advantage_threshold: float = 0.0,
        critic_warmup_episodes: int = 0,
        update_every_episodes: int = 1,
        min_batch_steps: int = 0,
        ema_alpha: float = 0.2,
        enable_maneuver_ema_gating: bool = True,
        device: str = "cpu",
    ):
        self.model = model
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.min_advantage_threshold = min_advantage_threshold
        self.critic_warmup_episodes = max(0, int(critic_warmup_episodes))
        self.update_every_episodes = max(1, int(update_every_episodes))
        self.min_batch_steps = max(0, int(min_batch_steps))
        self.ema_alpha = float(ema_alpha)
        self.enable_maneuver_ema_gating = bool(enable_maneuver_ema_gating)
        self.device = device

        self.param_groups = self.model.get_parameter_groups(lr=self.lr, weight_decay=self.weight_decay)
        self.optimizer = AdamW(self.param_groups)

        self.buffer: list[Transition] = []
        self._pending_episodes: list[list[Transition]] = []
        self._episodes_seen: int = 0
        self.maneuver_ema: dict[str, float | None] = {"strafe": None, "vert": None, "turn": None}
        self.classifier = ManeuverContextClassifier()

    def reset_buffer(self) -> None:
        """Clear active episode experience buffer."""
        self.buffer.clear()

    def reset_model(self, new_model: ModularResidualActorCritic) -> None:
        """Bind a new challenger model and rebuild optimizer and episodic state."""
        self.model = new_model
        self.model.eval()
        self.param_groups = self.model.get_parameter_groups(lr=self.lr, weight_decay=self.weight_decay)
        self.optimizer = AdamW(self.param_groups)
        self.reset_buffer()
        self._pending_episodes.clear()
        self._episodes_seen = 0
        self.maneuver_ema = {"strafe": None, "vert": None, "turn": None}

    def compute_dense_reward(
        self,
        obs: np.ndarray,
        action: int,
        raw_reward: float,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any] | None = None,
    ) -> tuple[float, str, float]:
        """Compute composite reward shaping distance, ridge centering, and safety."""
        tag, lane_error = self.classifier.classify(obs)
        r = float(raw_reward)  # Base distance progress delta

        is_dead = bool(terminated and not truncated)
        narrow_norm = float(obs[29])
        on_ridge = (0.10 <= narrow_norm <= 0.90) and (abs(narrow_norm - 0.5) > 0.05)

        # 1. Ridge Centering and Lateral Stability
        if on_ridge:
            if lane_error < 0.04:
                r += 0.25  # Precision centering bonus
            else:
                r -= 0.50 * (lane_error / 0.10) ** 2  # Quadratic drift penalty

        # 2. Death Penalties by Cause
        if is_dead:
            if on_ridge or (lane_error > 0.20 and tag == "strafe"):
                r -= 15.0  # Fatal ridge fall penalty
            elif tag == "turn":
                r -= 10.0  # Missed turn penalty
            else:
                r -= 10.0  # Obstacle collision penalty

        # 3. Action Efficiency
        if action in (int(C.Action.STRAFE_LEFT), int(C.Action.STRAFE_RIGHT)):
            r -= 0.02  # Tiny cost to prevent unneeded lateral vibration

        return r, tag, lane_error

    def add_step(
        self,
        obs: np.ndarray,
        action: int,
        raw_reward: float,
        terminated: bool,
        truncated: bool,
        action_mask: np.ndarray,
        value: float,
        log_prob: float,
        info: dict[str, Any] | None = None,
    ) -> None:
        """Record step transition into active episode buffer with dense reward and maneuver tag."""
        shaped_rew, tag, lane_err = self.compute_dense_reward(
            obs, action, raw_reward, terminated, truncated, info
        )
        narrow_norm = float(obs[29])
        on_ridge = (0.10 <= narrow_norm <= 0.90) and (abs(narrow_norm - 0.5) > 0.05)
        self.buffer.append(
            Transition(
                state=obs.copy(),
                action=int(action),
                reward=shaped_rew,
                value=float(value),
                log_prob=float(log_prob),
                done=bool(terminated or truncated),
                action_mask=action_mask.copy(),
                maneuver_tag=tag,
                lane_error=lane_err,
                terminated=bool(terminated and not truncated),
                is_ridge=on_ridge,
            )
        )

    def compute_gae_for_transitions(
        self, transitions: list[Transition], last_val: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Generalized Advantage Estimation within a single episode boundary."""
        n = len(transitions)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(n)):
            is_terminal = transitions[t].done
            next_val = last_val if t == n - 1 else transitions[t + 1].value
            non_term = 0.0 if is_terminal else 1.0
            delta = transitions[t].reward + self.gamma * next_val * non_term - transitions[t].value
            last_gae = delta + self.gamma * self.gae_lambda * non_term * last_gae
            advantages[t] = last_gae

        returns = advantages + np.asarray([t.value for t in transitions], dtype=np.float32)
        return advantages, returns

    def compute_gae(self, last_val: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Compute Generalized Advantage Estimation across the active buffer."""
        return self.compute_gae_for_transitions(self.buffer, last_val=last_val)

    @staticmethod
    def _compute_maneuver_metrics(transitions: list[Transition]) -> dict[str, float | None]:
        """Compute maneuver-specific outcome scores in [0, 1] (higher is better)."""
        grouped: dict[str, list[Transition]] = {"strafe": [], "vert": [], "turn": []}
        for trans in transitions:
            if trans.maneuver_tag in grouped:
                grouped[trans.maneuver_tag].append(trans)

        metrics: dict[str, float | None] = {"strafe": None, "vert": None, "turn": None}

        if grouped["strafe"]:
            st_list = grouped["strafe"]
            centering = [max(0.0, 1.0 - t.lane_error / 0.25) for t in st_list]
            deaths = sum(1 for t in st_list if t.terminated)
            survival = 1.0 - (deaths / len(st_list))
            metrics["strafe"] = float(0.5 * float(np.mean(centering)) + 0.5 * survival)

        if grouped["vert"]:
            vt_list = grouped["vert"]
            deaths = sum(1 for t in vt_list if t.terminated)
            survival = 1.0 - (deaths / len(vt_list))
            stumbles = [1.0 if float(t.state[4]) > 0.5 else 0.0 for t in vt_list]
            stumble_free = 1.0 - float(np.mean(stumbles))
            metrics["vert"] = float(0.7 * survival + 0.3 * stumble_free)

        if grouped["turn"]:
            tn_list = grouped["turn"]
            deaths = sum(1 for t in tn_list if t.terminated)
            survival = 1.0 - (deaths / len(tn_list))
            metrics["turn"] = float(survival)

        return metrics

    def update(self, epochs: int = 3, batch_size: int = 64, force: bool = False) -> dict[str, Any]:
        """Execute selective PPO update across episode boundaries with critic warmup and EMA gating."""
        cur_len = len(self.buffer)
        if 0 < cur_len < 8:
            # Always discard short/broken episodes so stale frames never leak into future GAE traces.
            self.reset_buffer()
            if not self._pending_episodes or not force:
                return {"status": "skipped", "reason": "insufficient_data", "samples": cur_len}
        elif cur_len >= 8:
            ep_transitions = list(self.buffer)
            self.reset_buffer()
            self._pending_episodes.append(ep_transitions)
            self._episodes_seen += 1
        elif not self._pending_episodes:
            return {"status": "skipped", "reason": "insufficient_data", "samples": 0}

        in_critic_warmup = self._episodes_seen <= self.critic_warmup_episodes
        pending_steps = sum(len(ep) for ep in self._pending_episodes)
        pending_eps = len(self._pending_episodes)

        if not in_critic_warmup and not force:
            enough_eps = pending_eps >= self.update_every_episodes
            enough_steps = self.min_batch_steps > 0 and pending_steps >= self.min_batch_steps
            if not (enough_eps or enough_steps):
                return {
                    "status": "buffered",
                    "reason": "accumulating_episodes",
                    "pending_episodes": pending_eps,
                    "pending_steps": pending_steps,
                    "samples": pending_steps,
                }

        episodes_to_train = list(self._pending_episodes)
        self._pending_episodes.clear()

        # Compute GAE independently per episode boundary so rewards/values never leak across episodes.
        adv_parts: list[np.ndarray] = []
        ret_parts: list[np.ndarray] = []
        flat_transitions: list[Transition] = []
        for ep_trans in episodes_to_train:
            ep_adv, ep_ret = self.compute_gae_for_transitions(ep_trans, last_val=0.0)
            adv_parts.append(ep_adv)
            ret_parts.append(ep_ret)
            flat_transitions.extend(ep_trans)

        advantages = np.concatenate(adv_parts)
        returns = np.concatenate(ret_parts)

        # Normalize advantages
        adv_mean = float(np.mean(advantages))
        adv_std = float(np.std(advantages)) + 1e-8
        norm_advantages = (advantages - adv_mean) / adv_std

        # Maneuver-Group Advantage Attribution (unnormalized advantages)
        maneuver_advs: dict[str, list[float]] = {"strafe": [], "vert": [], "turn": []}
        for t, trans in enumerate(flat_transitions):
            tag = trans.maneuver_tag
            if tag in maneuver_advs:
                maneuver_advs[tag].append(float(advantages[t]))

        mean_group_adv = {
            k: (float(np.mean(v)) if len(v) > 0 else -1e9)
            for k, v in maneuver_advs.items()
        }

        batch_metrics = self._compute_maneuver_metrics(flat_transitions)

        if in_critic_warmup:
            allow_updates = {
                "strafe": False,
                "vert": False,
                "turn": False,
                "critic": True,
            }
            ema_blocked = {"strafe": False, "vert": False, "turn": False}
        else:
            allow_updates = {"critic": True}
            ema_blocked = {}
            for branch in ("strafe", "vert", "turn"):
                has_samples = len(maneuver_advs[branch]) > 0
                adv_ok = has_samples and (mean_group_adv[branch] >= self.min_advantage_threshold)
                metric = batch_metrics[branch]
                baseline = self.maneuver_ema[branch]
                metric_ok = (metric is not None) and (
                    (not self.enable_maneuver_ema_gating)
                    or (baseline is None)
                    or (metric + 1e-6 >= baseline)
                )
                allow_updates[branch] = bool(adv_ok and metric_ok)
                ema_blocked[branch] = bool(adv_ok and not metric_ok)

        # Snapshot actor branch weights prior to gradient steps for exact rollback
        branch_modules = {
            "strafe": self.model.head_strafe,
            "vert": self.model.head_vert,
            "turn": self.model.head_turn,
        }
        pre_snapshots = {
            name: {k: v.detach().clone() for k, v in mod.state_dict().items()}
            for name, mod in branch_modules.items()
        }

        # Convert buffers to tensors
        states_t = torch.from_numpy(np.asarray([t.state for t in flat_transitions], dtype=np.float32)).to(self.device)
        actions_t = torch.from_numpy(np.asarray([t.action for t in flat_transitions], dtype=np.int64)).to(self.device)
        old_logp_t = torch.from_numpy(np.asarray([t.log_prob for t in flat_transitions], dtype=np.float32)).to(self.device)
        masks_t = torch.from_numpy(np.asarray([t.action_mask for t in flat_transitions], dtype=np.bool_)).to(self.device)
        adv_t = torch.from_numpy(norm_advantages).to(self.device)
        ret_t = torch.from_numpy(returns).to(self.device)

        n_samples = len(flat_transitions)
        indices = np.arange(n_samples)

        total_loss = 0.0
        policy_loss_val = 0.0
        value_loss_val = 0.0
        entropy_val = 0.0
        n_updates = 0

        try:
            self.model.train()
            for _ in range(epochs):
                np.random.shuffle(indices)
                for start in range(0, n_samples, batch_size):
                    b_idx = indices[start : start + batch_size]
                    if len(b_idx) < 4:
                        continue

                    b_states = states_t[b_idx]
                    b_acts = actions_t[b_idx]
                    b_old_logp = old_logp_t[b_idx]
                    b_masks = masks_t[b_idx]
                    b_adv = adv_t[b_idx]
                    b_ret = ret_t[b_idx]

                    actor_out, values = self.model(b_states, action_mask=b_masks)
                    dist = Categorical(logits=actor_out["masked_logits"])
                    new_logp = dist.log_prob(b_acts)
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_logp - b_old_logp)
                    surr1 = ratio * b_adv
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * b_adv
                    policy_loss = -torch.min(surr1, surr2).mean()

                    value_loss = F.mse_loss(values, b_ret)
                    if in_critic_warmup:
                        loss = self.value_coef * value_loss
                    else:
                        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                    self.optimizer.zero_grad()
                    loss.backward()

                    # SELECTIVE GRADIENT MASKING:
                    for branch_name, mod in branch_modules.items():
                        if not allow_updates[branch_name]:
                            for p in mod.parameters():
                                if p.grad is not None:
                                    p.grad.zero_()

                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()

                    total_loss += float(loss.item())
                    policy_loss_val += float(policy_loss.item())
                    value_loss_val += float(value_loss.item())
                    entropy_val += float(entropy.item())
                    n_updates += 1
        finally:
            self.model.eval()

        # Exact rollback for any non-allowed / EMA-blocked / non-finite actor branch
        # (also prevents AdamW decoupled weight decay from drifting frozen heads)
        rolled_back: dict[str, bool] = {}
        for branch_name, mod in branch_modules.items():
            non_finite = any(not torch.isfinite(p).all() for p in mod.parameters())
            if (not allow_updates[branch_name]) or non_finite:
                mod.load_state_dict(pre_snapshots[branch_name])
                if non_finite:
                    allow_updates[branch_name] = False
                rolled_back[branch_name] = bool(ema_blocked.get(branch_name, False) or non_finite)
            else:
                rolled_back[branch_name] = False

        # Update running EMA baselines after evaluating this batch
        for branch_name in ("strafe", "vert", "turn"):
            metric = batch_metrics[branch_name]
            if metric is not None:
                prev = self.maneuver_ema[branch_name]
                self.maneuver_ema[branch_name] = (
                    metric if prev is None else (1.0 - self.ema_alpha) * prev + self.ema_alpha * metric
                )

        denom = max(1, n_updates)

        return {
            "status": "updated",
            "critic_warmup": in_critic_warmup,
            "episodes_batched": len(episodes_to_train),
            "samples": n_samples,
            "mean_loss": total_loss / denom,
            "policy_loss": policy_loss_val / denom,
            "value_loss": value_loss_val / denom,
            "entropy": entropy_val / denom,
            "group_advantages": mean_group_adv,
            "allowed_updates": allow_updates,
            "maneuver_metrics": batch_metrics,
            "maneuver_ema": dict(self.maneuver_ema),
            "rolled_back": rolled_back,
        }
