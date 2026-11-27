"""Contrastive Actor-Critic wrapper for Stage 7 RL Optimization (Contrastive-PPO).

Preserves the from-scratch Contrastive Dual-Encoder actor (logits = z_s @ z_a.T / tau)
while attaching a training-only state-value critic V(z_s). Exports strictly actor-only
checkpoints for zero-overhead inference inside SystemOneAgent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from agents.system1_agent import infer_checkpoint_spec
from models.contrastive_model import SystemOneContrastiveModel


def _init_orthogonal(layer: nn.Linear, gain: float) -> nn.Linear:
    """Apply clean orthogonal weight initialization for PPO critic layers."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ContrastiveActorCritic(nn.Module):
    """Dual-Encoder Contrastive Policy paired with a training-only Critic V(z_s)."""

    def __init__(
        self,
        actor: SystemOneContrastiveModel,
        critic_hidden_dim: int = 128,
        detach_critic_state: bool = False,
    ):
        super().__init__()
        self.actor = actor
        self.detach_critic_state = detach_critic_state
        emb_dim = actor.embedding_dim

        self.critic = nn.Sequential(
            _init_orthogonal(nn.Linear(emb_dim, critic_hidden_dim), np.sqrt(2.0)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(critic_hidden_dim, critic_hidden_dim), np.sqrt(2.0)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(critic_hidden_dim, 1), 1.0),
        )

    def forward(
        self,
        states: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Compute actor contrastive outputs and scalar state values."""
        actor_out = self.actor(states, action_mask=action_mask)
        z_s = actor_out["state_embeddings"]
        critic_in = z_s.detach() if self.detach_critic_state else z_s
        values = self.critic(critic_in).squeeze(-1)
        return actor_out, values

    def get_value(self, states: torch.Tensor) -> torch.Tensor:
        """Estimate V(s) from the normalized contrastive state representation."""
        z_s = self.actor.state_encoder(states)
        critic_in = z_s.detach() if self.detach_critic_state else z_s
        return self.critic(critic_in).squeeze(-1)

    def get_action_and_value(
        self,
        states: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Sample/evaluate masked categorical actions alongside critic value and entropy."""
        actor_out, values = self.forward(states, action_mask=action_mask)
        masked_logits = actor_out["masked_logits"]
        dist = Categorical(logits=masked_logits)

        if actions is None:
            actions = torch.argmax(masked_logits, dim=-1) if deterministic else dist.sample()

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return actions, log_probs, entropy, values, actor_out

    def extract_actor_state_dict(self) -> dict[str, torch.Tensor]:
        """Return strictly actor-only weights (strips training-only critic parameters)."""
        return {k: v.detach().cpu().clone() for k, v in self.actor.state_dict().items()}

    def save_inference_checkpoint(
        self,
        path: str | Path,
        model_config: dict[str, Any],
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Save clean critic-free checkpoint compatible with SystemOneAgent."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_state_dict": self.extract_actor_state_dict(),
            "model_config": dict(model_config),
            "temperature": float(self.actor.temperature.item()),
        }
        if extra_meta:
            payload.update(extra_meta)
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def from_actor_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str = "cpu",
        detach_critic_state: bool = False,
    ) -> tuple[ContrastiveActorCritic, dict[str, Any]]:
        """Initialize ContrastiveActorCritic strictly from a saved Stage 6 actor checkpoint."""
        ckpt = torch.load(str(checkpoint_path), map_location=device)
        spec = infer_checkpoint_spec(ckpt)
        actor = SystemOneContrastiveModel(
            state_dim=spec["state_dim"],
            num_actions=spec["num_actions"],
            embedding_dim=spec["embedding_dim"],
            state_hidden_dims=spec["state_hidden_dims"],
            action_hidden_dim=spec["action_hidden_dim"],
        )
        actor.load_state_dict(ckpt["model_state_dict"])
        ac = cls(actor=actor, detach_critic_state=detach_critic_state).to(device)
        return ac, spec
