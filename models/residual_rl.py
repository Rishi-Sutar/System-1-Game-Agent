"""Modular Decoupled Residual RL Architecture for System 1.

Preserves the proven frozen Dual-Encoder base model (Stage 7) while attaching
decoupled, action-specific residual policy heads:
  - Branch A (Lateral / Strafe): STRAFE_LEFT (0), STRAFE_RIGHT (1), NOOP (6)
  - Branch B (Vertical / Clear): JUMP (2), SLIDE (3)
  - Branch C (Cornering / Turns): TURN_LEFT (4), TURN_RIGHT (5)
  - State-Value Critic V(s): Single-head baseline for GAE advantage estimation.

All residual heads are zero-initialized at creation, ensuring exact identity
to the base model at step 0 (zero regression). Decoupled parameter groups enable
selective updates: if strafe operations improve, only Branch A's weights update.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import templerun_rl.constants as C
import torch
from torch import nn
from torch.distributions import Categorical

from agents.system1_agent import infer_checkpoint_spec
from models.contrastive_model import SystemOneContrastiveModel


def _init_orthogonal(layer: nn.Linear, gain: float) -> nn.Linear:
    """Initialize weights orthogonally with constant zero bias."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _init_zero(layer: nn.Linear) -> nn.Linear:
    """Initialize final projection layer strictly to zero for zero-regression."""
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class ModularResidualActorCritic(nn.Module):
    """Modular Residual Actor-Critic with decoupled action-group heads."""

    # Action Group Mapping (aligned with templerun_rl.constants.Action)
    STRAFE_ACTIONS = (int(C.Action.STRAFE_LEFT), int(C.Action.STRAFE_RIGHT), int(C.Action.NOOP))  # 0, 1, 6
    VERT_ACTIONS = (int(C.Action.JUMP), int(C.Action.SLIDE))                                      # 2, 3
    TURN_ACTIONS = (int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT))                            # 4, 5

    def __init__(
        self,
        base_model: SystemOneContrastiveModel,
        hidden_dim: int = 64,
        freeze_base: bool = True,
    ):
        super().__init__()
        self.base_model = base_model
        self.state_dim = base_model.state_dim
        self.num_actions = base_model.num_actions
        self.freeze_base = freeze_base

        if freeze_base:
            for p in self.base_model.parameters():
                p.requires_grad = False
            self.base_model.eval()

        in_dim = self.state_dim  # 67 dimensions

        # Branch A: Lateral / Strafe Head (3 outputs: STRAFE_L, STRAFE_R, NOOP)
        self.head_strafe = nn.Sequential(
            _init_orthogonal(nn.Linear(in_dim, 32), np.sqrt(2.0)),
            nn.GELU(),
            _init_zero(nn.Linear(32, 3)),
        )

        # Branch B: Vertical Clearance Head (2 outputs: JUMP, SLIDE)
        self.head_vert = nn.Sequential(
            _init_orthogonal(nn.Linear(in_dim, 24), np.sqrt(2.0)),
            nn.GELU(),
            _init_zero(nn.Linear(24, 2)),
        )

        # Branch C: Cornering / Turn Head (2 outputs: TURN_L, TURN_R)
        self.head_turn = nn.Sequential(
            _init_orthogonal(nn.Linear(in_dim, 24), np.sqrt(2.0)),
            nn.GELU(),
            _init_zero(nn.Linear(24, 2)),
        )

        # State-Value Critic V(s)
        critic_dim = 128
        self.critic = nn.Sequential(
            _init_orthogonal(nn.Linear(in_dim, critic_dim), np.sqrt(2.0)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(critic_dim, critic_dim // 2), np.sqrt(2.0)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(critic_dim // 2, 1), 1.0),
        )

        concat_order = list(self.STRAFE_ACTIONS) + list(self.VERT_ACTIONS) + list(self.TURN_ACTIONS)
        if sorted(concat_order) != list(range(self.num_actions)):
            raise ValueError(f"Action group mapping {concat_order} does not cover 0..{self.num_actions - 1}")
        gather_idx = [concat_order.index(a) for a in range(self.num_actions)]
        self.register_buffer(
            "_residual_gather_idx",
            torch.tensor(gather_idx, dtype=torch.long),
            persistent=False,
        )

        self._neg_inf = -1e9

    def train(self, mode: bool = True) -> ModularResidualActorCritic:
        """Keep frozen base_model in eval mode so StateEncoder Dropout stays inactive."""
        super().train(mode)
        if self.freeze_base:
            self.base_model.eval()
        return self

    def get_parameter_groups(self, lr: float = 3e-4, weight_decay: float = 1e-4) -> list[dict[str, Any]]:
        """Return decoupled named parameter groups for selective gradient updates."""
        return [
            {"name": "strafe", "params": list(self.head_strafe.parameters()), "lr": lr, "weight_decay": weight_decay},
            {"name": "vert", "params": list(self.head_vert.parameters()), "lr": lr, "weight_decay": weight_decay},
            {"name": "turn", "params": list(self.head_turn.parameters()), "lr": lr, "weight_decay": weight_decay},
            {"name": "critic", "params": list(self.critic.parameters()), "lr": lr, "weight_decay": weight_decay},
        ]

    def forward_residuals(self, states: torch.Tensor) -> torch.Tensor:
        """Compute 7-dimensional residual logit deltas aligned with C.Action indices."""
        if states.ndim == 1:
            states = states.unsqueeze(0)
        res_strafe = self.head_strafe(states)  # (B, 3) -> [STRAFE_LEFT(0), STRAFE_RIGHT(1), NOOP(6)]
        res_vert = self.head_vert(states)      # (B, 2) -> [JUMP(2), SLIDE(3)]
        res_turn = self.head_turn(states)      # (B, 2) -> [TURN_LEFT(4), TURN_RIGHT(5)]
        packed = torch.cat([res_strafe, res_vert, res_turn], dim=-1)
        return packed.index_select(-1, self._residual_gather_idx)  # (B, 7)

    def export_fused_residual_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse the three 2-layer GELU residual heads into an exact block-linear pair."""
        w1 = torch.cat(
            [self.head_strafe[0].weight, self.head_vert[0].weight, self.head_turn[0].weight],
            dim=0,
        ).detach()
        b1 = torch.cat(
            [self.head_strafe[0].bias, self.head_vert[0].bias, self.head_turn[0].bias],
            dim=0,
        ).detach()

        h_strafe = self.head_strafe[0].out_features
        h_vert = self.head_vert[0].out_features
        h_turn = self.head_turn[0].out_features
        total_h = h_strafe + h_vert + h_turn

        w2 = torch.zeros((self.num_actions, total_h), dtype=w1.dtype, device=w1.device)
        b2 = torch.zeros(self.num_actions, dtype=b1.dtype, device=b1.device)

        s_idx = list(self.STRAFE_ACTIONS)
        v_idx = list(self.VERT_ACTIONS)
        t_idx = list(self.TURN_ACTIONS)

        w2[s_idx, :h_strafe] = self.head_strafe[2].weight.detach()
        b2[s_idx] = self.head_strafe[2].bias.detach()
        w2[v_idx, h_strafe : h_strafe + h_vert] = self.head_vert[2].weight.detach()
        b2[v_idx] = self.head_vert[2].bias.detach()
        w2[t_idx, h_strafe + h_vert :] = self.head_turn[2].weight.detach()
        b2[t_idx] = self.head_turn[2].bias.detach()
        return w1, b1, w2, b2

    def forward(
        self,
        states: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Compute composite logits and state-value V(s)."""
        base_out = self.base_model(states, action_mask=None)
        base_logits = base_out["logits"]  # (B, 7)

        delta_logits = self.forward_residuals(states)  # (B, 7)
        composite_logits = base_logits + delta_logits  # (B, 7)

        if action_mask is not None:
            if action_mask.shape != composite_logits.shape:
                raise ValueError(
                    f"Action mask shape {action_mask.shape} mismatches logits {composite_logits.shape}"
                )
            masked_logits = torch.where(
                action_mask,
                composite_logits,
                torch.tensor(self._neg_inf, device=composite_logits.device, dtype=composite_logits.dtype),
            )
        else:
            masked_logits = composite_logits

        probs = torch.softmax(masked_logits, dim=-1)
        values = self.critic(states).squeeze(-1)

        out = {
            "masked_logits": masked_logits,
            "composite_logits": composite_logits,
            "base_logits": base_logits,
            "residual_logits": delta_logits,
            "probabilities": probs,
            "state_embeddings": base_out.get("state_embeddings"),
        }
        return out, values

    def get_value(self, states: torch.Tensor) -> torch.Tensor:
        """Estimate state value V(s)."""
        return self.critic(states).squeeze(-1)

    def get_action_and_value(
        self,
        states: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Sample/evaluate masked actions alongside critic value and entropy."""
        actor_out, values = self.forward(states, action_mask=action_mask)
        masked_logits = actor_out["masked_logits"]
        dist = Categorical(logits=masked_logits)

        if actions is None:
            actions = torch.argmax(masked_logits, dim=-1) if deterministic else dist.sample()

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return actions, log_probs, entropy, values, actor_out

    def extract_modular_state_dict(self) -> dict[str, torch.Tensor]:
        """Return state dict including base model and residual heads."""
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    def extract_inference_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract lightweight inference weights (base model + residual heads, no critic)."""
        res_dict = {}
        for k, v in self.state_dict().items():
            if not k.startswith("critic."):
                res_dict[k] = v.detach().cpu().clone()
        return res_dict

    def save_checkpoint(
        self,
        path: str | Path,
        model_config: dict[str, Any],
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Save full modular training checkpoint."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_type": "ModularResidualActorCritic",
            "model_state_dict": self.extract_modular_state_dict(),
            "model_config": dict(model_config),
            "temperature": float(self.base_model.temperature.item()),
        }
        if extra_meta:
            payload.update(extra_meta)
        torch.save(payload, out_path)
        return out_path

    def save_inference_checkpoint(
        self,
        path: str | Path,
        model_config: dict[str, Any],
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Save clean critic-free inference checkpoint for SystemOneAgent (< 0.40 ms)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_type": "ModularResidualInference",
            "model_state_dict": self.extract_inference_state_dict(),
            "model_config": dict(model_config),
            "temperature": float(self.base_model.temperature.item()),
        }
        if extra_meta:
            payload.update(extra_meta)
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def from_champion_checkpoint(
        cls,
        champion_path: str | Path,
        hidden_dim: int = 64,
        device: str = "cpu",
        freeze_base: bool = True,
    ) -> tuple[ModularResidualActorCritic, dict[str, Any]]:
        """Instantiate ModularResidualActorCritic initialized from a base Champion checkpoint.

        If the champion already has residual weights, loads them; otherwise initializes
        decoupled zero-residual heads over the base model.
        """
        ckpt = torch.load(str(champion_path), map_location=device, weights_only=False)
        spec = infer_checkpoint_spec(ckpt)
        base = SystemOneContrastiveModel(
            state_dim=spec["state_dim"],
            num_actions=spec["num_actions"],
            embedding_dim=spec["embedding_dim"],
            state_hidden_dims=spec["state_hidden_dims"],
            action_hidden_dim=spec["action_hidden_dim"],
        )

        state_dict = ckpt["model_state_dict"]
        model_type = ckpt.get("model_type", "ContrastiveDualEncoder")

        if model_type in ("ModularResidualActorCritic", "ModularResidualInference"):
            # Load full modular model
            base_dict = {k[len("base_model."):]: v for k, v in state_dict.items() if k.startswith("base_model.")}
            base.load_state_dict(base_dict)
            base.eval()
            model = cls(base_model=base, hidden_dim=hidden_dim, freeze_base=freeze_base)
            model.load_state_dict(state_dict, strict=False)
        else:
            # Base champion checkpoint (Stage 7 / Stage 6)
            base.load_state_dict(state_dict)
            base.eval()
            model = cls(base_model=base, hidden_dim=hidden_dim, freeze_base=freeze_base)

        model.to(device)
        model.eval()
        return model, spec
