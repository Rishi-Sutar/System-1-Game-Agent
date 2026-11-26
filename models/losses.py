"""Contrastive Loss functions for System 1 Decision Learning.

Implements Multi-Positive InfoNCE loss and Hard Negative Margin ranking loss
engineered specifically for decision policies with multiple safe actions.
"""

from __future__ import annotations

import templerun_rl.constants as C
import torch
import torch.nn.functional as F
from torch import nn


class MultiPositiveInfoNCELoss(nn.Module):
    """Multi-Positive InfoNCE contrastive decision loss.

    Unlike standard single-label cross-entropy, this formulation allows multiple
    actions to be simultaneously recognized as correct/safe in state s_i.

    Formulation:
        L_i = - (1 / |P_i|) * sum_{p in P_i} [ logits[i, p] - LogSumExp_{v in V_i}(logits[i, v]) ]
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        masked_logits: torch.Tensor,
        positive_mask: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute multi-positive InfoNCE loss.

        Args:
            masked_logits: Float tensor of shape (batch_size, num_actions) after invalid action masking.
            positive_mask: Boolean/float tensor of shape (batch_size, num_actions) where 1 indicates positive action.
            valid_mask: Optional boolean/float tensor of shape (batch_size, num_actions) of valid actions.
                        If None, inferred from non-infinite values in masked_logits.

        Returns:
            Scalar mean contrastive loss over the batch.
        """
        # Ensure masks are boolean
        pos_mask = positive_mask.bool()
        if valid_mask is None:
            val_mask = masked_logits > -1e8
        else:
            val_mask = valid_mask.bool()

        # Denominator: LogSumExp over all physically valid actions
        # For numerical stability, mask invalid actions with -1e9 before logsumexp
        denom_logits = torch.where(val_mask, masked_logits, torch.tensor(-1e9, device=masked_logits.device))
        log_denom = torch.logsumexp(denom_logits, dim=-1, keepdim=True)  # (B, 1)

        # Numerator: log(exp(logits[i, p])) = logits[i, p]
        # Log-probability for every action: log P(a | s) = logits - logsumexp
        log_probs = masked_logits - log_denom

        # Filter for positive actions only
        pos_log_probs = torch.where(pos_mask, log_probs, torch.tensor(0.0, device=masked_logits.device))
        num_positives = torch.clamp(pos_mask.sum(dim=-1), min=1.0)  # (B,)

        # Per-sample loss: negative mean of log probabilities over positives
        per_sample_loss = -(pos_log_probs.sum(dim=-1) / num_positives)

        return per_sample_loss.mean()


class HardNegativeMarginLoss(nn.Module):
    """Ranking loss enforcing explicit margin between safe actions and catastrophic mistakes.

    Formulation:
        L_margin = (1 / (|P| * |H|)) * sum_{p in P} sum_{h in H} max(0, gamma - (logits_p - logits_h))
    """

    def __init__(self, margin: float = 0.5):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        logits: torch.Tensor,
        positive_mask: torch.Tensor,
        hard_negative_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute margin ranking loss against hard negative actions.

        Args:
            logits: Unmasked or temperature-scaled similarities of shape (batch_size, num_actions).
            positive_mask: Boolean/float tensor of positive actions (batch_size, num_actions).
            hard_negative_mask: Boolean/float tensor of fatal/hard negative actions (batch_size, num_actions).

        Returns:
            Scalar mean margin violation loss.
        """
        pos_mask = positive_mask.bool()
        hard_mask = hard_negative_mask.bool()
        batch_size, _num_actions = logits.shape

        losses = []
        for i in range(batch_size):
            p_indices = torch.where(pos_mask[i])[0]
            h_indices = torch.where(hard_mask[i])[0]

            if len(p_indices) == 0 or len(h_indices) == 0:
                continue

            p_logits = logits[i, p_indices].unsqueeze(1)  # (|P|, 1)
            h_logits = logits[i, h_indices].unsqueeze(0)  # (1, |H|)

            # Margin violation: gamma - (p_logits - h_logits)
            violations = F.relu(self.margin - (p_logits - h_logits))
            losses.append(violations.mean())

        if not losses:
            return (logits * 0.0).sum()

        return torch.stack(losses).mean()


class ActionOrthogonalityLoss(nn.Module):
    """Penalizes excessive cosine similarity between semantically incompatible action pairs.

    For example, TURN_LEFT and TURN_RIGHT should not share identical embeddings (as observed
    when T-junction multi-positives collapse their latent vectors).
    """

    def __init__(self, target_similarity: float = 0.20):
        super().__init__()
        self.target_similarity = target_similarity
        # Incompatible action pairs that should maintain angular separation:
        self.incompatible_pairs = [
            (int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)),
            (int(C.Action.JUMP), int(C.Action.SLIDE)),
            (int(C.Action.STRAFE_LEFT), int(C.Action.STRAFE_RIGHT)),
        ]

    def forward(self, action_embeddings: torch.Tensor) -> torch.Tensor:
        """Compute regularizer on action embeddings (num_actions, embedding_dim)."""
        losses = []
        for a1, a2 in self.incompatible_pairs:
            sim = torch.dot(action_embeddings[a1], action_embeddings[a2])
            violation = F.relu(sim - self.target_similarity)
            losses.append(violation.pow(2))

        if not losses:
            return (action_embeddings * 0.0).sum()

        return torch.stack(losses).mean()


class ContrastiveDecisionLoss(nn.Module):
    """Composite loss function combining Multi-Positive InfoNCE, Hard Negative Margin ranking,
    and optional Action Orthogonality Regularization."""

    def __init__(
        self,
        margin: float = 0.5,
        hard_negative_weight: float = 0.5,
        orthogonality_weight: float = 0.0,
        orthogonality_target: float = 0.20,
    ):
        super().__init__()
        self.infonce = MultiPositiveInfoNCELoss()
        self.margin_loss = HardNegativeMarginLoss(margin=margin)
        self.ortho_loss = ActionOrthogonalityLoss(target_similarity=orthogonality_target)
        self.hard_negative_weight = hard_negative_weight
        self.orthogonality_weight = orthogonality_weight

    def forward(
        self,
        model_output: dict[str, torch.Tensor],
        positive_mask: torch.Tensor,
        hard_negative_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total contrastive decision loss.

        Returns:
            total_loss: Autograd-ready scalar tensor.
            metrics: Dictionary of component loss values for monitoring.
        """
        masked_logits = model_output["masked_logits"]
        raw_logits = model_output["logits"]

        l_infonce = self.infonce(masked_logits, positive_mask, valid_mask=valid_mask)

        if hard_negative_mask is not None and self.hard_negative_weight > 0.0:
            l_margin = self.margin_loss(raw_logits, positive_mask, hard_negative_mask)
        else:
            l_margin = (raw_logits * 0.0).sum()

        total_loss = l_infonce + self.hard_negative_weight * l_margin

        l_ortho = (raw_logits * 0.0).sum()
        if self.orthogonality_weight > 0.0 and "action_embeddings" in model_output:
            action_embs = model_output["action_embeddings"]
            l_ortho = self.ortho_loss(action_embs)
            total_loss = total_loss + self.orthogonality_weight * l_ortho

        metrics = {
            "loss_total": float(total_loss.item()),
            "loss_infonce": float(l_infonce.item()),
            "loss_margin": float(l_margin.item()),
            "loss_ortho": float(l_ortho.item()),
        }

        return total_loss, metrics
