"""Action Encoder for System 1 Dual-Encoder Decision Model.

Encodes discrete action IDs into normalized latent action embeddings in the same
metric space as the State Encoder.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ActionEncoder(nn.Module):
    """Encodes discrete actions into a normalized unit hypersphere.

    Architecture:
        Action ID (0..num_actions-1)
        -> Embedding(num_actions, lookup_dim)
        -> Linear(lookup_dim, hidden_dim) -> LayerNorm -> GELU
        -> Linear(hidden_dim, embedding_dim) -> L2 Normalization (unit sphere)

    Mathematical Formulation:
        z_a = g_phi(a) / ||g_phi(a)||_2
    """

    def __init__(
        self,
        num_actions: int = 7,
        lookup_dim: int = 16,
        hidden_dim: int = 32,
        embedding_dim: int = 32,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.lookup_dim = lookup_dim
        self.embedding_dim = embedding_dim

        # Categorical embedding table
        self.embedding = nn.Embedding(num_actions, lookup_dim)

        # Projection MLP to map lookup vector to final metric embedding dimension
        self.projection = nn.Sequential(
            nn.Linear(lookup_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize embedding table and linear weights orthogonally."""
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
        for m in self.projection.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain("relu"))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, actions: torch.Tensor | None = None) -> torch.Tensor:
        """Encode action IDs into normalized latent embeddings.

        Args:
            actions: Integer tensor of action IDs (batch_size,) or (batch_size, k).
                     If None, encodes the entire action vocabulary [0, 1, ..., num_actions-1].

        Returns:
            Normalized action embedding z_a where ||z_a||_2 == 1.0 for every action.
            Shape is (batch_size, embedding_dim) or (num_actions, embedding_dim) if actions is None.
        """
        if actions is None:
            # Encode entire action vocabulary
            actions = torch.arange(self.num_actions, device=self.embedding.weight.device)

        lookup = self.embedding(actions)
        raw_embedding = self.projection(lookup)
        normalized_embedding = F.normalize(raw_embedding, p=2, dim=-1, eps=1e-8)
        return normalized_embedding
