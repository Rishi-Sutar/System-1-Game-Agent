"""State Encoder for System 1 Dual-Encoder Decision Model.

Encodes the 39-dimensional game observation into a normalized latent state embedding.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class StateEncoder(nn.Module):
    """Encodes continuous/discrete game state observations into a unit hypersphere.

    Architecture:
        Input (39-d) -> Linear(39, 128) -> LayerNorm -> GELU -> Dropout(p)
                     -> Linear(128, 64) -> LayerNorm -> GELU
                     -> Linear(64, d_emb) -> L2 Normalization (unit sphere)

    Mathematical Formulation:
        z_s = f_theta(s) / ||f_theta(s)||_2
    """

    def __init__(
        self,
        input_dim: int = 39,
        hidden_dims: tuple[int, ...] = (128, 64),
        embedding_dim: int = 32,
        dropout_p: float = 0.05,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.embedding_dim = embedding_dim

        layers: list[nn.Module] = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.GELU())
            if dropout_p > 0.0:
                layers.append(nn.Dropout(p=dropout_p))
            prev_dim = h_dim

        # Final projection to the embedding dimension
        layers.append(nn.Linear(prev_dim, embedding_dim))
        self.network = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        """Apply orthogonal initialization to linear projections for stable gradient flow."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain("relu"))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Encode state tensor into a normalized latent embedding.

        Args:
            state: Float tensor of shape (batch_size, input_dim) or (input_dim,).

        Returns:
            Normalized state embedding z_s of shape (batch_size, embedding_dim)
            where ||z_s||_2 == 1.0 for every sample.
        """
        # Ensure 2D tensor (batch_size, input_dim)
        if state.ndim == 1:
            state = state.unsqueeze(0)

        raw_embedding = self.network(state)
        # Project onto the unit hypersphere: z_s = h / ||h||_2
        normalized_embedding = F.normalize(raw_embedding, p=2, dim=-1, eps=1e-8)
        return normalized_embedding
