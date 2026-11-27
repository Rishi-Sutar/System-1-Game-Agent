"""System 1 Contrastive Dual-Encoder Decision Model.

Combines StateEncoder and ActionEncoder with temperature scaling,
invalid action masking, and normalized softmax decision probabilities.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from models.action_encoder import ActionEncoder
from models.state_encoder import StateEncoder


class SystemOneContrastiveModel(nn.Module):
    """Dual-Encoder System 1 Decision Model.

    Calculates compatibility energy between environmental states and candidate actions
    via temperature-scaled cosine similarity in a shared latent metric space.

    Formulation:
        z_s = StateEncoder(s)          # shape: (B, d)
        z_a = ActionEncoder(a)         # shape: (N_act, d)
        sim(s, a) = (z_s @ z_a.T) / tau
        P(a | s) = Softmax(Mask(sim(s, a)))
    """

    def __init__(
        self,
        state_dim: int = 39,
        num_actions: int = 7,
        embedding_dim: int = 32,
        state_hidden_dims: tuple[int, ...] = (128, 64),
        action_hidden_dim: int = 32,
        initial_temperature: float = 0.10,
        learnable_temperature: bool = True,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.embedding_dim = embedding_dim

        # Sub-modules
        self.state_encoder = StateEncoder(
            input_dim=state_dim,
            hidden_dims=state_hidden_dims,
            embedding_dim=embedding_dim,
        )
        self.action_encoder = ActionEncoder(
            num_actions=num_actions,
            lookup_dim=16,
            hidden_dim=action_hidden_dim,
            embedding_dim=embedding_dim,
        )

        # Temperature parameterization
        # Using log(tau) ensures tau remains strictly positive during optimization
        log_temp = torch.log(torch.tensor(float(initial_temperature)))
        if learnable_temperature:
            self.log_temperature = nn.Parameter(log_temp)
        else:
            self.register_buffer("log_temperature", log_temp)

    @property
    def temperature(self) -> torch.Tensor:
        """Current temperature scale factor tau = exp(log_tau), clamped for numerical safety."""
        return torch.clamp(torch.exp(self.log_temperature), min=0.01, max=1.0)

    def forward(
        self,
        states: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute state-action similarities and masked action probabilities.

        Args:
            states: Tensor of shape (batch_size, state_dim) or (state_dim,).
            action_mask: Optional boolean or float tensor of shape (batch_size, num_actions)
                         where True/1 indicates a physically valid action and False/0 invalid.

        Returns:
            Dictionary containing:
                "probabilities": Softmax distribution over actions (batch_size, num_actions)
                "logits": Temperature-scaled similarities before masking (batch_size, num_actions)
                "masked_logits": Temperature-scaled similarities after masking (batch_size, num_actions)
                "state_embeddings": Normalized state embeddings z_s (batch_size, embedding_dim)
                "action_embeddings": Normalized action embeddings z_a (num_actions, embedding_dim)
                "temperature": Current scalar temperature
        """
        if states.ndim == 1:
            states = states.unsqueeze(0)
        if states.shape[-1] != self.state_dim:
            raise ValueError(f"Expected state feature dim {self.state_dim}, got {states.shape[-1]}")

        # 1. Forward through dual encoders
        z_s = self.state_encoder(states)       # (B, d)
        z_a = self.action_encoder()            # (num_actions, d)

        # 2. Compute cosine similarity matrix: (B, d) @ (d, num_actions) -> (B, num_actions)
        # Since ||z_s|| == 1 and ||z_a|| == 1, dot product is exact cosine similarity in [-1, 1]
        cosine_sim = torch.matmul(z_s, z_a.T)

        # 3. Apply temperature scaling: logits = sim / tau
        tau = self.temperature
        logits = cosine_sim / tau

        # 4. Action masking (reject all-invalid masks explicitly so softmax never emits illegal actions)
        if action_mask is not None:
            if action_mask.ndim == 1:
                action_mask = action_mask.unsqueeze(0)
            # Ensure boolean mask
            bool_mask = action_mask.bool()
            if bool_mask.shape[-1] != self.num_actions:
                raise ValueError(f"Expected action_mask width {self.num_actions}, got {bool_mask.shape[-1]}")
            if not bool_mask.any(dim=-1).all():
                raise ValueError("action_mask contains at least one sample with no valid actions (all False).")
            # Replace invalid action logits with large negative value (-1e9)
            masked_logits = torch.where(
                bool_mask,
                logits,
                torch.tensor(-1e9, device=logits.device, dtype=logits.dtype),
            )
        else:
            masked_logits = logits

        # 5. Softmax to obtain probability distribution
        probabilities = F.softmax(masked_logits, dim=-1)

        return {
            "probabilities": probabilities,
            "logits": logits,
            "masked_logits": masked_logits,
            "state_embeddings": z_s,
            "action_embeddings": z_a,
            "temperature": tau,
        }
