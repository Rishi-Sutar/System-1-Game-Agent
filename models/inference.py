"""Lightweight, game-independent Inference Engine for System 1 Decision Model."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import templerun_rl.constants as C
import torch
import torch.nn.functional as F

from models.contrastive_model import SystemOneContrastiveModel


@dataclass
class DecisionOutput:
    """Structured decision output from a single neural forward pass."""

    action: int
    action_name: str
    probabilities: np.ndarray
    scores: np.ndarray
    confidence: float
    latency_ms: float
    valid_actions: list[int]


class SystemOneInferenceEngine:
    """Lightweight inference runtime for CPU execution.

    Maintains decoupled execution from any game simulator or rendering framework.
    Pre-caches normalized action embeddings and temperature to maximize throughput.
    """

    def __init__(
        self,
        model: SystemOneContrastiveModel,
        cache_action_embeddings: bool = True,
    ):
        self.model = model
        self.model.eval()
        self.action_names = [C.Action(i).name for i in range(model.num_actions)]
        self.cache_action_embeddings = cache_action_embeddings
        self._cached_z_a: torch.Tensor | None = None
        self._cached_tau: torch.Tensor = self.model.temperature
        self._neg_inf = torch.tensor(-1e9, dtype=torch.float32)

        if cache_action_embeddings:
            self._update_action_cache()

    def _update_action_cache(self):
        """Pre-compute and cache action embeddings on unit hypersphere."""
        with torch.inference_mode():
            self._cached_z_a = self.model.action_encoder()  # (num_actions, d)
            self._cached_tau = self.model.temperature

    @torch.inference_mode()
    def predict(
        self,
        obs: np.ndarray | torch.Tensor,
        action_mask: np.ndarray | torch.Tensor | None = None,
        deterministic: bool = True,
    ) -> DecisionOutput:
        """Execute a single fast forward pass and return structured decision output.

        Args:
            obs: 39-dimensional state observation (numpy array or tensor).
            action_mask: Optional boolean array indicating physically valid actions.
            deterministic: If True, selects argmax action. If False, samples from distribution.

        Returns:
            DecisionOutput with chosen action, affinities, confidence, and latency.
        """
        t0 = time.perf_counter()

        # 1. Convert and validate input observation
        if isinstance(obs, np.ndarray):
            obs_arr = obs if obs.dtype == np.float32 else obs.astype(np.float32, copy=False)
            if obs_arr.ndim == 0 or obs_arr.shape[-1] != self.model.state_dim:
                raise ValueError(
                    f"Expected state observation dim {self.model.state_dim}, got shape {obs_arr.shape}"
                )
            if not np.isfinite(obs_arr).all():
                raise ValueError("Observation tensor contains NaN or Inf values.")
            state_tensor = torch.from_numpy(obs_arr)
        else:
            state_tensor = obs if obs.dtype == torch.float32 else obs.float()
            if state_tensor.ndim == 0 or state_tensor.shape[-1] != self.model.state_dim:
                raise ValueError(
                    f"Expected state observation dim {self.model.state_dim}, got shape {tuple(state_tensor.shape)}"
                )
            if not torch.isfinite(state_tensor).all():
                raise ValueError("Observation tensor contains NaN or Inf values.")

        if state_tensor.ndim == 1:
            state_tensor = state_tensor.unsqueeze(0)

        # 2. Validate action mask explicitly before forward computation
        if action_mask is not None:
            if isinstance(action_mask, np.ndarray):
                mask_arr = action_mask if action_mask.dtype == np.bool_ else action_mask.astype(np.bool_)
                if mask_arr.shape[-1] != self.model.num_actions:
                    raise ValueError(
                        f"Expected action_mask width {self.model.num_actions}, got {mask_arr.shape[-1]}"
                    )
                flat_mask = mask_arr.reshape(-1, self.model.num_actions)
                if not flat_mask.any(axis=-1).all():
                    raise ValueError(
                        "All actions in action_mask are False (no physically valid action available)."
                    )
                mask_t = torch.from_numpy(flat_mask)
                valid_actions = np.flatnonzero(flat_mask[0]).tolist()
            else:
                mask_t = action_mask if action_mask.dtype == torch.bool else action_mask.bool()
                if mask_t.ndim == 1:
                    mask_t = mask_t.unsqueeze(0)
                if mask_t.shape[-1] != self.model.num_actions:
                    raise ValueError(
                        f"Expected action_mask width {self.model.num_actions}, got {mask_t.shape[-1]}"
                    )
                if not mask_t.any(dim=-1).all():
                    raise ValueError(
                        "All actions in action_mask are False (no physically valid action available)."
                    )
                valid_actions = [i for i, v in enumerate(mask_t[0].tolist()) if v]
        else:
            mask_t = None
            valid_actions = list(range(self.model.num_actions))

        # 3. State Encoder forward pass
        z_s = self.model.state_encoder(state_tensor)  # (1, d)

        # 4. Retrieve or compute action embeddings
        z_a = self._cached_z_a if self._cached_z_a is not None else self.model.action_encoder()
        tau = self._cached_tau

        # 5. Compute cosine similarity & temperature scaling
        cosine_sim = torch.matmul(z_s, z_a.T)  # (1, num_actions)
        logits = cosine_sim / tau

        # 6. Action masking
        masked_logits = torch.where(mask_t, logits, self._neg_inf) if mask_t is not None else logits

        # 6. Softmax probabilities
        probabilities_t = F.softmax(masked_logits, dim=-1)[0]

        # 7. Action selection
        if deterministic:
            chosen_action = int(torch.argmax(probabilities_t).item())
        else:
            dist = torch.distributions.Categorical(probs=probabilities_t)
            chosen_action = int(dist.sample().item())

        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0

        return DecisionOutput(
            action=chosen_action,
            action_name=self.action_names[chosen_action],
            probabilities=probabilities_t.cpu().numpy(),
            scores=cosine_sim[0].cpu().numpy(),
            confidence=float(probabilities_t[chosen_action].item()),
            latency_ms=latency_ms,
            valid_actions=valid_actions,
        )
