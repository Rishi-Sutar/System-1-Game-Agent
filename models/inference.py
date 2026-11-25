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

        # 1. Convert input observation to float tensor
        if isinstance(obs, np.ndarray):
            state_tensor = torch.from_numpy(obs).float()
        else:
            state_tensor = obs.float()

        if state_tensor.ndim == 1:
            state_tensor = state_tensor.unsqueeze(0)

        # 2. State Encoder forward pass
        z_s = self.model.state_encoder(state_tensor)  # (1, d)

        # 3. Retrieve or compute action embeddings
        z_a = self._cached_z_a if self._cached_z_a is not None else self.model.action_encoder()
        tau = self._cached_tau

        # 4. Compute cosine similarity & temperature scaling
        cosine_sim = torch.matmul(z_s, z_a.T)  # (1, num_actions)
        logits = cosine_sim / tau

        # 5. Action masking
        if action_mask is not None:
            if isinstance(action_mask, np.ndarray):
                mask_t = torch.from_numpy(action_mask).bool()
            else:
                mask_t = action_mask.bool()
            if mask_t.ndim == 1:
                mask_t = mask_t.unsqueeze(0)
            masked_logits = torch.where(mask_t, logits, self._neg_inf)
            valid_actions = [i for i, v in enumerate(mask_t[0].tolist()) if v]
        else:
            masked_logits = logits
            valid_actions = list(range(self.model.num_actions))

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
