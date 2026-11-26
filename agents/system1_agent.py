"""Closed-loop System 1 Neural Decision Agent for Temple Run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import templerun_rl.constants as C
import torch

from game.action_controller import compute_action_mask
from models.contrastive_model import SystemOneContrastiveModel
from models.inference import DecisionOutput, SystemOneInferenceEngine


class SystemOneAgent:
    """System 1 Neural Decision Agent playing closed-loop Temple Run.

    Maintains a decoupled inference engine, computes physical action masks
    on each frame, evaluates cosine similarities between state and action
    embeddings in < 1.5 ms on CPU, and selects safe actions.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        deterministic: bool = True,
        device: str = "cpu",
    ):
        self.deterministic = deterministic
        self.device = device

        if checkpoint_path is None:
            # Prefer Stage 3 active feedback checkpoint when promoted, then Stage 2 / Stage 1
            default_stage3 = Path("checkpoints/stage3_feedback.pt")
            default_stage2 = Path("checkpoints/stage2_hard_neg.pt")
            default_stage1 = Path("checkpoints/stage1_best.pt")
            if default_stage3.exists():
                checkpoint_path = default_stage3
            elif default_stage2.exists():
                checkpoint_path = default_stage2
            elif default_stage1.exists():
                checkpoint_path = default_stage1
            else:
                raise FileNotFoundError(
                    "No trained checkpoint found in checkpoints/. Run training first."
                )

        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {self.checkpoint_path}")

        # 1. Load checkpoint
        ckpt = torch.load(str(self.checkpoint_path), map_location=device)
        state_dict = ckpt["model_state_dict"]
        emb_dim = state_dict["action_encoder.projection.3.weight"].shape[0]

        # 2. Instantiate Model
        self.model = SystemOneContrastiveModel(
            state_dim=39,
            num_actions=7,
            embedding_dim=emb_dim,
        )
        self.model.load_state_dict(state_dict)
        self.model.to(device)
        self.model.eval()

        # 3. Instantiate High-Speed Inference Engine
        self.engine = SystemOneInferenceEngine(
            model=self.model,
            cache_action_embeddings=True,
        )

        self.last_decision: DecisionOutput | None = None
        self.step_count: int = 0
        self.episode_latencies_ms: list[float] = []

    def reset(self):
        """Reset internal telemetry tracking for a new episode."""
        self.last_decision = None
        self.step_count = 0
        self.episode_latencies_ms.clear()

    def predict(self, obs: np.ndarray, info: dict | None = None) -> int:
        """Select action via fast neural forward pass.

        Args:
            obs: 39-dimensional normalized observation vector.
            info: Optional simulator info dict.

        Returns:
            Chosen action index (0 to 6).
        """
        # 1. Compute dynamic physical action validity mask
        action_mask = compute_action_mask(obs)

        # 2. Query decoupled inference engine
        decision = self.engine.predict(obs, action_mask=action_mask)
        self.last_decision = decision
        self.step_count += 1
        self.episode_latencies_ms.append(decision.latency_ms)

        # 3. Select action: argmax or stochastic sampling
        if self.deterministic:
            return decision.action
        else:
            probs = decision.probabilities
            # In case of floating point precision near zero
            probs = np.maximum(probs, 0.0)
            probs = probs / np.sum(probs)
            return int(np.random.choice(C.N_ACTIONS, p=probs))

    def get_telemetry(self) -> dict[str, Any]:
        """Return structured diagnostics from the most recent forward pass."""
        if self.last_decision is None:
            return {}

        return {
            "step": self.step_count,
            "action": self.last_decision.action,
            "action_name": self.last_decision.action_name,
            "probabilities": self.last_decision.probabilities.tolist(),
            "scores": self.last_decision.scores.tolist(),
            "confidence": self.last_decision.confidence,
            "latency_ms": self.last_decision.latency_ms,
            "valid_actions": self.last_decision.valid_actions,
            "mean_latency_ms": float(np.mean(self.episode_latencies_ms)) if self.episode_latencies_ms else 0.0,
        }

