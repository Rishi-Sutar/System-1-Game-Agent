"""Closed-loop System 1 Neural Decision Agent for Temple Run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import templerun_rl.constants as C
import templerun_rl.obs as O
import torch

from game.action_controller import compute_action_mask
from models.contrastive_model import SystemOneContrastiveModel
from models.inference import DecisionOutput, SystemOneInferenceEngine


def infer_checkpoint_spec(ckpt: dict[str, Any]) -> dict[str, Any]:
    """Read model_config when available; otherwise infer architecture shapes from state_dict.

    Preserves exact compatibility for legacy 39-dim checkpoints (Stages 1-5) while enabling
    67-dim temporal+action-history checkpoints (Stages 6-7) and arbitrary hidden widths.
    """
    state_dict = ckpt["model_state_dict"]
    cfg = ckpt.get("model_config") or {}

    # Identify Linear layers in state_encoder.network sequentially (Linear has 2D weights; LayerNorm has 1D)
    linear_items: list[tuple[int, torch.Tensor]] = []
    prefix = ""
    for k, v in state_dict.items():
        if "state_encoder.network." in k and k.endswith(".weight") and v.ndim == 2:
            parts = k.split("state_encoder.network.")[1].split(".")
            idx = int(parts[0])
            linear_items.append((idx, v))
            if k.startswith("base_model."):
                prefix = "base_model."
    linear_items.sort(key=lambda pair: pair[0])

    if not linear_items:
        raise ValueError("Could not locate StateEncoder linear weights in checkpoint state_dict.")

    inferred_state_dim = int(linear_items[0][1].shape[1])
    inferred_hidden_dims = tuple(int(w.shape[0]) for _, w in linear_items[:-1])
    inferred_emb_dim = int(linear_items[-1][1].shape[0])
    act_emb_key = f"{prefix}action_encoder.embedding.weight"
    act_proj_key = f"{prefix}action_encoder.projection.0.weight"
    inferred_num_actions = int(state_dict[act_emb_key].shape[0])
    inferred_act_hidden = int(state_dict[act_proj_key].shape[0])
    has_residuals = any(k.startswith("head_strafe.") for k in state_dict)

    state_dim = int(cfg.get("state_dim", inferred_state_dim))
    num_actions = int(cfg.get("num_actions", inferred_num_actions))
    embedding_dim = int(cfg.get("embedding_dim", inferred_emb_dim))
    state_hidden_dims = tuple(int(x) for x in cfg.get("state_hidden_dims", inferred_hidden_dims))
    action_hidden_dim = int(cfg.get("action_hidden_dim", inferred_act_hidden))

    if "action_history_len" in cfg:
        action_history_len = int(cfg["action_history_len"])
    elif state_dim > O.OBS_LEN and (state_dim - O.OBS_LEN) % num_actions == 0:
        action_history_len = (state_dim - O.OBS_LEN) // num_actions
    else:
        action_history_len = 0

    allow_approach_turn = bool(cfg.get("allow_approach_turn", False))

    return {
        "state_dim": state_dim,
        "num_actions": num_actions,
        "embedding_dim": embedding_dim,
        "state_hidden_dims": state_hidden_dims,
        "action_hidden_dim": action_hidden_dim,
        "action_history_len": action_history_len,
        "allow_approach_turn": allow_approach_turn,
        "has_residuals": has_residuals,
    }


class SystemOneAgent:
    """System 1 Neural Decision Agent playing closed-loop Temple Run.

    Maintains a decoupled inference engine, supports both legacy 39-dimensional and
    temporal 67-dimensional checkpoints (39 state features + 4x7 action history),
    computes physical action masks on each frame, evaluates cosine similarities
    between state and action embeddings on CPU, and selects valid actions.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        deterministic: bool = True,
        device: str = "cpu",
        allow_approach_turn: bool | None = None,
    ):
        self.deterministic = deterministic
        self.device = device

        if checkpoint_path is None:
            # Prefer Stage 3 active feedback checkpoint until a new stage passes promotion gates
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

        # 1. Load checkpoint and resolve architecture metadata
        ckpt = torch.load(str(self.checkpoint_path), map_location=device)
        spec = infer_checkpoint_spec(ckpt)
        self.spec = spec
        self.state_dim: int = spec["state_dim"]
        self.action_history_len: int = spec["action_history_len"]
        self.allow_approach_turn: bool = (
            bool(allow_approach_turn) if allow_approach_turn is not None else spec["allow_approach_turn"]
        )

        # 2. Instantiate Model
        has_residuals = bool(spec.get("has_residuals")) or ckpt.get("model_type") in (
            "ModularResidualActorCritic",
            "ModularResidualInference",
        )
        if has_residuals:
            from models.residual_rl import ModularResidualActorCritic
            self.model, _ = ModularResidualActorCritic.from_champion_checkpoint(
                self.checkpoint_path, device=device
            )
            self.model.eval()
        else:
            self.model = SystemOneContrastiveModel(
                state_dim=spec["state_dim"],
                num_actions=spec["num_actions"],
                embedding_dim=spec["embedding_dim"],
                state_hidden_dims=spec["state_hidden_dims"],
                action_hidden_dim=spec["action_hidden_dim"],
            )
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.to(device)
            self.model.eval()

        # 3. Instantiate High-Speed Inference Engine
        self.engine = SystemOneInferenceEngine(
            model=self.model,
            cache_action_embeddings=True,
        )

        # 4. Internal state and action-history buffer (matches templerun_rl.obs.obs_with_history)
        self._action_history: list[int] = []
        self._obs_buf: np.ndarray = np.zeros(self.state_dim, dtype=np.float32)
        self.last_decision: DecisionOutput | None = None
        self.step_count: int = 0
        self.episode_latencies_ms: list[float] = []

    def reset(self):
        """Reset internal telemetry and action-history tracking for a new episode."""
        self._action_history.clear()
        self._obs_buf.fill(0.0)
        self.last_decision = None
        self.step_count = 0
        self.episode_latencies_ms.clear()

    def _prepare_obs(self, obs: np.ndarray, *, copy: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Prepare base 39-dim observation (for masking) and exact model input vector."""
        obs_arr = np.asarray(obs, dtype=np.float32)
        if obs_arr.ndim != 1:
            raise ValueError(f"Expected 1D observation array, got shape {obs_arr.shape}")

        if obs_arr.shape[0] == self.state_dim:
            return obs_arr[: O.OBS_LEN], obs_arr
        if (
            self.state_dim == O.OBS_LEN
            and self.action_history_len == 0
            and obs_arr.shape[0] > O.OBS_LEN
            and (obs_arr.shape[0] - O.OBS_LEN) % C.N_ACTIONS == 0
        ):
            base_obs = obs_arr[: O.OBS_LEN]
            return base_obs, base_obs
        if obs_arr.shape[0] == O.OBS_LEN and self.action_history_len > 0:
            expected_len = O.OBS_LEN + self.action_history_len * C.N_ACTIONS
            if expected_len != self.state_dim:
                raise ValueError(
                    f"Constructed obs length {expected_len} mismatches model state_dim {self.state_dim}"
                )
            self._obs_buf[: O.OBS_LEN] = obs_arr
            self._obs_buf[O.OBS_LEN :] = O.action_history_vec(
                self._action_history, self.action_history_len
            )
            return obs_arr, (self._obs_buf.copy() if copy else self._obs_buf)
        raise ValueError(
            f"Observation length {obs_arr.shape[0]} incompatible with model state_dim={self.state_dim} "
            f"(base OBS_LEN={O.OBS_LEN}, action_history_len={self.action_history_len})."
        )

    def predict(self, obs: np.ndarray, info: dict | None = None) -> int:
        """Select action via fast neural forward pass.

        Args:
            obs: Normalized observation vector (39-dim or matching model state_dim).
            info: Optional simulator info dict.

        Returns:
            Chosen action index (0 to 6).
        """
        base_obs, model_obs = self._prepare_obs(obs, copy=False)

        # 1. Compute dynamic physical action validity mask
        action_mask = compute_action_mask(base_obs, allow_approach_turn=self.allow_approach_turn)

        # 2. Query decoupled inference engine
        decision = self.engine.predict(model_obs, action_mask=action_mask)
        self.last_decision = decision
        self.step_count += 1
        self.episode_latencies_ms.append(decision.latency_ms)

        # 3. Select action: argmax or stochastic sampling
        if self.deterministic:
            chosen = decision.action
        else:
            probs = decision.probabilities
            probs = np.maximum(probs, 0.0)
            prob_sum = float(np.sum(probs))
            if prob_sum <= 0.0 or not np.isfinite(prob_sum):
                raise ValueError(f"Invalid probability sum {prob_sum} during stochastic selection.")
            probs = probs / prob_sum
            chosen = int(np.random.choice(C.N_ACTIONS, p=probs))

        # 4. Update FIFO action history (oldest-first, matching TempleRunSimEnv ordering)
        if self.action_history_len > 0:
            self._action_history.append(int(chosen))
            if len(self._action_history) > self.action_history_len:
                self._action_history = self._action_history[-self.action_history_len :]

        return chosen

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
