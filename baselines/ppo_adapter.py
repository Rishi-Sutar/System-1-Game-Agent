"""PPO Baseline Adapter wrapping the pretrained TempleRun runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import templerun_rl.constants as C
import templerun_rl.obs as O


class PPOAgent:
    """Adapter for pretrained Stable-Baselines3 PPO policy."""

    def __init__(self, model_path: str | Path | None = None, device: str = "cpu"):
        from stable_baselines3 import PPO

        if model_path is None:
            # Default to the shipped champion checkpoint
            model_path = Path(__file__).resolve().parent.parent / "TempleRun-RL" / "models" / "templerun_runner_v1.zip"
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"PPO checkpoint not found at: {self.model_path}")
        self.model = PPO.load(str(self.model_path), device=device)
        self.history = [int(C.Action.NOOP)] * 4

    def reset(self):
        """Reset internal action history buffer."""
        self.history = [int(C.Action.NOOP)] * 4

    def predict(self, obs: np.ndarray, info: dict | None = None) -> int:
        """Select action using the pretrained PPO model.

        If input obs has shape (39,), appends internal action history to match
        the 67-dimensional expected policy input.
        """
        if obs.shape[0] == O.OBS_LEN:
            hist_vec = O.action_history_vec(self.history, action_history_len=4)
            full_obs = np.concatenate([obs, hist_vec])
        elif obs.shape[0] == 67:
            full_obs = obs
        else:
            raise ValueError(f"Unexpected observation dimension: {obs.shape[0]}, expected 39 or 67")

        action, _ = self.model.predict(full_obs, deterministic=True)
        act_int = int(action)
        self.history.append(act_int)
        self.history.pop(0)
        return act_int
