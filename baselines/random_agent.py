"""Random baseline agents for TempleRun."""

from __future__ import annotations

import numpy as np
import templerun_rl.constants as C

from game.action_controller import ActionController


class RandomAgent:
    """Random agent with optional physical action masking."""

    def __init__(self, masked: bool = True, seed: int | None = None):
        self.masked = masked
        self.rng = np.random.default_rng(seed)
        self.controller = ActionController()

    def predict(self, obs: np.ndarray, info: dict | None = None) -> int:
        """Select an action randomly, respecting physical masks if configured."""
        if self.masked:
            return self.controller.sample_masked_action(obs, rng=self.rng)
        return int(self.rng.integers(0, C.N_ACTIONS))
