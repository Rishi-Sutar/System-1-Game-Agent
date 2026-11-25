"""Action validation, masking, and dispatch controller for TempleRun."""

from __future__ import annotations

import numpy as np
import templerun_rl.constants as C


def compute_action_mask(obs: np.ndarray) -> np.ndarray:
    """Compute boolean validity mask for the 7 actions given observation vector.

    True indicates the action is physically valid in the current state; False indicates
    the action is physically impossible or immediately invalid.
    """
    mask = np.ones(C.N_ACTIONS, dtype=bool)

    # Observation features
    is_jumping = bool(obs[1] > 0.5)
    is_sliding = bool(obs[2] > 0.5)
    is_on_ground = bool(obs[3] > 0.5)
    can_tl = bool(obs[9] > 0.5)
    can_tr = bool(obs[10] > 0.5)
    is_turn = bool(obs[11] > 0.5)
    lane_norm = float(obs[28])

    # 1. JUMP precondition: must be grounded and not sliding
    if is_jumping or is_sliding or not is_on_ground:
        mask[int(C.Action.JUMP)] = False

    # 2. SLIDE precondition: must be grounded and not jumping
    if is_jumping or is_sliding or not is_on_ground:
        mask[int(C.Action.SLIDE)] = False

    # 3. TURN preconditions: must be at junction with corresponding branch available
    if not is_turn or not can_tl:
        mask[int(C.Action.TURN_LEFT)] = False
    if not is_turn or not can_tr:
        mask[int(C.Action.TURN_RIGHT)] = False

    # 4. STRAFE preconditions: prevent steering past outer physical wall limits
    # lane_norm 0.5 is center, ~0.06 is left wall, ~0.94 is right wall
    if lane_norm <= 0.08:
        mask[int(C.Action.STRAFE_LEFT)] = False
    if lane_norm >= 0.92:
        mask[int(C.Action.STRAFE_RIGHT)] = False

    # 5. NOOP is always physically valid
    mask[int(C.Action.NOOP)] = True

    return mask


class ActionController:
    """Manages action masking, safety validation, and random sampling."""

    def __init__(self):
        self.action_names = [a.name for a in C.Action if a.value < C.N_ACTIONS]

    def get_valid_actions(self, obs: np.ndarray) -> list[int]:
        """Return list of valid integer action indices."""
        mask = compute_action_mask(obs)
        return [i for i, valid in enumerate(mask) if valid]

    def sample_masked_action(self, obs: np.ndarray, rng: np.random.Generator | None = None) -> int:
        """Uniformly sample an action from the set of physically valid actions."""
        valid_actions = self.get_valid_actions(obs)
        if rng is None:
            return int(np.random.choice(valid_actions))
        return int(rng.choice(valid_actions))
