"""Rule-based heuristic baseline agent for TempleRun.

Demonstrates deterministic expert control by responding to observation cues:
- Turns at junctions when valid branches are detected.
- Jumps over low barriers, crevasses, and holes.
- Slides under high barriers, trees, and flame towers.
- Centers laterally in the track and steers onto narrow bridges.
"""

from __future__ import annotations

import numpy as np
import templerun_rl.constants as C


class RuleBasedAgent:
    """Heuristic decision policy based on immediate and lookahead observation cues."""

    def __init__(self, name: str = "RuleBasedExpert"):
        self.name = name

    def predict(self, obs: np.ndarray, info: dict | None = None) -> int:
        """Select an action given the 39-dimensional observation vector."""
        # Unpack observation features
        is_sliding = bool(obs[2] > 0.5)
        is_on_ground = bool(obs[3] > 0.5)

        must_jump = bool(obs[6] > 0.5)
        must_slide = bool(obs[7] > 0.5)
        can_tl = bool(obs[9] > 0.5)
        can_tr = bool(obs[10] > 0.5)
        is_turn = bool(obs[11] > 0.5)

        next_must_jump = bool(obs[15] > 0.5)
        next_must_slide = bool(obs[16] > 0.5)

        lane_norm = obs[28]  # 0.5 is center, ~0.06 is left wall, ~0.94 is right wall
        narrow_norm = obs[29]
        landing_hazard = obs[36]
        slide_landing_hazard = obs[37]

        # 1. Critical Priority: Handle Junction Turns
        if is_turn:
            if can_tl:
                return int(C.Action.TURN_LEFT)
            if can_tr:
                return int(C.Action.TURN_RIGHT)

        # 2. Critical Priority: Obstacle Avoidance when grounded
        if is_on_ground and not is_sliding:
            # Immediate or imminent slide hazard (must take precedence over jump)
            if must_slide or (next_must_slide and obs[27] > 0.5):
                return int(C.Action.SLIDE)

            # Jump hazard (only if landing doesn't drop into a fatal slide trap or hazard)
            if (must_jump or (next_must_jump and obs[27] > 0.4)) and slide_landing_hazard != 1.0 and landing_hazard != 1.0:
                return int(C.Action.JUMP)

        # 3. Narrow bridge steering alignment
        # narrow_target_lane is mapped into [0, 1] on same scale as lane
        if abs(narrow_norm - 0.5) > 0.05:  # narrow target is off-center
            if lane_norm < narrow_norm - 0.08:
                return int(C.Action.STRAFE_RIGHT)
            if lane_norm > narrow_norm + 0.08:
                return int(C.Action.STRAFE_LEFT)

        # 4. Center-lane maintenance (prevent wall collisions)
        if lane_norm < 0.25:
            return int(C.Action.STRAFE_RIGHT)
        if lane_norm > 0.75:
            return int(C.Action.STRAFE_LEFT)

        # 5. Default safe action: NOOP (allows lateral recentering)
        return int(C.Action.NOOP)
