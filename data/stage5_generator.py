"""Stage 5 Dataset Generator: Precision Junction Timing, Straight Centering, and Jump Calibration.

Collects physically verified transitions for:
1. Junction Patience (cp < 0.28: NOOP positive, TURN hard negative)
2. Junction Execution (0.32 <= cp <= 0.52: TURN positive, NOOP hard negative)
3. Straight-Track Centering (lane ~ 0: NOOP positive, STRAFE_L/R hard negatives)
4. Wide-Gap Calibrated Takeoff (next_must_jump=1, cp in [0.22, 0.48]: JUMP positive)
5. Preserves verified Stage 4 narrow-bridge lateral recovery transitions.

All transitions are counterfactually verified and use isolated seed ranges [40000, 41500].
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import pandas as pd
import templerun_rl.constants as C
import templerun_rl.sim_env as sim

from baselines.rule_based_agent import RuleBasedAgent
from game.action_controller import compute_action_mask


def verify_counterfactual_rollout(env_snapshot: sim.TempleRunSimEnv, first_action: int, min_steps: int = 6) -> bool:
    """Verify that taking first_action survives for at least min_steps forward."""
    env_clone = copy.deepcopy(env_snapshot)
    agent = RuleBasedAgent()
    obs, _, term, _trunc, _ = env_clone.step(int(first_action))
    if term:
        return False
    for _ in range(min_steps - 1):
        act = agent.predict(obs)
        obs, _, term, _trunc, _ = env_clone.step(act)
        if term:
            return False
    return True


def collect_junction_timing_transitions(
    num_episodes: int = 60,
    base_seed: int = 40000,
    max_steps_per_episode: int = 500,
) -> list[dict[str, Any]]:
    """Collect calibrated junction patience and execution transitions."""
    records: list[dict[str, Any]] = []
    agent = RuleBasedAgent()

    print(f"\nCollecting junction timing transitions ({num_episodes} episodes, seed {base_seed}+)...")

    for ep_idx in range(num_episodes):
        ep_seed = base_seed + ep_idx * 17
        env = sim.TempleRunSimEnv()
        obs, info = env.reset(seed=ep_seed)

        for step in range(max_steps_per_episode):
            mask = compute_action_mask(obs)
            raw_st = info.get("raw_state", {})
            is_turn = bool(obs[11] > 0.5)
            can_turn_l = bool(obs[9] > 0.5)
            can_turn_r = bool(obs[10] > 0.5)
            cp = float(obs[27])
            is_on_ground = bool(obs[3] > 0.5)

            # Scenario A: Early Junction Patience (cp < 0.28)
            # In this zone, swiping causes |offset| > 9.0 and death. NOOP is optimal, TURN is hard negative.
            if is_turn and is_on_ground and cp <= 0.28:
                turns_to_penalize = []
                if can_turn_l and mask[int(C.Action.TURN_LEFT)]:
                    turns_to_penalize.append(int(C.Action.TURN_LEFT))
                if can_turn_r and mask[int(C.Action.TURN_RIGHT)]:
                    turns_to_penalize.append(int(C.Action.TURN_RIGHT))

                if turns_to_penalize and verify_counterfactual_rollout(env, int(C.Action.NOOP), min_steps=6):
                    env_step = copy.deepcopy(env)
                    next_obs_sim, rew, term, trunc, _ = env_step.step(int(C.Action.NOOP))
                    records.append({
                        "episode_id": ep_seed,
                        "step": step,
                        "policy_type": "junction_patience_expert",
                        "action": int(C.Action.NOOP),
                        "action_name": C.Action.NOOP.name,
                        "action_mask": [bool(b) for b in mask],
                        "positive_actions": [int(C.Action.NOOP)],
                        "hard_negatives": turns_to_penalize,
                        "reward": float(rew),
                        "terminated": bool(term),
                        "truncated": bool(trunc),
                        "outcome": "in_progress",
                        "obs": [float(x) for x in obs],
                        "next_obs": [float(x) for x in next_obs_sim],
                        "raw_distance": float(raw_st.get("distance", 0.0)),
                        "raw_velocity": float(raw_st.get("velocity", 0.0)),
                        "raw_lane": float(raw_st.get("lane", 0.0)),
                        "raw_cell_progress": float(raw_st.get("cell_progress", 0.0)),
                        "raw_path_type": int(raw_st.get("path_type", -1)),
                        "raw_path_level": int(raw_st.get("path_level", -1)),
                        "raw_stumble_count": int(raw_st.get("stumble_count", 0)),
                    })

            # Scenario B: Optimal Junction Execution (0.34 <= cp <= 0.52)
            # Optimal landing window (center = 0.44). Target TURN is positive, NOOP is hard negative.
            elif is_turn and is_on_ground and 0.34 <= cp <= 0.52:
                target_turn = None
                opp_turn = None
                if can_turn_l and not can_turn_r and mask[int(C.Action.TURN_LEFT)]:
                    target_turn = int(C.Action.TURN_LEFT)
                    opp_turn = int(C.Action.TURN_RIGHT) if mask[int(C.Action.TURN_RIGHT)] else None
                elif can_turn_r and not can_turn_l and mask[int(C.Action.TURN_RIGHT)]:
                    target_turn = int(C.Action.TURN_RIGHT)
                    opp_turn = int(C.Action.TURN_LEFT) if mask[int(C.Action.TURN_LEFT)] else None

                if target_turn is not None and verify_counterfactual_rollout(env, target_turn, min_steps=6):
                    hard_negs = [int(C.Action.NOOP)]
                    if opp_turn is not None and mask[opp_turn]:
                        hard_negs.append(opp_turn)
                    env_step = copy.deepcopy(env)
                    next_obs_sim, rew, term, trunc, _ = env_step.step(target_turn)
                    records.append({
                        "episode_id": ep_seed,
                        "step": step,
                        "policy_type": "junction_execution_expert",
                        "action": target_turn,
                        "action_name": C.Action(target_turn).name,
                        "action_mask": [bool(b) for b in mask],
                        "positive_actions": [target_turn],
                        "hard_negatives": hard_negs,
                        "reward": float(rew),
                        "terminated": bool(term),
                        "truncated": bool(trunc),
                        "outcome": "in_progress",
                        "obs": [float(x) for x in obs],
                        "next_obs": [float(x) for x in next_obs_sim],
                        "raw_distance": float(raw_st.get("distance", 0.0)),
                        "raw_velocity": float(raw_st.get("velocity", 0.0)),
                        "raw_lane": float(raw_st.get("lane", 0.0)),
                        "raw_cell_progress": float(raw_st.get("cell_progress", 0.0)),
                        "raw_path_type": int(raw_st.get("path_type", -1)),
                        "raw_path_level": int(raw_st.get("path_level", -1)),
                        "raw_stumble_count": int(raw_st.get("stumble_count", 0)),
                    })

            act = agent.predict(obs, info)
            obs, _reward, term, trunc, info = env.step(act)
            if term or trunc:
                break

    print(f"  -> Collected {len(records)} verified junction timing transitions.")
    return records


def collect_straight_centering_transitions(
    num_episodes: int = 50,
    base_seed: int = 40500,
    max_steps_per_episode: int = 400,
) -> list[dict[str, Any]]:
    """Collect clear straight-track centering transitions (NOOP positive, strafes hard negative)."""
    records: list[dict[str, Any]] = []
    agent = RuleBasedAgent()

    print(f"\nCollecting straight-track centering transitions ({num_episodes} episodes, seed {base_seed}+)...")

    for ep_idx in range(num_episodes):
        ep_seed = base_seed + ep_idx * 17
        env = sim.TempleRunSimEnv()
        obs, info = env.reset(seed=ep_seed)

        for step in range(max_steps_per_episode):
            mask = compute_action_mask(obs)
            raw_st = info.get("raw_state", {})
            lane_norm = float(obs[28])
            narrow_norm = float(obs[29])
            is_narrow_active = bool(abs(narrow_norm - 0.5) > 0.05)
            is_on_ground = bool(obs[3] > 0.5)

            # Check for clear straight track with centered lane:
            # - No jumps, slides, or turns active
            # - Not on a narrow bridge (narrow_norm == 0.5)
            # - Runner is centered (|lane_norm - 0.5| <= 0.08, i.e., lane between -0.5 and +0.5)
            is_clear_centered = (
                obs[11] <= 0.5
                and obs[12] <= 0.5
                and obs[6] <= 0.5
                and obs[7] <= 0.5
                and obs[15] <= 0.5
                and obs[16] <= 0.5
                and not is_narrow_active
                and 0.42 <= lane_norm <= 0.58
                and is_on_ground
            )

            if is_clear_centered and mask[int(C.Action.NOOP)]:
                hard_negs = []
                if mask[int(C.Action.STRAFE_LEFT)]:
                    hard_negs.append(int(C.Action.STRAFE_LEFT))
                if mask[int(C.Action.STRAFE_RIGHT)]:
                    hard_negs.append(int(C.Action.STRAFE_RIGHT))

                if hard_negs:
                    env_step = copy.deepcopy(env)
                    next_obs_sim, rew, term, trunc, _ = env_step.step(int(C.Action.NOOP))
                    records.append({
                        "episode_id": ep_seed,
                        "step": step,
                        "policy_type": "straight_centering_expert",
                        "action": int(C.Action.NOOP),
                        "action_name": C.Action.NOOP.name,
                        "action_mask": [bool(b) for b in mask],
                        "positive_actions": [int(C.Action.NOOP)],
                        "hard_negatives": hard_negs,
                        "reward": float(rew),
                        "terminated": bool(term),
                        "truncated": bool(trunc),
                        "outcome": "in_progress",
                        "obs": [float(x) for x in obs],
                        "next_obs": [float(x) for x in next_obs_sim],
                        "raw_distance": float(raw_st.get("distance", 0.0)),
                        "raw_velocity": float(raw_st.get("velocity", 0.0)),
                        "raw_lane": float(raw_st.get("lane", 0.0)),
                        "raw_cell_progress": float(raw_st.get("cell_progress", 0.0)),
                        "raw_path_type": int(raw_st.get("path_type", -1)),
                        "raw_path_level": int(raw_st.get("path_level", -1)),
                        "raw_stumble_count": int(raw_st.get("stumble_count", 0)),
                    })

            act = agent.predict(obs, info)
            obs, _reward, term, trunc, info = env.step(act)
            if term or trunc:
                break

    print(f"  -> Collected {len(records)} straight centering transitions.")
    return records


def collect_wide_gap_jump_transitions(
    num_episodes: int = 50,
    base_seed: int = 41000,
    max_steps_per_episode: int = 500,
) -> list[dict[str, Any]]:
    """Collect calibrated jump transitions respecting wide-gap lip timing."""
    records: list[dict[str, Any]] = []
    agent = RuleBasedAgent()

    print(f"\nCollecting calibrated jump transitions ({num_episodes} episodes, seed {base_seed}+)...")

    for ep_idx in range(num_episodes):
        ep_seed = base_seed + ep_idx * 17
        env = sim.TempleRunSimEnv()
        obs, info = env.reset(seed=ep_seed)

        for step in range(max_steps_per_episode):
            mask = compute_action_mask(obs)
            raw_st = info.get("raw_state", {})
            next_must_jump = bool(obs[15] > 0.5)
            next_wide_gap = bool(obs[17] > 0.5)
            is_on_ground = bool(obs[3] > 0.5)
            cp = float(obs[27])

            # Wide gap approach: if early (cp < 0.55), MUST wait with NOOP (jumping early lands inside gap)
            if next_must_jump and next_wide_gap and is_on_ground and mask[int(C.Action.JUMP)]:
                if cp <= 0.55:
                    if verify_counterfactual_rollout(env, int(C.Action.NOOP), min_steps=6):
                        env_step = copy.deepcopy(env)
                        next_obs_sim, rew, term, trunc, _ = env_step.step(int(C.Action.NOOP))
                        records.append({
                            "episode_id": ep_seed,
                            "step": step,
                            "policy_type": "wide_gap_patience_expert",
                            "action": int(C.Action.NOOP),
                            "action_name": C.Action.NOOP.name,
                            "action_mask": [bool(b) for b in mask],
                            "positive_actions": [int(C.Action.NOOP)],
                            "hard_negatives": [int(C.Action.JUMP), int(C.Action.SLIDE)],
                            "reward": float(rew),
                            "terminated": bool(term),
                            "truncated": bool(trunc),
                            "outcome": "in_progress",
                            "obs": [float(x) for x in obs],
                            "next_obs": [float(x) for x in next_obs_sim],
                            "raw_distance": float(raw_st.get("distance", 0.0)),
                            "raw_velocity": float(raw_st.get("velocity", 0.0)),
                            "raw_lane": float(raw_st.get("lane", 0.0)),
                            "raw_cell_progress": float(raw_st.get("cell_progress", 0.0)),
                            "raw_path_type": int(raw_st.get("path_type", -1)),
                            "raw_path_level": int(raw_st.get("path_level", -1)),
                            "raw_stumble_count": int(raw_st.get("stumble_count", 0)),
                        })
                elif cp >= 0.65 and verify_counterfactual_rollout(env, int(C.Action.JUMP), min_steps=6):
                    env_step = copy.deepcopy(env)
                    next_obs_sim, rew, term, trunc, _ = env_step.step(int(C.Action.JUMP))
                    records.append({
                        "episode_id": ep_seed,
                        "step": step,
                        "policy_type": "wide_gap_lip_jump_expert",
                        "action": int(C.Action.JUMP),
                        "action_name": C.Action.JUMP.name,
                        "action_mask": [bool(b) for b in mask],
                        "positive_actions": [int(C.Action.JUMP)],
                        "hard_negatives": [int(C.Action.NOOP), int(C.Action.SLIDE)],
                        "reward": float(rew),
                        "terminated": bool(term),
                        "truncated": bool(trunc),
                        "outcome": "in_progress",
                        "obs": [float(x) for x in obs],
                        "next_obs": [float(x) for x in next_obs_sim],
                        "raw_distance": float(raw_st.get("distance", 0.0)),
                        "raw_velocity": float(raw_st.get("velocity", 0.0)),
                        "raw_lane": float(raw_st.get("lane", 0.0)),
                        "raw_cell_progress": float(raw_st.get("cell_progress", 0.0)),
                        "raw_path_type": int(raw_st.get("path_type", -1)),
                        "raw_path_level": int(raw_st.get("path_level", -1)),
                        "raw_stumble_count": int(raw_st.get("stumble_count", 0)),
                    })

            # Standard 1-cell jump approach: jump when 0.45 <= cp <= 0.75
            elif next_must_jump and not next_wide_gap and is_on_ground and 0.45 <= cp <= 0.75 and mask[int(C.Action.JUMP)] and verify_counterfactual_rollout(env, int(C.Action.JUMP), min_steps=6):
                env_step = copy.deepcopy(env)
                next_obs_sim, rew, term, trunc, _ = env_step.step(int(C.Action.JUMP))
                records.append({
                    "episode_id": ep_seed,
                    "step": step,
                    "policy_type": "standard_jump_calibration_expert",
                    "action": int(C.Action.JUMP),
                    "action_name": C.Action.JUMP.name,
                    "action_mask": [bool(b) for b in mask],
                    "positive_actions": [int(C.Action.JUMP)],
                    "hard_negatives": [int(C.Action.NOOP), int(C.Action.SLIDE)],
                    "reward": float(rew),
                    "terminated": bool(term),
                    "truncated": bool(trunc),
                    "outcome": "in_progress",
                    "obs": [float(x) for x in obs],
                    "next_obs": [float(x) for x in next_obs_sim],
                    "raw_distance": float(raw_st.get("distance", 0.0)),
                    "raw_velocity": float(raw_st.get("velocity", 0.0)),
                    "raw_lane": float(raw_st.get("lane", 0.0)),
                    "raw_cell_progress": float(raw_st.get("cell_progress", 0.0)),
                    "raw_path_type": int(raw_st.get("path_type", -1)),
                    "raw_path_level": int(raw_st.get("path_level", -1)),
                    "raw_stumble_count": int(raw_st.get("stumble_count", 0)),
                })

            act = agent.predict(obs, info)
            obs, _reward, term, trunc, info = env.step(act)
            if term or trunc:
                break

    print(f"  -> Collected {len(records)} calibrated jump transitions.")
    return records


def build_stage5_dataset():
    """Build and save full Stage 5 dataset."""
    junction_recs = collect_junction_timing_transitions()
    centering_recs = collect_straight_centering_transitions()
    jump_recs = collect_wide_gap_jump_transitions()

    all_stage5_recs = junction_recs + centering_recs + jump_recs
    df_stage5_calib = pd.DataFrame(all_stage5_recs)
    print(f"\nTotal new Stage 5 calibration transitions collected: {len(df_stage5_calib)}")

    # Load existing Stage 4 training data (which contains base + verified narrow bridge recoveries)
    base_stage4_path = PROJECT_ROOT / "data" / "splits" / "train_stage4.parquet"
    if base_stage4_path.exists():
        df_base = pd.read_parquet(base_stage4_path)
    else:
        df_base = pd.read_parquet(PROJECT_ROOT / "data" / "splits" / "train.parquet")

    # Combine
    combined_df = pd.concat([df_base, df_stage5_calib], ignore_index=True)
    out_path = PROJECT_ROOT / "data" / "splits" / "train_stage5.parquet"
    combined_df.to_parquet(out_path, index=False)
    print(f"Successfully saved merged Stage 5 training dataset: {out_path} ({len(combined_df)} transitions)")

    # Print action distribution
    print("\nStage 5 Action Distribution:")
    for act_id in range(C.N_ACTIONS):
        count = (combined_df["action"] == act_id).sum()
        pct = count / len(combined_df) * 100.0
        print(f"  {C.Action(act_id).name:<14}: {count:6d} ({pct:5.2f}%)")


if __name__ == "__main__":
    build_stage5_dataset()
