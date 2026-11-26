"""Dataset generation and episode collection pipeline for TempleRun."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# Add project root and simulator source to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import pandas as pd
import templerun_rl.constants as C
import templerun_rl.sim_env as sim

from baselines.ppo_adapter import PPOAgent
from baselines.random_agent import RandomAgent
from baselines.rule_based_agent import RuleBasedAgent
from game.action_controller import compute_action_mask


def label_contrastive_actions(obs: np.ndarray, action_mask: np.ndarray) -> tuple[list[int], list[int]]:
    """Determine strategically desirable positives and catastrophic hard negatives for a state.

    Explicitly separates three action tiers:
      1. Physically valid actions (``action_mask``).
      2. Immediately safe actions (avoid step-t+1 death/stumble).
      3. Strategically desirable actions (``positive_actions``): minimal optimal maneuvers
         matching simulator entry-crossing timing without unnecessary straight-track jitter.

    Invariants:
      - Every action in ``positive_actions`` has ``action_mask[a] == True``.
      - ``set(positive_actions).isdisjoint(set(hard_negatives))``.
      - Never assigns ``NOOP`` as positive when a required maneuver is valid and needed.
    """
    is_sliding = bool(obs[2] > 0.5)
    is_on_ground = bool(obs[3] > 0.5)
    is_strafing = bool(obs[5] > 0.5)
    must_jump = bool(obs[6] > 0.5)
    must_slide = bool(obs[7] > 0.5)
    can_tl = bool(obs[9] > 0.5)
    can_tr = bool(obs[10] > 0.5)
    is_turn = bool(obs[11] > 0.5)

    next_is_turn = bool(obs[12] > 0.5)
    next_must_jump = bool(obs[15] > 0.5)
    next_must_slide = bool(obs[16] > 0.5)
    next_wide_gap = bool(obs[17] > 0.5)

    cp = float(obs[27])
    lane_norm = float(obs[28])
    narrow_norm = float(obs[29])
    predicted_next_cp = float(obs[30])  # projected cell_progress after 1 step
    slide_landing_hazard = float(obs[37])

    positive_actions: list[int] = []
    hard_negatives: list[int] = []

    def _add_if_valid(target_list: list[int], act: int) -> None:
        if action_mask[act]:
            target_list.append(act)

    # Case 1: Active Junction Turn (highest priority — wait 1 frame with NOOP if too early/strafing and margin remains)
    if is_turn:
        too_early_real_turn = (0.10 <= cp < 0.28) or is_strafing
        can_safely_wait_one_step = (0.10 <= predicted_next_cp <= 0.54) and (can_tl or can_tr)
        if too_early_real_turn and can_safely_wait_one_step:
            # Swiping at cp < 0.28 or mid-strafe throws landing offset past kill wall;
            # NOOP levels tilt and brings cp toward 0.44 center on next frame.
            positive_actions.append(int(C.Action.NOOP))
            _add_if_valid(hard_negatives, int(C.Action.TURN_LEFT))
            _add_if_valid(hard_negatives, int(C.Action.TURN_RIGHT))
        else:
            if can_tl:
                _add_if_valid(positive_actions, int(C.Action.TURN_LEFT))
            if can_tr:
                _add_if_valid(positive_actions, int(C.Action.TURN_RIGHT))
            hard_negatives.append(int(C.Action.NOOP))
            _add_if_valid(hard_negatives, int(C.Action.JUMP))
            _add_if_valid(hard_negatives, int(C.Action.SLIDE))
            if not can_tl:
                hard_negatives.append(int(C.Action.TURN_LEFT))
            if not can_tr:
                hard_negatives.append(int(C.Action.TURN_RIGHT))

    # Case 2: Immediate or Imminent Slide Obstacle (takes precedence over jump)
    elif must_slide or (next_must_slide and (cp >= 0.45 or predicted_next_cp >= 0.95)):
        if is_on_ground and not is_sliding:
            _add_if_valid(positive_actions, int(C.Action.SLIDE))
            _add_if_valid(hard_negatives, int(C.Action.JUMP))
            hard_negatives.append(int(C.Action.NOOP))
            hard_negatives.extend([int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)])
        else:
            # Already sliding or mid-air: only non-masked continuation is legal
            positive_actions.append(int(C.Action.NOOP))
            hard_negatives.extend([int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)])

    # Case 3: Immediate or Imminent Jump Obstacle (including wide-gap / chained-hazard timing)
    elif must_jump or next_must_jump:
        if is_on_ground and not is_sliding:
            if must_jump:
                # Already on hazard cell: must jump immediately if valid
                _add_if_valid(positive_actions, int(C.Action.JUMP))
                _add_if_valid(hard_negatives, int(C.Action.SLIDE))
                hard_negatives.append(int(C.Action.NOOP))
                hard_negatives.extend([int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)])
            else:
                # Lookahead next_must_jump:
                # 1) Avoid launching airborne into a downstream slide trap when room remains to defer.
                #    (Note: landing_hazard==1.0 alone fires normally on 2-cell wide gaps and must NOT block jumping.)
                chained_slide_trap = abs(slide_landing_hazard - 1.0) < 1e-4
                min_takeoff_cp = 0.60 if next_wide_gap else 0.35
                must_act_before_entry = predicted_next_cp >= 0.95

                if chained_slide_trap and not must_act_before_entry:
                    # Defer premature jump that would land airborne in a downstream slide hazard
                    positive_actions.append(int(C.Action.NOOP))
                    _add_if_valid(hard_negatives, int(C.Action.JUMP))
                    hard_negatives.extend([int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)])
                elif cp >= min_takeoff_cp or must_act_before_entry:
                    _add_if_valid(positive_actions, int(C.Action.JUMP))
                    _add_if_valid(hard_negatives, int(C.Action.SLIDE))
                    if must_act_before_entry or cp >= 0.65:
                        hard_negatives.append(int(C.Action.NOOP))
                    hard_negatives.extend([int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)])
                else:
                    # Too early before wide-gap or standard hurdle: coast closer to takeoff window
                    positive_actions.append(int(C.Action.NOOP))
                    hard_negatives.extend([int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)])
        else:
            # Already airborne/sliding over obstacle: maintain safe flight/slide trajectory
            positive_actions.append(int(C.Action.NOOP))
            hard_negatives.extend([int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)])

    # Case 4: Early Lookahead Slide Approach (not yet in slide timing window)
    elif next_must_slide:
        positive_actions.append(int(C.Action.NOOP))
        hard_negatives.extend([int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)])

    # Case 5: Narrow Bridge Alignment, Junction Centering, Wall Recovery, or Centered Cruise
    else:
        has_narrow_target = (0.10 <= narrow_norm <= 0.90) and (abs(narrow_norm - 0.5) > 0.05)
        if has_narrow_target:
            # Stay within safe band of upcoming narrow bridge; never pull back to track center while aligned
            if lane_norm < narrow_norm - 0.06 and action_mask[int(C.Action.STRAFE_RIGHT)]:
                positive_actions.append(int(C.Action.STRAFE_RIGHT))
                _add_if_valid(hard_negatives, int(C.Action.STRAFE_LEFT))
            elif lane_norm > narrow_norm + 0.06 and action_mask[int(C.Action.STRAFE_LEFT)]:
                positive_actions.append(int(C.Action.STRAFE_LEFT))
                _add_if_valid(hard_negatives, int(C.Action.STRAFE_RIGHT))
            else:
                positive_actions.append(int(C.Action.NOOP))
        elif lane_norm < 0.25 and action_mask[int(C.Action.STRAFE_RIGHT)]:
            # Near left edge: recover toward track center
            positive_actions.append(int(C.Action.STRAFE_RIGHT))
            _add_if_valid(hard_negatives, int(C.Action.STRAFE_LEFT))
        elif lane_norm > 0.75 and action_mask[int(C.Action.STRAFE_LEFT)]:
            # Near right edge: recover toward track center
            positive_actions.append(int(C.Action.STRAFE_LEFT))
            _add_if_valid(hard_negatives, int(C.Action.STRAFE_RIGHT))
        elif next_is_turn and lane_norm < 0.35 and action_mask[int(C.Action.STRAFE_RIGHT)]:
            # Center before arriving at junction (turn_lane_carry=3.0)
            positive_actions.append(int(C.Action.STRAFE_RIGHT))
        elif next_is_turn and lane_norm > 0.65 and action_mask[int(C.Action.STRAFE_LEFT)]:
            positive_actions.append(int(C.Action.STRAFE_LEFT))
        else:
            # Clear centered track: hold straight with NOOP
            positive_actions.append(int(C.Action.NOOP))

        # Off-junction turns remain catastrophic mistakes on straight track
        hard_negatives.extend([int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)])

    # Filter positives strictly to physically valid actions
    positive_actions = [a for a in positive_actions if action_mask[a]]

    # Last-resort safety fallback if somehow empty: pick NOOP (always valid in action_mask)
    if not positive_actions:
        positive_actions.append(int(C.Action.NOOP))

    # Deduplicate and guarantee disjoint positive / hard negative sets
    pos_set = set(positive_actions)
    hard_neg_set = set(hard_negatives) - pos_set

    return sorted(pos_set), sorted(hard_neg_set)


class EpisodeCollector:
    """Collects transitions from TempleRunSimEnv across different policies."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def _get_policy(self, policy_type: str, seed: int) -> Any:
        if policy_type in {"rule_based", "curriculum_rule_based"}:
            return RuleBasedAgent()
        elif policy_type == "masked_random":
            return RandomAgent(masked=True, seed=seed)
        elif policy_type == "random":
            return RandomAgent(masked=False, seed=seed)
        elif policy_type == "ppo":
            return PPOAgent()
        else:
            raise ValueError(f"Unknown policy type: {policy_type}")

    def collect_episodes(
        self,
        num_episodes: int = 10,
        max_steps_per_episode: int = 1000,
        policy_type: str = "rule_based",
        sim_config: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Run rollouts and collect structured transition tuples."""
        records = []
        if sim_config is None and policy_type == "curriculum_rule_based":
            sim_config = {"curriculum_max_start_dist": 2600.0, "curriculum_deep_start_frac": 1.0}
        env = sim.TempleRunSimEnv(config=sim_config)

        for ep_idx in range(num_episodes):
            ep_seed = self.seed + ep_idx * 100
            policy = self._get_policy(policy_type, ep_seed)
            if hasattr(policy, "reset"):
                policy.reset()

            obs, info = env.reset(seed=ep_seed)
            ep_reward = 0.0

            for step in range(max_steps_per_episode):
                action_mask = compute_action_mask(obs)
                action = policy.predict(obs, info)
                pos_actions, hard_negs = label_contrastive_actions(obs, action_mask)

                next_obs, reward, terminated, truncated, next_info = env.step(action)
                ep_reward += reward

                raw_state = next_info.get("raw_state", {})
                outcome = "in_progress"
                if terminated:
                    outcome = "died"
                elif truncated:
                    outcome = "truncated"

                # Store clean transition record
                record = {
                    "episode_id": ep_idx,
                    "step": step,
                    "policy_type": policy_type,
                    "action": int(action),
                    "action_name": C.Action(action).name,
                    "action_mask": [bool(b) for b in action_mask],
                    "positive_actions": pos_actions,
                    "hard_negatives": hard_negs,
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "outcome": outcome,
                    "obs": [float(x) for x in obs],
                    "next_obs": [float(x) for x in next_obs],
                    # Ground-truth raw state fields for analysis (isolated from model inputs)
                    "raw_distance": float(raw_state.get("distance", 0.0)),
                    "raw_velocity": float(raw_state.get("velocity", 0.0)),
                    "raw_lane": float(raw_state.get("lane", 0.0)),
                    "raw_cell_progress": float(raw_state.get("cell_progress", 0.0)),
                    "raw_path_type": int(raw_state.get("path_type", -1)),
                    "raw_path_level": int(raw_state.get("path_level", -1)),
                    "raw_stumble_count": int(raw_state.get("stumble_count", 0)),
                }
                records.append(record)

                obs = next_obs
                info = next_info
                if terminated or truncated:
                    break

        df = pd.DataFrame(records)
        return df

    def save_dataset(self, df: pd.DataFrame, output_path: str | Path) -> Path:
        """Serialize transition dataframe to Parquet format."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False, engine="pyarrow")
        print(f"Saved dataset ({len(df)} transitions, {df['episode_id'].nunique()} episodes) to {path}")
        return path


def main():
    parser = argparse.ArgumentParser(description="Collect TempleRun transition datasets.")
    parser.add_argument("--episodes", type=int, default=180, help="Number of episodes to collect.")
    parser.add_argument("--steps", type=int, default=2000, help="Max steps per episode.")
    parser.add_argument(
        "--policy",
        choices=["rule_based", "curriculum_rule_based", "masked_random", "random", "ppo", "mixed"],
        default="mixed",
        help="Collection policy.",
    )
    parser.add_argument(
        "--curriculum-episodes",
        type=int,
        default=0,
        help="Optional supplemental deep-distance episodes (only added if > 0).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--out", type=str, default="data/processed/train_pool.parquet", help="Output file.")
    args = parser.parse_args()

    collector = EpisodeCollector(seed=args.seed)

    if args.policy == "mixed":
        n_rb = max(1, round(args.episodes * 0.60))
        n_ppo = max(1, round(args.episodes * 0.25))
        n_mr = max(1, args.episodes - n_rb - n_ppo)
        allocations = [("rule_based", n_rb), ("ppo", n_ppo), ("masked_random", n_mr)]
        if args.curriculum_episodes > 0:
            allocations.append(("curriculum_rule_based", args.curriculum_episodes))

        dfs = []
        for idx_pol, (pol, n_ep) in enumerate(allocations):
            print(f"Collecting {n_ep} episodes (max_steps={args.steps}) with policy: {pol}...")
            collector_pol = EpisodeCollector(seed=args.seed + idx_pol * 50000)
            df_p = collector_pol.collect_episodes(
                num_episodes=n_ep,
                max_steps_per_episode=args.steps,
                policy_type=pol,
            )
            dfs.append(df_p)
        df = pd.concat(dfs, ignore_index=True)
        # Re-index episode IDs monotonically
        df["episode_id"] = (df["policy_type"] + "_" + df["episode_id"].astype(str)).factorize()[0]
    else:
        print(f"Collecting {args.episodes} episodes (max_steps={args.steps}) with policy: {args.policy}...")
        df = collector.collect_episodes(
            num_episodes=args.episodes,
            max_steps_per_episode=args.steps,
            policy_type=args.policy,
        )

    collector.save_dataset(df, args.out)

    pos_counts = {C.Action(i).name: 0 for i in range(C.N_ACTIONS)}
    for plist in df["positive_actions"]:
        for p in plist:
            pos_counts[C.Action(int(p)).name] += 1

    obs_arr = np.array(df["obs"].tolist(), dtype=np.float32)
    encounters = {
        "must_jump": int((obs_arr[:, 6] > 0.5).sum()),
        "next_must_jump": int((obs_arr[:, 15] > 0.5).sum()),
        "must_slide": int((obs_arr[:, 7] > 0.5).sum()),
        "next_must_slide": int((obs_arr[:, 16] > 0.5).sum()),
        "is_turn": int((obs_arr[:, 11] > 0.5).sum()),
        "next_is_turn": int((obs_arr[:, 12] > 0.5).sum()),
        "narrow_offcenter": int(((obs_arr[:, 29] >= 0.10) & (obs_arr[:, 29] <= 0.90) & (np.abs(obs_arr[:, 29] - 0.5) > 0.05)).sum()),
    }
    ep_dist = df.groupby("episode_id")["raw_distance"].max()

    print("\nDataset Summary:")
    print(f"  Total Transitions   : {len(df)}")
    print(f"  Episodes            : {df['episode_id'].nunique()}")
    print(f"  Mean Steps/Episode  : {len(df) / df['episode_id'].nunique():.1f}")
    print(f"  Distance (Mean/Max) : {ep_dist.mean():.1f}m / {ep_dist.max():.1f}m")
    print(f"  Episodes >300m / >1600m: {int((ep_dist > 300).sum())} / {int((ep_dist > 1600).sum())}")
    print(f"  Executed Actions:\n{df['action_name'].value_counts(normalize=True).round(3)}")
    print(f"  Positive Labels     : {pos_counts}")
    print(f"  Scenario Encounters : {encounters}")


if __name__ == "__main__":
    main()
