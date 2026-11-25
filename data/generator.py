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
    """Determine positive and hard negative actions for a given observation state.

    Returns:
        positive_actions: List of optimal/safe action IDs (Tier 1 & Tier 2).
        hard_negatives: List of physically valid but catastrophic mistake action IDs (Tier 3).
    """
    is_turn = bool(obs[11] > 0.5)
    can_tl = bool(obs[9] > 0.5)
    can_tr = bool(obs[10] > 0.5)
    must_jump = bool(obs[6] > 0.5)
    must_slide = bool(obs[7] > 0.5)
    is_on_ground = bool(obs[3] > 0.5)
    lane_norm = float(obs[28])

    positive_actions: list[int] = []
    hard_negatives: list[int] = []

    # Case 1: Junction Turn
    if is_turn:
        if can_tl:
            positive_actions.append(int(C.Action.TURN_LEFT))
        if can_tr:
            positive_actions.append(int(C.Action.TURN_RIGHT))
        # Hard negatives: maintaining NOOP, jumping, or sliding on a junction leads to running off the edge
        hard_negatives.append(int(C.Action.NOOP))
        if action_mask[int(C.Action.JUMP)]:
            hard_negatives.append(int(C.Action.JUMP))
        if action_mask[int(C.Action.SLIDE)]:
            hard_negatives.append(int(C.Action.SLIDE))
        if not can_tl and action_mask[int(C.Action.TURN_LEFT)]:
            hard_negatives.append(int(C.Action.TURN_LEFT))
        if not can_tr and action_mask[int(C.Action.TURN_RIGHT)]:
            hard_negatives.append(int(C.Action.TURN_RIGHT))

    # Case 2: Immediate Must-Jump Obstacle (Low barrier or hole)
    elif must_jump:
        if is_on_ground:
            if action_mask[int(C.Action.JUMP)]:
                positive_actions.append(int(C.Action.JUMP))
            # Hard negatives on ground: sliding or doing nothing results in fatal collision or fall
            if action_mask[int(C.Action.SLIDE)]:
                hard_negatives.append(int(C.Action.SLIDE))
            hard_negatives.append(int(C.Action.NOOP))
        else:
            # Already airborne: safely maintain jump flight trajectory
            positive_actions.append(int(C.Action.NOOP))

    # Case 3: Immediate Must-Slide Obstacle (Flame tower or high arch)
    elif must_slide:
        if is_on_ground:
            if action_mask[int(C.Action.SLIDE)]:
                positive_actions.append(int(C.Action.SLIDE))
            # Hard negatives on ground: jumping causes mid-air death; NOOP causes collision
            if action_mask[int(C.Action.JUMP)]:
                hard_negatives.append(int(C.Action.JUMP))
            hard_negatives.append(int(C.Action.NOOP))
        else:
            # Already sliding: safely maintain slide trajectory
            positive_actions.append(int(C.Action.NOOP))

    # Case 4: Straight Clear Track
    else:
        # Default safe progress
        positive_actions.append(int(C.Action.NOOP))
        # Mild lane adjustments are safe alternatives if not near walls
        if 0.2 < lane_norm < 0.8:
            if action_mask[int(C.Action.STRAFE_LEFT)]:
                positive_actions.append(int(C.Action.STRAFE_LEFT))
            if action_mask[int(C.Action.STRAFE_RIGHT)]:
                positive_actions.append(int(C.Action.STRAFE_RIGHT))
        # Turning on straight path causes violent stumble or fall -> hard negative
        hard_negatives.append(int(C.Action.TURN_LEFT))
        hard_negatives.append(int(C.Action.TURN_RIGHT))

    # Guarantee at least one positive action exists
    if not positive_actions:
        positive_actions.append(int(C.Action.NOOP))

    # Deduplicate and guarantee mathematical disjointness:
    # An action can NEVER be simultaneously positive and hard negative.
    pos_set = set(positive_actions)
    hard_neg_set = set(hard_negatives) - pos_set

    return sorted(pos_set), sorted(hard_neg_set)


class EpisodeCollector:
    """Collects transitions from TempleRunSimEnv across different policies."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def _get_policy(self, policy_type: str, seed: int) -> Any:
        if policy_type == "rule_based":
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
    ) -> pd.DataFrame:
        """Run rollouts and collect structured transition tuples."""
        records = []
        env = sim.TempleRunSimEnv()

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
    parser.add_argument("--episodes", type=int, default=15, help="Number of episodes to collect.")
    parser.add_argument("--steps", type=int, default=500, help="Max steps per episode.")
    parser.add_argument(
        "--policy",
        choices=["rule_based", "masked_random", "random", "ppo", "mixed"],
        default="rule_based",
        help="Collection policy.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--out", type=str, default="data/processed/sample_dataset.parquet", help="Output file.")
    args = parser.parse_args()

    collector = EpisodeCollector(seed=args.seed)

    if args.policy == "mixed":
        # Collect balanced dataset across multiple policies
        dfs = []
        n_each = max(1, args.episodes // 3)
        for pol in ["rule_based", "masked_random", "ppo"]:
            print(f"Collecting {n_each} episodes with policy: {pol}...")
            df_p = collector.collect_episodes(num_episodes=n_each, max_steps_per_episode=args.steps, policy_type=pol)
            dfs.append(df_p)
        df = pd.concat(dfs, ignore_index=True)
        # Re-index episode IDs monotonically
        df["episode_id"] = (df["policy_type"] + "_" + df["episode_id"].astype(str)).factorize()[0]
    else:
        print(f"Collecting {args.episodes} episodes with policy: {args.policy}...")
        df = collector.collect_episodes(
            num_episodes=args.episodes,
            max_steps_per_episode=args.steps,
            policy_type=args.policy,
        )

    collector.save_dataset(df, args.out)

    print("\nDataset Summary:")
    print(f"  Total Transitions : {len(df)}")
    print(f"  Episodes          : {df['episode_id'].nunique()}")
    print(f"  Mean Steps/Episode: {len(df) / df['episode_id'].nunique():.1f}")
    print(f"  Action Distribution:\n{df['action_name'].value_counts(normalize=True).round(3)}")


if __name__ == "__main__":
    main()
