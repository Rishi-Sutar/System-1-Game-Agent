"""Gameplay Failure Mining module for Active Learning and Fine-Tuning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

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

from agents.system1_agent import SystemOneAgent
from data.generator import label_contrastive_actions
from game.action_controller import compute_action_mask


class FailureMiner:
    """Mines critical near-failure transitions from live autonomous agent rollouts.

    When the agent collides, stumbles, or dies at step t, this miner extracts the
    preceding decision window [t - window_size, t] and diagnoses what action caused
    the failure vs what alternative action would have survived.
    """

    def __init__(self, agent: SystemOneAgent, window_size: int = 5):
        self.agent = agent
        self.window_size = window_size
        self.env = sim.TempleRunSimEnv()

    def mine_episodes(
        self,
        num_episodes: int = 25,
        base_seed: int = 5000,
        max_steps_per_episode: int = 1500,
    ) -> pd.DataFrame:
        """Run agent rollouts, detect failures, and extract labeled critical records."""
        mined_records: list[dict[str, Any]] = []
        failure_count = 0

        for ep_idx in range(num_episodes):
            seed = base_seed + ep_idx * 13
            self.agent.reset()
            obs, info = self.env.reset(seed=seed)

            episode_history: list[dict[str, Any]] = []
            prev_stumbles = 0

            for step in range(max_steps_per_episode):
                action_mask = compute_action_mask(obs)
                action = self.agent.predict(obs, info)
                pos_actions, hard_negs = label_contrastive_actions(obs, action_mask)

                next_obs, reward, terminated, truncated, next_info = self.env.step(action)
                raw_state = next_info.get("raw_state", {})
                curr_stumbles = int(raw_state.get("stumble_count", 0))
                stumbled = curr_stumbles > prev_stumbles
                prev_stumbles = curr_stumbles

                transition = {
                    "step": step,
                    "action": int(action),
                    "action_name": C.Action(action).name,
                    "action_mask": [bool(b) for b in action_mask],
                    "positive_actions": pos_actions,
                    "hard_negatives": hard_negs,
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "stumbled": stumbled,
                    "obs": [float(x) for x in obs],
                    "next_obs": [float(x) for x in next_obs],
                    "distance": float(raw_state.get("distance", 0.0)),
                }
                episode_history.append(transition)

                # Detection of failure event: termination or stumble
                if terminated or stumbled:
                    failure_count += 1
                    # Extract preceding window of critical transitions
                    start_w = max(0, len(episode_history) - self.window_size)
                    crit_window = episode_history[start_w:]

                    # Mark fatal action as hard negative if it caused immediate death
                    if terminated and len(crit_window) > 0:
                        fatal_step = crit_window[-1]
                        fatal_act = fatal_step["action"]
                        if fatal_act not in fatal_step["hard_negatives"]:
                            fatal_step["hard_negatives"].append(fatal_act)
                        if fatal_act in fatal_step["positive_actions"]:
                            fatal_step["positive_actions"].remove(fatal_act)
                        if not fatal_step["positive_actions"]:
                            # Infer safe maneuver from observation if a hazard forced action
                            f_obs = np.asarray(fatal_step["obs"], dtype=np.float32)
                            f_mask = np.asarray(fatal_step["action_mask"], dtype=bool)
                            if f_obs[11] > 0.5:
                                if f_obs[9] > 0.5 and f_mask[int(C.Action.TURN_LEFT)]:
                                    fatal_step["positive_actions"].append(int(C.Action.TURN_LEFT))
                                elif f_obs[10] > 0.5 and f_mask[int(C.Action.TURN_RIGHT)]:
                                    fatal_step["positive_actions"].append(int(C.Action.TURN_RIGHT))
                            elif (f_obs[7] > 0.5 or f_obs[16] > 0.5) and f_mask[int(C.Action.SLIDE)]:
                                fatal_step["positive_actions"].append(int(C.Action.SLIDE))
                            elif (f_obs[6] > 0.5 or f_obs[15] > 0.5) and f_mask[int(C.Action.JUMP)]:
                                fatal_step["positive_actions"].append(int(C.Action.JUMP))
                            if not fatal_step["positive_actions"]:
                                fatal_step["positive_actions"].append(int(C.Action.NOOP))
                        fatal_step["hard_negatives"] = sorted(
                            set(fatal_step["hard_negatives"]) - set(fatal_step["positive_actions"])
                        )

                    for rec in crit_window:
                        rec_copy = rec.copy()
                        rec_copy["episode_id"] = f"mined_ep_{ep_idx}"
                        rec_copy["policy_type"] = "system1_failure_mined"
                        rec_copy["outcome"] = "fatal_mistake" if terminated else "stumble"
                        mined_records.append(rec_copy)

                obs = next_obs
                info = next_info

                if terminated or truncated:
                    break

        if not mined_records:
            print(f"Agent survived all {num_episodes} episodes without failures!")
            return pd.DataFrame()

        df = pd.DataFrame(mined_records)
        # Deduplicate identical step records
        df = df.drop_duplicates(subset=["episode_id", "step"]).reset_index(drop=True)
        print(
            f"Mined {len(df)} critical failure-boundary transitions across {failure_count} "
            f"failure/stumble events in {num_episodes} rollouts."
        )
        return df


def main():
    parser = argparse.ArgumentParser(description="Mine failure cases from System 1 gameplay.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/stage2_hard_neg.pt")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--out", type=str, default="data/processed/mined_failures.parquet")
    args = parser.parse_args()

    agent = SystemOneAgent(checkpoint_path=args.checkpoint)
    miner = FailureMiner(agent=agent, window_size=args.window)
    df = miner.mine_episodes(num_episodes=args.episodes)

    if not df.empty:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False, engine="pyarrow")
        print(f"Saved mined failure records to: {out_path}")


if __name__ == "__main__":
    main()

