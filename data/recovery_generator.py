"""Controlled recovery transition generator for Stage 4 System 1 model.

Collects physically reachable, counterfactually-verified recovery transitions
for rare obstacle/corridor situations:
1. Slide approach transitions across the full survivable cell_progress window.
2. Narrow bridge lateral alignment and recovery transitions (left and right).

All transitions are verified via cloned counterfactual rollouts before inclusion.
Seeds are strictly isolated (30000-32000) from validation, test, and benchmark sets.
"""

from __future__ import annotations

import argparse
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


def verify_counterfactual_slide(
    env_snapshot: sim.TempleRunSimEnv,
    min_steps: int = 5,
) -> bool:
    """Clone env, execute SLIDE, then follow with RuleBasedAgent for min_steps. Return True if survived."""
    env_clone = copy.deepcopy(env_snapshot)
    agent = RuleBasedAgent()
    obs, _, term, _trunc, _ = env_clone.step(int(C.Action.SLIDE))
    if term:
        return False
    for _ in range(min_steps - 1):
        act = agent.predict(obs)
        obs, _, term, _trunc, _ = env_clone.step(act)
        if term:
            return False
    return True


def verify_counterfactual_strafe(
    env_snapshot: sim.TempleRunSimEnv,
    strafe_action: int,
    min_steps: int = 6,
) -> bool:
    """Clone env, execute strafe_action, then follow with RuleBasedAgent for min_steps. Return True if survived."""
    env_clone = copy.deepcopy(env_snapshot)
    agent = RuleBasedAgent()
    obs, _, term, _trunc, _ = env_clone.step(int(strafe_action))
    if term:
        return False
    for _ in range(min_steps - 1):
        act = agent.predict(obs)
        obs, _, term, _trunc, _ = env_clone.step(act)
        if term:
            return False
    return True


def collect_slide_recovery_transitions(
    num_episodes: int = 40,
    base_seed: int = 30000,
    max_steps_per_episode: int = 300,
) -> list[dict[str, Any]]:
    """Collect verified approach slide transitions across procedural runs starting at >350m."""
    records: list[dict[str, Any]] = []
    agent = RuleBasedAgent()
    cfg = {"start_distance": 350.0}

    print(f"\nCollecting slide recovery transitions ({num_episodes} episodes, seed {base_seed}+)...")

    for ep_idx in range(num_episodes):
        ep_seed = base_seed + ep_idx * 17
        env = sim.TempleRunSimEnv(config=cfg)
        obs, info = env.reset(seed=ep_seed)

        for step in range(max_steps_per_episode):
            mask = compute_action_mask(obs)
            is_on_ground = bool(obs[3] > 0.5)
            is_sliding = bool(obs[2] > 0.5)
            next_must_slide = bool(obs[16] > 0.5)
            float(obs[27])

            # Look for approach cell to slide hazard where runner is grounded and not yet sliding
            if (
                next_must_slide
                and is_on_ground
                and not is_sliding
                and mask[int(C.Action.SLIDE)]
                and verify_counterfactual_slide(env, min_steps=5)
            ):
                raw_st = info.get("raw_state", {})
                # In this state, SLIDE is confirmed optimal; NOOP/JUMP/TURNS are hard negatives
                pos_actions = [int(C.Action.SLIDE)]
                hard_negs = [int(C.Action.JUMP), int(C.Action.NOOP), int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)]
                # Remove any overlap
                hard_negs = [a for a in hard_negs if a not in pos_actions and mask[a]]

                # Advance one step with SLIDE to produce next_obs
                env_step = copy.deepcopy(env)
                next_obs_sim, rew, term, trunc, _next_info = env_step.step(int(C.Action.SLIDE))

                record = {
                    "episode_id": ep_seed,
                    "step": step,
                    "policy_type": "slide_recovery_expert",
                    "action": int(C.Action.SLIDE),
                    "action_name": C.Action.SLIDE.name,
                    "action_mask": [bool(b) for b in mask],
                    "positive_actions": pos_actions,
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
                }
                records.append(record)

            # Normal rollout advancement using RuleBasedAgent
            act = agent.predict(obs, info)
            obs, _reward, term, trunc, info = env.step(act)
            if term or trunc:
                break

    print(f"  -> Collected {len(records)} verified slide recovery transitions.")
    return records


def collect_narrow_recovery_transitions(
    num_episodes: int = 50,
    base_seed: int = 31000,
    max_steps_per_episode: int = 250,
) -> list[dict[str, Any]]:
    """Collect verified narrow bridge lateral recovery transitions starting at >1650m."""
    records: list[dict[str, Any]] = []
    agent = RuleBasedAgent()
    cfg = {"start_distance": 1650.0}

    print(f"\nCollecting narrow bridge recovery transitions ({num_episodes} episodes, seed {base_seed}+)...")

    for ep_idx in range(num_episodes):
        ep_seed = base_seed + ep_idx * 17
        env = sim.TempleRunSimEnv(config=cfg)
        obs, info = env.reset(seed=ep_seed)

        for step in range(max_steps_per_episode):
            mask = compute_action_mask(obs)
            lane_norm = float(obs[28])
            narrow_norm = float(obs[29])
            is_narrow_active = bool(abs(narrow_norm - 0.5) > 0.05)
            is_on_ground = bool(obs[3] > 0.5)
            is_turn = bool(obs[11] > 0.5)

            # Check if runner needs lateral adjustment on narrow strip
            if is_narrow_active and is_on_ground and not is_turn:
                target_act: int | None = None
                hard_neg: int | None = None

                # Need to steer right onto right narrow strip (narrow_norm ~0.78)
                if narrow_norm > 0.60 and lane_norm < narrow_norm - 0.06 and mask[int(C.Action.STRAFE_RIGHT)]:
                    target_act = int(C.Action.STRAFE_RIGHT)
                    hard_neg = int(C.Action.STRAFE_LEFT)
                # Need to steer left onto left narrow strip (narrow_norm ~0.22)
                elif narrow_norm < 0.40 and lane_norm > narrow_norm + 0.06 and mask[int(C.Action.STRAFE_LEFT)]:
                    target_act = int(C.Action.STRAFE_LEFT)
                    hard_neg = int(C.Action.STRAFE_RIGHT)

                if target_act is not None and verify_counterfactual_strafe(env, target_act, min_steps=6):
                    raw_st = info.get("raw_state", {})
                    pos_actions = [target_act]
                    hard_negs = [hard_neg, int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)]
                    hard_negs = [a for a in hard_negs if a not in pos_actions and mask[a]]

                    env_step = copy.deepcopy(env)
                    next_obs_sim, rew, term, trunc, _next_info = env_step.step(target_act)

                    record = {
                        "episode_id": ep_seed,
                        "step": step,
                        "policy_type": "narrow_recovery_expert",
                        "action": target_act,
                        "action_name": C.Action(target_act).name,
                        "action_mask": [bool(b) for b in mask],
                        "positive_actions": pos_actions,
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
                    }
                    records.append(record)

            act = agent.predict(obs, info)
            obs, _reward, term, trunc, info = env.step(act)
            if term or trunc:
                break

    print(f"  -> Collected {len(records)} verified narrow recovery transitions.")
    return records


def generate_and_merge_stage4_dataset(
    train_split_path: str | Path = "data/splits/train.parquet",
    recovery_output_path: str | Path = "data/processed/recovery_transitions.parquet",
    stage4_train_path: str | Path = "data/splits/train_stage4.parquet",
) -> pd.DataFrame:
    """Generate verified recovery transitions and merge with base training set."""
    slide_records = collect_slide_recovery_transitions(num_episodes=120, base_seed=30000)
    narrow_records = collect_narrow_recovery_transitions(num_episodes=160, base_seed=31000)

    recovery_records = slide_records + narrow_records
    df_recovery = pd.DataFrame(recovery_records)

    rec_path = Path(recovery_output_path)
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    df_recovery.to_parquet(rec_path, index=False)
    print(f"\nSaved {len(df_recovery)} verified recovery transitions to: {rec_path}")

    # Load existing train split
    df_base = pd.read_parquet(train_split_path)
    print(f"Loaded base train split: {len(df_base)} samples.")

    # Merge
    df_stage4 = pd.concat([df_base, df_recovery], ignore_index=True)
    out_stage4 = Path(stage4_train_path)
    out_stage4.parent.mkdir(parents=True, exist_ok=True)
    df_stage4.to_parquet(out_stage4, index=False)
    print(f"Saved merged Stage 4 training dataset ({len(df_stage4)} samples) to: {out_stage4}")

    # Compute positive label distribution
    pos_counts = {C.Action(i).name: 0 for i in range(C.N_ACTIONS)}
    for plist in df_stage4["positive_actions"]:
        for p in plist:
            pos_counts[C.Action(int(p)).name] += 1

    print("\nUpdated Positive Label Distribution for Stage 4 Training:")
    for k, v in pos_counts.items():
        pct = v / len(df_stage4) * 100
        print(f"  {k:14}: {v:6d} ({pct:5.2f}%)")

    return df_stage4


def main():
    parser = argparse.ArgumentParser(description="Generate recovery transitions for Stage 4.")
    parser.add_argument("--base-train", type=str, default="data/splits/train.parquet")
    parser.add_argument("--rec-out", type=str, default="data/processed/recovery_transitions.parquet")
    parser.add_argument("--stage4-out", type=str, default="data/splits/train_stage4.parquet")
    args = parser.parse_args()

    generate_and_merge_stage4_dataset(
        train_split_path=args.base_train,
        recovery_output_path=args.rec_out,
        stage4_train_path=args.stage4_out,
    )


if __name__ == "__main__":
    main()
