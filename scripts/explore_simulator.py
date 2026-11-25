"""Interactive and diagnostic exploration script for the TempleRun simulator.

Tests environment initialization, resets, observation extraction, individual action
execution, reward shaping responses, and episode boundary transitions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root and simulator source to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import templerun_rl.constants as C
import templerun_rl.obs as O
import templerun_rl.sim_env as sim


def format_obs_summary(obs: np.ndarray) -> str:
    """Format key features of the 39-d observation into a readable string."""
    is_dead = int(obs[0])
    is_jumping = int(obs[1])
    is_sliding = int(obs[2])
    is_on_ground = int(obs[3])
    must_jump = int(obs[6])
    must_slide = int(obs[7])
    is_turn = int(obs[11])
    can_tl = int(obs[9])
    can_tr = int(obs[10])
    v_norm = obs[23]
    lane_norm = obs[28]
    cp = obs[27]
    return (
        f"Grounded={is_on_ground} Jump={is_jumping} Slide={is_sliding} Dead={is_dead} | "
        f"Hazard: J={must_jump} S={must_slide} Turn={is_turn}(L:{can_tl},R:{can_tr}) | "
        f"v_norm={v_norm:.2f} lane={lane_norm:.2f} cp={cp:.2f}"
    )


def test_action_transitions(env: sim.TempleRunSimEnv, seed: int = 42) -> None:
    """Systematically test each of the 7 discrete actions from controlled states."""
    print("\n" + "=" * 70)
    print("DIAGNOSTIC TEST: Systematic Execution of All 7 Actions")
    print("=" * 70)

    for action_id in range(C.N_ACTIONS):
        action_name = C.Action(action_id).name
        # Reset to a fresh state for controlled testing
        obs, info = env.reset(seed=seed + action_id)
        raw_before = info["raw_state"]

        next_obs, reward, terminated, truncated, next_info = env.step(action_id)
        raw_after = next_info["raw_state"]

        print(f"\n[Action {action_id}: {action_name}]")
        print(f"  Before: {format_obs_summary(obs)}")
        print(f"  After : {format_obs_summary(next_obs)}")
        print(f"  Step Result: Reward={reward:+.4f}, Term={terminated}, Trunc={truncated}")
        print(
            f"  Raw Delta : Dist={raw_after['distance'] - raw_before['distance']:.2f}m, "
            f"Velocity={raw_after['velocity']:.1f}, Lane={raw_after['lane']:.2f}"
        )


def run_episode_rollout(
    env: sim.TempleRunSimEnv,
    max_steps: int = 50,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Run a multi-step rollout using safe heuristic action selection."""
    print("\n" + "=" * 70)
    print(f"ROLLOUT TEST: Executing multi-step episode (Seed={seed}, MaxSteps={max_steps})")
    print("=" * 70)

    obs, _info = env.reset(seed=seed)
    total_reward = 0.0
    trajectory = []

    for step in range(max_steps):
        # Determine reactive heuristic action based on observation cues
        must_jump = bool(obs[6] > 0.5)
        must_slide = bool(obs[7] > 0.5)
        is_turn = bool(obs[11] > 0.5)
        can_tl = bool(obs[9] > 0.5)
        can_tr = bool(obs[10] > 0.5)
        is_on_ground = bool(obs[3] > 0.5)

        if is_turn and can_tl:
            action = C.Action.TURN_LEFT
        elif is_turn and can_tr:
            action = C.Action.TURN_RIGHT
        elif must_jump and is_on_ground:
            action = C.Action.JUMP
        elif must_slide and is_on_ground:
            action = C.Action.SLIDE
        else:
            action = C.Action.NOOP

        next_obs, reward, terminated, truncated, next_info = env.step(int(action))
        total_reward += reward

        step_record = {
            "step": step,
            "action": int(action),
            "action_name": C.Action(action).name,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "distance": next_info["raw_state"]["distance"],
        }
        trajectory.append(step_record)

        if verbose and (step < 10 or terminated or truncated or action != C.Action.NOOP):
            print(
                f"Step {step:03d}: Act={step_record['action_name']:12s} | "
                f"Rew={reward:+.4f} | Dist={step_record['distance']:6.1f}m | "
                f"{format_obs_summary(next_obs)}"
            )

        obs = next_obs
        if terminated or truncated:
            print(f"\n[Episode Finished at Step {step}: Terminated={terminated}, Truncated={truncated}]")
            break

    final_dist = next_info["raw_state"]["distance"]
    print(f"Summary: Steps={len(trajectory)}, Total Reward={total_reward:.2f}, Final Dist={final_dist:.1f}m")
    return {
        "trajectory": trajectory,
        "total_reward": total_reward,
        "final_dist": final_dist,
    }


def main():
    parser = argparse.ArgumentParser(description="Explore TempleRun simulator mechanics.")
    parser.add_argument("--steps", type=int, default=50, help="Maximum steps for rollout.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--verbose", action="store_true", default=True, help="Detailed logging.")
    args = parser.parse_args()

    print("Initializing TempleRunSimEnv...")
    env = sim.TempleRunSimEnv()
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print(f"Total features: {O.OBS_LEN}")

    # 1. Test each action individually
    test_action_transitions(env, seed=args.seed)

    # 2. Run sequential rollout
    run_episode_rollout(env, max_steps=args.steps, seed=args.seed, verbose=args.verbose)


if __name__ == "__main__":
    main()
