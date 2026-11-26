"""Unit tests for the independent benchmark harness and evaluation logic."""

import numpy as np
import pandas as pd
import pytest
import templerun_rl.constants as C
import templerun_rl.sim_env as sim

from baselines.random_agent import RandomAgent
from baselines.rule_based_agent import RuleBasedAgent
from game.action_controller import compute_action_mask
from scripts.independent_benchmark import (
    compute_aggregate_summary,
    compute_paired_differences,
    run_independent_episode,
)


def test_reproducible_seed_handling():
    """Verify that identical seeds produce identical track generation and observations."""
    env1 = sim.TempleRunSimEnv()
    env2 = sim.TempleRunSimEnv()

    obs1, info1 = env1.reset(seed=12345)
    obs2, info2 = env2.reset(seed=12345)

    np.testing.assert_allclose(obs1, obs2, atol=1e-5, err_msg="Seed 12345 produced different initial observations across env instances.")
    assert info1["raw_state"]["distance"] == info2["raw_state"]["distance"]

    # Step identically
    for _ in range(5):
        obs1, _, _, _, _ = env1.step(int(C.Action.NOOP))
        obs2, _, _, _, _ = env2.step(int(C.Action.NOOP))
        np.testing.assert_allclose(obs1, obs2, atol=1e-5, err_msg="Stepping NOOP on identical seed produced diverging observations.")


def test_identical_initial_states_across_agents():
    """Verify that different agents receive identical initial observations on the same seed."""
    env = sim.TempleRunSimEnv()
    seed = 54321

    obs_agent1, _ = env.reset(seed=seed)
    obs_agent2, _ = env.reset(seed=seed)

    np.testing.assert_allclose(obs_agent1, obs_agent2, atol=1e-5)


def test_termination_vs_truncation_accounting():
    """Verify that dying triggers terminated=True, truncated=False, while step cap triggers truncated=True, terminated=False."""
    env = sim.TempleRunSimEnv()

    # Agent that survives by NOOP on a clean short run
    agent_safe = RuleBasedAgent()
    rec_trunc = run_independent_episode(
        env=env,
        agent=agent_safe,
        seed=10000,
        scenario_type="test",
        agent_name="Rule-Based",
        max_steps=5,  # Artificially short horizon to test truncation
    )
    assert rec_trunc["episode_steps"] == 5
    assert not rec_trunc["terminated"]
    assert rec_trunc["truncated"]
    assert rec_trunc["death_type"] is None

    # Agent that takes invalid random actions to trigger death
    agent_dead = RandomAgent(masked=False, seed=42)
    rec_dead = run_independent_episode(
        env=env,
        agent=agent_dead,
        seed=10000,
        scenario_type="test",
        agent_name="Random-Unmasked",
        max_steps=2000,
    )
    assert rec_dead["terminated"]
    assert not rec_dead["truncated"]
    assert rec_dead["death_type"] is not None


def test_obstacle_attempt_success_denominators():
    """Verify that when attempts == 0, the computed rate is NaN, not 1.0 or 0.0."""
    dummy_data = [
        {
            "agent": "TestAgent",
            "scenario_type": "standard",
            "seed": 1,
            "start_distance": 0.0,
            "final_distance": 100.0,
            "distance_gained": 100.0,
            "episode_steps": 10,
            "terminated": False,
            "truncated": True,
            "death_type": None,
            "stumbles": 0,
            "total_reward": 10.0,
            "jump_attempts": 0,  # Zero jump attempts
            "jump_successes": 0,
            "slide_attempts": 2,
            "slide_successes": 2,
            "turn_attempts": 0,
            "turn_successes": 0,
            "narrow_attempts": 0,
            "narrow_successes": 0,
            "invalid_action_attempts": 0,
            "unnecessary_action_count": 0,
            "clear_straight_steps": 5,
            "total_decisions": 10,
            "model_latency_mean_ms": 0.5,
            "model_latency_median_ms": 0.5,
            "model_latency_p95_ms": 0.6,
            "loop_latency_mean_ms": 1.0,
            "loop_latency_p95_ms": 1.2,
            "act_NOOP": 10,
            "act_JUMP": 0,
            "act_SLIDE": 0,
            "act_STRAFE_LEFT": 0,
            "act_STRAFE_RIGHT": 0,
            "act_TURN_LEFT": 0,
            "act_TURN_RIGHT": 0,
        }
    ]
    df = pd.DataFrame(dummy_data)
    summary = compute_aggregate_summary(df)

    assert np.isnan(summary["jump_success_rate"].iloc[0]), "jump_success_rate must be NaN when jump_attempts == 0"
    assert np.isnan(summary["junction_completion_rate"].iloc[0]), "junction_completion_rate must be NaN when turn_attempts == 0"
    assert np.isnan(summary["narrow_bridge_success_rate"].iloc[0]), "narrow_bridge_success_rate must be NaN when narrow_attempts == 0"
    assert summary["slide_success_rate"].iloc[0] == 1.0, "slide_success_rate must be 1.0 when 2/2 succeeded"


def test_invalid_action_masking():
    """Verify that physically invalid actions are correctly detected and counted."""
    # Create observation where runner is airborne (is_jumping = 1.0) and not at turn
    obs = np.zeros(39, dtype=np.float32)
    obs[1] = 1.0  # is_jumping
    obs[3] = 0.0  # is_on_ground = 0
    obs[11] = 0.0  # is_turn = 0
    obs[28] = 0.5  # lane center

    mask = compute_action_mask(obs)
    # JUMP, SLIDE, TURN_LEFT, TURN_RIGHT must be invalid
    assert not mask[int(C.Action.JUMP)]
    assert not mask[int(C.Action.SLIDE)]
    assert not mask[int(C.Action.TURN_LEFT)]
    assert not mask[int(C.Action.TURN_RIGHT)]
    assert mask[int(C.Action.NOOP)]


def test_csv_output_schema():
    """Verify that run_independent_episode returns all required per-episode columns."""
    env = sim.TempleRunSimEnv()
    agent = RandomAgent(masked=True, seed=42)
    rec = run_independent_episode(
        env=env,
        agent=agent,
        seed=10101,
        scenario_type="standard",
        agent_name="RandomMasked",
        checkpoint_id="N/A",
        max_steps=10,
    )

    required_keys = [
        "agent", "checkpoint_id", "scenario_type", "seed",
        "start_distance", "final_distance", "distance_gained", "episode_steps",
        "terminated", "truncated", "death_type", "stumbles", "total_reward",
        "jump_attempts", "jump_successes", "slide_attempts", "slide_successes",
        "turn_attempts", "turn_successes", "narrow_attempts", "narrow_successes",
        "invalid_action_attempts", "unnecessary_action_count", "clear_straight_steps",
        "total_decisions", "model_latency_mean_ms", "model_latency_median_ms",
        "model_latency_p95_ms", "loop_latency_mean_ms", "loop_latency_p95_ms",
        "act_NOOP", "act_JUMP", "act_SLIDE", "act_STRAFE_LEFT",
        "act_STRAFE_RIGHT", "act_TURN_LEFT", "act_TURN_RIGHT",
    ]
    for k in required_keys:
        assert k in rec, f"Missing required column: {k}"


def test_paired_metric_calculation():
    """Verify paired difference calculation and bootstrap CI computation."""
    records = []
    for s in range(50):
        records.append({
            "agent": "Stage 3 (Feedback)",
            "scenario_type": "standard",
            "seed": s,
            "distance_gained": 1200.0 + s * 10.0 + 50.0,  # Stage 3 is 50m higher
            "truncated": False,
        })
        records.append({
            "agent": "Stage 2 (Hard Neg)",
            "scenario_type": "standard",
            "seed": s,
            "distance_gained": 1200.0 + s * 10.0,
            "truncated": False,
        })
    df = pd.DataFrame(records)
    stats_res = compute_paired_differences(df, agent_a="Stage 3 (Feedback)", agent_b="Stage 2 (Hard Neg)", n_bootstrap=1000)

    assert "standard" in stats_res
    s_res = stats_res["standard"]
    assert pytest.approx(s_res["mean_diff"], 0.1) == 50.0
    assert pytest.approx(s_res["median_diff"], 0.1) == 50.0
    assert s_res["mean_95_ci"][0] > 0.0, "Bootstrap 95% CI lower bound must be positive"
    assert s_res["t_pval"] < 0.001
