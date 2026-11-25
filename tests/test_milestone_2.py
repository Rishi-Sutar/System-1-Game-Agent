"""Milestone 2 Automated Verification Suite: Simulator & Dataset Engineering."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import templerun_rl.constants as C
import templerun_rl.obs as O
import templerun_rl.sim_env as sim

from baselines.ppo_adapter import PPOAgent
from baselines.random_agent import RandomAgent
from baselines.rule_based_agent import RuleBasedAgent
from data.generator import EpisodeCollector, label_contrastive_actions
from game.action_controller import compute_action_mask


def test_observation_shape_and_dtype():
    """Verify observation shape is strictly (39,) float32 across reset and steps."""
    env = sim.TempleRunSimEnv()
    obs, _ = env.reset(seed=101)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (39,)
    assert obs.dtype == np.float32

    for action in range(C.N_ACTIONS):
        next_obs, _, term, trunc, _ = env.step(action)
        assert next_obs.shape == (39,)
        assert next_obs.dtype == np.float32
        if term or trunc:
            obs, _ = env.reset()


def test_feature_ranges():
    """Verify every feature in the 39-d vector is strictly bounded in [0.0, 1.0]."""
    env = sim.TempleRunSimEnv()
    obs, _ = env.reset(seed=202)
    for _ in range(100):
        action = env.action_space.sample()
        obs, _, term, trunc, _ = env.step(action)
        assert np.all(obs >= 0.0), f"Observation features below 0: {obs[obs < 0.0]}"
        assert np.all(obs <= 1.0), f"Observation features above 1: {obs[obs > 1.0]}"
        if term or trunc:
            obs, _ = env.reset()


def test_action_masking_validity():
    """Verify compute_action_mask correctly reflects physical preconditions."""
    env = sim.TempleRunSimEnv()
    obs, _ = env.reset(seed=303)

    # In initial state: grounded on straight path, not at junction
    mask = compute_action_mask(obs)
    assert mask.shape == (7,)
    assert mask[int(C.Action.NOOP)] is np.True_  # NOOP always valid
    assert mask[int(C.Action.JUMP)] is np.True_  # Grounded -> jump valid
    assert mask[int(C.Action.SLIDE)] is np.True_  # Grounded -> slide valid
    assert mask[int(C.Action.TURN_LEFT)] is np.False_  # No junction -> turn invalid
    assert mask[int(C.Action.TURN_RIGHT)] is np.False_  # No junction -> turn invalid

    # Execute jump to become airborne
    next_obs, _, _, _, _ = env.step(int(C.Action.JUMP))
    if next_obs[1] > 0.5:  # is_jumping == 1
        airborne_mask = compute_action_mask(next_obs)
        assert airborne_mask[int(C.Action.JUMP)] is np.False_  # Cannot jump while airborne
        assert airborne_mask[int(C.Action.SLIDE)] is np.False_  # Cannot slide while airborne


def test_episode_reset_and_reproducibility():
    """Verify deterministic reset and rollout given identical seeds and actions."""
    env1 = sim.TempleRunSimEnv()
    env2 = sim.TempleRunSimEnv()

    obs1, _ = env1.reset(seed=42)
    obs2, _ = env2.reset(seed=42)
    np.testing.assert_allclose(obs1, obs2, atol=1e-6)

    actions = [6, 6, 0, 1, 6, 2, 6, 3, 6, 6]
    for a in actions:
        o1, r1, t1, tr1, _ = env1.step(a)
        o2, r2, t2, tr2, _ = env2.step(a)
        np.testing.assert_allclose(o1, o2, atol=1e-6)
        assert r1 == r2
        assert t1 == t2
        assert tr1 == tr2


def test_contrastive_labeling():
    """Verify label_contrastive_actions generates disjoint positive and hard negative sets."""
    # Test on straight clear track
    dummy_obs = np.zeros(O.OBS_LEN, dtype=np.float32)
    dummy_obs[3] = 1.0  # is_on_ground
    dummy_obs[28] = 0.5  # center lane
    mask = compute_action_mask(dummy_obs)

    pos, hard_neg = label_contrastive_actions(dummy_obs, mask)
    assert int(C.Action.NOOP) in pos
    assert int(C.Action.TURN_LEFT) in hard_neg
    assert int(C.Action.TURN_RIGHT) in hard_neg
    assert len(set(pos).intersection(set(hard_neg))) == 0

    # Test on junction turn left
    dummy_obs[11] = 1.0  # is_turn
    dummy_obs[9] = 1.0  # can_turn_left
    mask = compute_action_mask(dummy_obs)
    pos_turn, hard_neg_turn = label_contrastive_actions(dummy_obs, mask)
    assert int(C.Action.TURN_LEFT) in pos_turn
    assert int(C.Action.NOOP) in hard_neg_turn
    assert len(set(pos_turn).intersection(set(hard_neg_turn))) == 0


def test_dataset_serialization_and_loading():
    """Verify saving to Parquet and loading preserves types and shapes exactly."""
    collector = EpisodeCollector(seed=999)
    df = collector.collect_episodes(num_episodes=2, max_steps_per_episode=20, policy_type="rule_based")

    with tempfile.TemporaryDirectory() as tmpdir:
        pq_path = Path(tmpdir) / "test_data.parquet"
        collector.save_dataset(df, pq_path)
        assert pq_path.exists()

        loaded_df = pd.read_parquet(pq_path)
        assert len(loaded_df) == len(df)
        assert list(loaded_df.columns) == list(df.columns)
        first_obs = np.array(loaded_df["obs"].iloc[0])
        assert first_obs.shape == (39,)
        assert first_obs.dtype == np.float64 or first_obs.dtype == np.float32


def test_all_baseline_policies():
    """Verify all collection policies execute without errors."""
    env = sim.TempleRunSimEnv()
    policies = [
        RuleBasedAgent(),
        RandomAgent(masked=True, seed=1),
        RandomAgent(masked=False, seed=2),
        PPOAgent(),
    ]

    for pol in policies:
        if hasattr(pol, "reset"):
            pol.reset()
        obs, info = env.reset(seed=123)
        for _ in range(15):
            act = pol.predict(obs, info)
            assert 0 <= act < C.N_ACTIONS
            next_obs, _, term, trunc, next_info = env.step(act)
            if term or trunc:
                obs, info = env.reset()
            else:
                obs, info = next_obs, next_info
