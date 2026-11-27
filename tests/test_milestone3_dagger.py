"""Milestone 3 tests: Counterfactual 67-dim DAgger labeling and Stage 6 compatibility."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import templerun_rl.constants as C
import templerun_rl.obs as O
import torch
from torch.utils.data import DataLoader

from agents.system1_agent import SystemOneAgent
from data.dataset import ContrastiveDecisionDataset
from data.long_run_generator import (
    collect_counterfactual_dataset,
    get_stage6_model_config,
    make_sim_env,
    oracle_continuation_action,
    probe_counterfactual_actions,
)
from models.contrastive_model import SystemOneContrastiveModel
from training.trainer import ContrastiveTrainer


def test_world_a_and_b_env_67dim_setup():
    """World A and World B environments emit finite 67-dim observations cleanly."""
    env_a = make_sim_env(world="A", seed=50000, max_steps=100, action_history_len=4)
    obs_a, _ = env_a.reset(seed=50000)
    assert obs_a.shape == (67,)
    assert np.isfinite(obs_a).all()

    env_b = make_sim_env(world="B", seed=55000, max_steps=100, action_history_len=4)
    obs_b, _ = env_b.reset(seed=55000)
    assert obs_b.shape == (67,)
    assert bool(env_b.cfg.get("turn_approach_buffer")) is True
    assert int(env_b.cfg.get("turn_linger_frames", 0)) == 3


def test_oracle_continuation_suppresses_linger_double_turn():
    """World B continuation must not fire a second turn when history shows recent turn."""
    base = np.zeros(O.OBS_LEN, dtype=np.float32)
    base[3] = 1.0  # is_on_ground
    base[9] = 1.0  # can_turn_left
    base[11] = 1.0  # is_turn (lingering or fresh)
    base[27] = 0.5  # cell_progress
    base[28] = 0.5  # lane center

    fresh_hist = O.action_history_vec([], 4)
    obs_fresh = np.concatenate([base, fresh_hist]).astype(np.float32)
    assert oracle_continuation_action(obs_fresh, allow_approach_turn=True) == int(C.Action.TURN_LEFT)

    linger_hist = O.action_history_vec([int(C.Action.TURN_LEFT)], 4)
    obs_linger = np.concatenate([base, linger_hist]).astype(np.float32)
    assert oracle_continuation_action(obs_linger, allow_approach_turn=True) != int(C.Action.TURN_LEFT)


def test_counterfactual_probe_invariants_across_worlds():
    """Counterfactual probe ensures positive & hard_negative disjointness and mask validity."""
    for world, seed in [("A", 50017), ("B", 55017)]:
        env = make_sim_env(world=world, seed=seed, max_steps=300, action_history_len=4)
        obs, _ = env.reset(seed=seed)
        allow_approach = world == "B"
        probed = 0

        for _ in range(150):
            if probed >= 8:
                break
            res = probe_counterfactual_actions(
                copy.deepcopy(env), obs, allow_approach_turn=allow_approach, horizon=16
            )
            mask = res["action_mask"]
            pos = set(res["positive_actions"])
            neg = set(res["hard_negatives"])
            assert pos.isdisjoint(neg)
            if not res["all_actions_failed"]:
                assert len(pos) >= 1
                assert all(mask[a] for a in pos)
            act = oracle_continuation_action(obs, allow_approach_turn=allow_approach)
            obs, _, term, trunc, _ = env.step(act)
            probed += 1
            if term or trunc:
                break
        assert probed > 0


def test_stage6_dataset_and_trainer_roundtrip(tmp_path: Path):
    """67-dim dataset trains in ContrastiveTrainer, saves model_config, and loads into SystemOneAgent."""
    df, stats = collect_counterfactual_dataset(
        world="B",
        num_episodes=4,
        max_steps=120,
        base_seed=59900,
        workers=1,
    )
    assert stats["rows_saved"] == len(df)
    assert len(df) > 10
    assert df["episode_id"].min() >= 50000

    cfg = get_stage6_model_config("B")
    ds = ContrastiveDecisionDataset(df, expected_obs_dim=67)
    loader = DataLoader(ds, batch_size=16, shuffle=True)

    model = SystemOneContrastiveModel(
        state_dim=cfg["state_dim"],
        num_actions=cfg["num_actions"],
        embedding_dim=cfg["embedding_dim"],
        state_hidden_dims=tuple(cfg["state_hidden_dims"]),
        action_hidden_dim=cfg["action_hidden_dim"],
    )
    trainer = ContrastiveTrainer(model=model, lr=1e-3, model_config=cfg)
    hist = trainer.fit(loader, loader, epochs=1, checkpoint_dir=tmp_path, verbose=False)
    assert len(hist) == 1

    best_ckpt = tmp_path / "best_model.pt"
    assert best_ckpt.exists()
    payload = torch.load(str(best_ckpt), map_location="cpu")
    assert payload["model_config"] == cfg

    agent = SystemOneAgent(checkpoint_path=best_ckpt, deterministic=True)
    assert agent.state_dim == 67
    assert agent.action_history_len == 4
    assert agent.allow_approach_turn is True
    obs39 = np.zeros(39, dtype=np.float32)
    obs39[3] = 1.0
    obs39[28] = 0.5
    act = agent.predict(obs39)
    assert 0 <= act < 7
