"""Milestone 4 tests: ContrastiveActorCritic, GAE bootstrapping, and Contrastive-PPO smoke run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from agents.system1_agent import SystemOneAgent
from models.contrastive_actor_critic import ContrastiveActorCritic
from models.contrastive_model import SystemOneContrastiveModel
from training.contrastive_ppo import (
    DummySimVecEnv,
    PPOConfig,
    compute_gae_advantages,
    train_contrastive_ppo,
)


def _make_stage6_mock(path: Path, allow_approach: bool = True) -> Path:
    m = SystemOneContrastiveModel(
        state_dim=67,
        num_actions=7,
        embedding_dim=64,
        state_hidden_dims=(256, 128),
        action_hidden_dim=64,
    )
    cfg = {
        "state_dim": 67,
        "num_actions": 7,
        "embedding_dim": 64,
        "state_hidden_dims": [256, 128],
        "action_hidden_dim": 64,
        "action_history_len": 4,
        "allow_approach_turn": allow_approach,
        "world": "B" if allow_approach else "A",
    }
    torch.save({"model_state_dict": m.state_dict(), "model_config": cfg}, path)
    return path


def test_actor_critic_wrapper_and_critic_free_export(tmp_path: Path):
    """Critic-free exported checkpoint contains no critic weights and matches SystemOneAgent."""
    s6_path = _make_stage6_mock(tmp_path / "s6.pt", allow_approach=True)
    ac, spec = ContrastiveActorCritic.from_actor_checkpoint(s6_path)
    assert spec["state_dim"] == 67

    obs = torch.zeros(4, 67, dtype=torch.float32)
    obs[:, 3] = 1.0
    obs[:, 28] = 0.5
    mask = torch.ones(4, 7, dtype=torch.bool)
    mask[:, 4] = False  # disable TURN_LEFT

    acts, logp, ent, val, out = ac.get_action_and_value(obs, mask, deterministic=True)
    assert acts.shape == (4,)
    assert logp.shape == (4,)
    assert ent.shape == (4,)
    assert val.shape == (4,)
    assert not torch.any(acts == 4)
    assert out["logits"].shape == (4, 7)

    # Export clean inference checkpoint
    out_p = tmp_path / "s7_clean.pt"
    ac.save_inference_checkpoint(out_p, model_config=spec)
    saved = torch.load(out_p, map_location="cpu")
    assert "critic" not in " ".join(saved["model_state_dict"].keys())

    agent = SystemOneAgent(checkpoint_path=out_p, deterministic=True)
    assert agent.allow_approach_turn is True
    obs39 = np.zeros(39, dtype=np.float32)
    obs39[3] = 1.0
    obs39[28] = 0.5
    assert 0 <= agent.predict(obs39) < 7


def test_gae_termination_vs_truncation_bootstrapping():
    """Verify GAE sets terminal future to 0 while bootstrapping truncated future via V(terminal_obs)."""
    rewards = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    values = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32)
    # Env 0 terminates at step 1; Env 1 truncates at step 1 with bootstrap value 10.0
    terminated = np.array([[False, False], [True, False]], dtype=bool)
    truncated = np.array([[False, False], [False, True]], dtype=bool)
    bootstrap_values = np.array([[0.0, 0.0], [0.0, 10.0]], dtype=np.float32)
    last_values = np.array([2.0, 2.0], dtype=np.float32)
    last_terminated = np.array([True, False], dtype=bool)

    adv, ret = compute_gae_advantages(
        rewards,
        values,
        terminated,
        truncated,
        bootstrap_values,
        last_values,
        last_terminated,
        gamma=0.99,
        gae_lambda=0.95,
    )
    # At t=1: env0 delta = 1.0 - 0.5 = 0.5; env1 delta = (1.0 + 0.99*10.0) - 0.5 = 10.4
    np.testing.assert_allclose(adv[1, 0], 0.5, atol=1e-5)
    np.testing.assert_allclose(adv[1, 1], 10.4, atol=1e-5)
    assert ret[1, 1] > ret[1, 0] + 9.0


def test_dummy_vec_env_and_short_ppo_smoke(tmp_path: Path):
    """End-to-end Contrastive-PPO smoke run executes cleanly with finite weights & valid export."""
    vec = DummySimVecEnv(world="B", n_envs=2, base_seed=89000, max_steps=100)
    obs, mask = vec.reset()
    assert obs.shape == (2, 67)
    assert mask.shape == (2, 7)
    vec.close()

    s6_mock = _make_stage6_mock(tmp_path / "s6_smoke.pt", allow_approach=True)
    out_ckpt = tmp_path / "s7_smoke.pt"
    cfg = PPOConfig(
        total_timesteps=256,
        n_envs=2,
        n_steps=64,
        minibatch_size=64,
        update_epochs=2,
        critic_warmup_updates=1,
        eval_interval_updates=2,
        val_eval_episodes=2,
        val_eval_steps=200,
        max_ep_steps=200,
    )
    res = train_contrastive_ppo(
        world="B",
        stage6_checkpoint=s6_mock,
        output_inference_path=out_ckpt,
        cfg=cfg,
        use_subproc=False,
        verbose=False,
    )
    assert out_ckpt.exists()
    assert res["total_timesteps"] == 256
    agent = SystemOneAgent(out_ckpt, deterministic=True)
    assert agent.state_dim == 67
    assert agent.allow_approach_turn is True
