"""Milestone 2 Automated Tests: Compatible 39/67-Dim Inference, Masking, & History Parity."""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import pandas as pd
import pytest
import templerun_rl.constants as C
import templerun_rl.obs as O
import templerun_rl.sim_env as sim
import torch

from agents.system1_agent import SystemOneAgent, infer_checkpoint_spec
from data.dataset import ContrastiveDecisionDataset
from game.action_controller import compute_action_mask
from models.contrastive_model import SystemOneContrastiveModel
from models.inference import SystemOneInferenceEngine


def _make_mock_67_checkpoint(path: Path, include_config: bool = True, allow_approach: bool = False) -> Path:
    torch.manual_seed(123)
    model = SystemOneContrastiveModel(
        state_dim=67,
        num_actions=7,
        embedding_dim=64,
        state_hidden_dims=(256, 128),
        action_hidden_dim=64,
    )
    payload: dict = {"model_state_dict": model.state_dict()}
    if include_config:
        payload["model_config"] = {
            "state_dim": 67,
            "num_actions": 7,
            "embedding_dim": 64,
            "state_hidden_dims": [256, 128],
            "action_hidden_dim": 64,
            "action_history_len": 4,
            "allow_approach_turn": allow_approach,
        }
    torch.save(payload, path)
    return path


def test_legacy_39dim_checkpoints_load_and_preserve_predictions():
    """All legacy 39-dim checkpoints load cleanly with exact spec and zero behavior drift."""
    for ckpt_rel in ["checkpoints/stage2_hard_neg.pt", "checkpoints/stage3_feedback.pt", "checkpoints/stage5_candidate_c.pt"]:
        ckpt_p = PROJECT_ROOT / ckpt_rel
        if not ckpt_p.exists():
            continue
        agent = SystemOneAgent(checkpoint_path=ckpt_p)
        assert agent.state_dim == 39
        assert agent.action_history_len == 0
        assert agent.allow_approach_turn is False
        assert agent.spec["state_hidden_dims"] == (128, 64)
        assert agent.spec["embedding_dim"] == 32

        env = sim.TempleRunSimEnv()
        obs, info = env.reset(seed=10000)
        agent.reset()
        a1 = agent.predict(obs, info)
        p1 = agent.last_decision.probabilities.copy()

        # Re-running after reset must produce identical action & probability vector
        agent.reset()
        obs2, info2 = env.reset(seed=10000)
        a2 = agent.predict(obs2, info2)
        p2 = agent.last_decision.probabilities.copy()
        assert a1 == a2
        np.testing.assert_allclose(p1, p2, atol=1e-7)

        # Must also accept 67-dim (obs + action_history) cleanly by reading its 39-dim prefix
        obs67 = np.concatenate([obs2, np.zeros(28, dtype=np.float32)])
        agent.reset()
        a3 = agent.predict(obs67, info2)
        assert a3 == a2


def test_67dim_checkpoint_loading_with_and_without_metadata(tmp_path: Path):
    """67-dim checkpoints resolve correctly via both model_config and shape inference."""
    p_with_cfg = _make_mock_67_checkpoint(tmp_path / "m67_cfg.pt", include_config=True, allow_approach=True)
    p_no_cfg = _make_mock_67_checkpoint(tmp_path / "m67_nocfg.pt", include_config=False)

    ckpt_cfg = torch.load(p_with_cfg, map_location="cpu")
    spec_cfg = infer_checkpoint_spec(ckpt_cfg)
    assert spec_cfg["state_dim"] == 67
    assert spec_cfg["state_hidden_dims"] == (256, 128)
    assert spec_cfg["action_hidden_dim"] == 64
    assert spec_cfg["embedding_dim"] == 64
    assert spec_cfg["action_history_len"] == 4
    assert spec_cfg["allow_approach_turn"] is True

    ckpt_nocfg = torch.load(p_no_cfg, map_location="cpu")
    spec_nocfg = infer_checkpoint_spec(ckpt_nocfg)
    assert spec_nocfg["state_dim"] == 67
    assert spec_nocfg["state_hidden_dims"] == (256, 128)
    assert spec_nocfg["embedding_dim"] == 64
    assert spec_nocfg["action_history_len"] == 4
    assert spec_nocfg["allow_approach_turn"] is False

    a_cfg = SystemOneAgent(checkpoint_path=p_with_cfg)
    a_nocfg = SystemOneAgent(checkpoint_path=p_no_cfg, allow_approach_turn=True)
    obs = np.zeros(39, dtype=np.float32)
    obs[3] = 1.0
    obs[28] = 0.5
    assert a_cfg.predict(obs) == a_nocfg.predict(obs)


def test_action_history_parity_with_templerun_obs_with_history(tmp_path: Path):
    """Agent internal 67-dim vector matches TempleRunSimEnv(action_history_len=4) bit-for-bit."""
    ckpt_p = _make_mock_67_checkpoint(tmp_path / "m67_parity.pt", include_config=True, allow_approach=False)
    agent = SystemOneAgent(checkpoint_path=ckpt_p)

    env_39 = sim.TempleRunSimEnv(action_history_len=0)
    env_67 = sim.TempleRunSimEnv(action_history_len=4)

    obs39, info39 = env_39.reset(seed=777)
    obs67, _ = env_67.reset(seed=777)
    agent.reset()

    for step in range(40):
        _base, prepared67 = agent._prepare_obs(obs39)
        np.testing.assert_allclose(prepared67, obs67, atol=1e-7, err_msg=f"Parity mismatch at step {step}")

        act = agent.predict(obs39, info39)
        obs39, _, term39, trunc39, info39 = env_39.step(act)
        obs67, _, term67, trunc67, _ = env_67.step(act)
        assert term39 == term67 and trunc39 == trunc67
        if term39 or trunc39:
            break


def test_action_history_reset_and_episode_isolation(tmp_path: Path):
    """Reset clears 4-action history buffer cleanly with zero cross-episode leakage."""
    ckpt_p = _make_mock_67_checkpoint(tmp_path / "m67_reset.pt", include_config=True)
    agent = SystemOneAgent(checkpoint_path=ckpt_p)

    obs_turn = np.zeros(39, dtype=np.float32)
    obs_turn[3] = 1.0
    obs_turn[11] = 1.0  # is_turn
    obs_turn[9] = 1.0   # can_turn_left
    obs_turn[28] = 0.5

    agent.reset()
    _base, first_ep_obs0 = agent._prepare_obs(obs_turn)
    for _ in range(5):
        agent.predict(obs_turn)
    assert len(agent._action_history) == 4

    # Dirty episode must differ from fresh reset
    _base, dirty_obs = agent._prepare_obs(obs_turn)
    assert not np.allclose(first_ep_obs0, dirty_obs)

    agent.reset()
    assert agent._action_history == []
    _base, second_ep_obs0 = agent._prepare_obs(obs_turn)
    np.testing.assert_allclose(first_ep_obs0, second_ep_obs0, atol=1e-7)


def test_approach_turn_mask_and_all_invalid_mask_fail_safely():
    """Verify allow_approach_turn toggle and explicit safe rejection of all-invalid masks."""
    obs_app = np.zeros(67, dtype=np.float32)
    obs_app[3] = 1.0    # grounded
    obs_app[12] = 1.0   # next_is_turn
    obs_app[13] = 1.0   # next_can_turn_left
    obs_app[28] = 0.5

    mask_world_a = compute_action_mask(obs_app, allow_approach_turn=False)
    assert mask_world_a[int(C.Action.TURN_LEFT)] is np.bool_(False)
    assert mask_world_a[int(C.Action.TURN_RIGHT)] is np.bool_(False)

    mask_world_b = compute_action_mask(obs_app, allow_approach_turn=True)
    assert mask_world_b[int(C.Action.TURN_LEFT)] is np.bool_(True)
    assert mask_world_b[int(C.Action.TURN_RIGHT)] is np.bool_(False)
    assert mask_world_b[int(C.Action.NOOP)] is np.bool_(True)

    # InferenceEngine and ContrastiveModel must reject all-False masks explicitly
    model = SystemOneContrastiveModel(state_dim=39, num_actions=7, embedding_dim=32)
    engine = SystemOneInferenceEngine(model=model)
    all_false = np.zeros(7, dtype=bool)
    with pytest.raises(ValueError, match="no valid actions|All actions in action_mask"):
        engine.predict(np.zeros(39, dtype=np.float32), action_mask=all_false)

    with pytest.raises(ValueError, match="no valid actions"):
        model(torch.zeros(2, 39), action_mask=torch.tensor([[True] * 7, [False] * 7]))

    # Non-finite observation must fail safely
    bad_obs = np.zeros(39, dtype=np.float32)
    bad_obs[0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        engine.predict(bad_obs, action_mask=np.ones(7, dtype=bool))


def test_dataset_accepts_both_39_and_67_dim_frames():
    """ContrastiveDecisionDataset loads both 39-dim and 67-dim observations accurately."""
    for obs_dim in [O.OBS_LEN, 67]:
        df = pd.DataFrame({
            "obs": [np.ones(obs_dim, dtype=np.float32).tolist() for _ in range(4)],
            "action_mask": [[True] * 7 for _ in range(4)],
            "positive_actions": [[6] for _ in range(4)],
            "hard_negatives": [[0] for _ in range(4)],
            "action": [6] * 4,
            "reward": [0.1] * 4,
        })
        ds = ContrastiveDecisionDataset(df)
        assert ds.state_dim == obs_dim
        assert ds[0]["state"].shape == (obs_dim,)


def test_single_thread_agent_end_to_end_latency(tmp_path: Path):
    """Benchmark full SystemOneAgent.predict (mask + history + dual encoder) on 1 CPU thread."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ckpt_p = _make_mock_67_checkpoint(tmp_path / "m67_lat.pt", include_config=True, allow_approach=True)
        agent = SystemOneAgent(checkpoint_path=ckpt_p)
        obs = np.zeros(39, dtype=np.float32)
        obs[3] = 1.0
        obs[28] = 0.5
        agent.reset()
        for _ in range(100):
            agent.predict(obs)
        t0 = time.perf_counter()
        n_iters = 2000
        for _ in range(n_iters):
            act = agent.predict(obs)
            assert 0 <= act <= 6
        mean_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        assert mean_ms < 5.0, f"Full agent single-thread step latency unexpectedly high: {mean_ms:.3f} ms"
    finally:
        torch.set_num_threads(prev_threads)
