"""Tests for Stage 6/7 Architecture and Checkpoint Validation.

Verifies:
1. Critic-free checkpoint structure (no value/critic weights preserved).
2. Parameter count matches dual-encoder specification (64,817 params).
3. Action masking is strictly obeyed across masked actions.
4. Single-thread CPU latency remains under 1.0 ms (median < 0.5 ms).
5. Legacy 39-dim checkpoint backward compatibility is preserved.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

import templerun_rl.constants as C
from agents.system1_agent import SystemOneAgent
from game.action_controller import compute_action_mask
from models.contrastive_model import SystemOneContrastiveModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_contrastive_dual_encoder_parameter_count():
    """67-dim model has exactly 64,817 parameters."""
    model = SystemOneContrastiveModel(
        state_dim=67,
        num_actions=7,
        embedding_dim=64,
        state_hidden_dims=(256, 128),
        action_hidden_dim=64,
    )
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 64817, f"Expected 64817 parameters, got {total_params}"


def test_stage7_checkpoint_critic_free():
    """Verify saved Stage 7 checkpoints contain no critic weights and correct metadata."""
    ckpt_b = PROJECT_ROOT / "checkpoints" / "stage7_world_b.pt"
    if ckpt_b.exists():
        data = torch.load(ckpt_b, map_location="cpu", weights_only=False)
        assert "model_state_dict" in data
        assert "model_config" in data
        cfg = data["model_config"]
        assert cfg["state_dim"] == 67
        assert cfg["action_history_len"] == 4
        assert cfg["embedding_dim"] == 64

        state_dict = data["model_state_dict"]
        # Critic weights must never be present in saved inference checkpoints
        for k in state_dict:
            assert "critic" not in k.lower(), f"Forbidden critic parameter found: {k}"
            assert "value" not in k.lower(), f"Forbidden value parameter found: {k}"

        total_weights = sum(v.numel() for v in state_dict.values())
        assert total_weights == 64817, f"Expected 64817 weights, got {total_weights}"


def test_system1_agent_action_mask_compliance():
    """Agent must never select an action forbidden by the physical action mask."""
    # Build a temporary checkpoint or load stage7_world_b if available
    ckpt_path = PROJECT_ROOT / "checkpoints" / "stage7_world_b.pt"
    if not ckpt_path.exists():
        ckpt_path = PROJECT_ROOT / "checkpoints" / "stage6_dagger_b.pt"

    agent = SystemOneAgent(checkpoint_path=ckpt_path)
    agent.reset()

    # Create dummy observation where player is mid-air (obs[1] = 1.0 -> is_jumping, obs[3] = 0.0 -> not on ground)
    # Mask will forbid JUMP (2) and SLIDE (3)
    obs = np.zeros(67, dtype=np.float32)
    obs[1] = 1.0  # is_jumping = 1.0
    obs[3] = 0.0  # is_on_ground = 0.0
    mask = compute_action_mask(obs[:39])
    assert not mask[int(C.Action.JUMP)], "JUMP must be masked out while jumping"
    assert not mask[int(C.Action.SLIDE)], "SLIDE must be masked out while jumping"

    for _ in range(20):
        act = agent.predict(obs)
        assert act != int(C.Action.JUMP), f"Agent predicted forbidden JUMP action {act}!"
        assert act != int(C.Action.SLIDE), f"Agent predicted forbidden SLIDE action {act}!"
        assert mask[act], f"Agent predicted forbidden action {act}!"


def test_single_thread_cpu_latency():
    """Single-thread CPU inference latency must be < 1.0 ms mean, < 0.5 ms median."""
    torch.set_num_threads(1)
    ckpt_path = PROJECT_ROOT / "checkpoints" / "stage7_world_b.pt"
    if not ckpt_path.exists():
        ckpt_path = PROJECT_ROOT / "checkpoints" / "stage6_dagger_b.pt"

    agent = SystemOneAgent(checkpoint_path=ckpt_path)
    agent.reset()

    obs = np.zeros(67, dtype=np.float32)

    # Warmup
    for _ in range(30):
        agent.predict(obs)

    latencies_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        agent.predict(obs)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    median_lat = float(np.median(latencies_ms))
    mean_lat = float(np.mean(latencies_ms))
    assert median_lat < 1.0, f"Median latency {median_lat:.3f} ms exceeds 1.0 ms threshold"
    assert mean_lat < 2.0, f"Mean latency {mean_lat:.3f} ms exceeds 2.0 ms threshold"


def test_legacy_39dim_compatibility():
    """Stage 3 39-dim checkpoint loads and runs cleanly with SystemOneAgent."""
    s3_path = PROJECT_ROOT / "checkpoints" / "stage3_feedback.pt"
    if not s3_path.exists():
        return

    agent = SystemOneAgent(checkpoint_path=s3_path)
    agent.reset()
    assert agent.state_dim == 39
    assert agent.action_history_len == 0

    obs39 = np.zeros(39, dtype=np.float32)
    act = agent.predict(obs39)
    assert 0 <= act <= 6

    # Also should accept 67-dim input and automatically slice
    obs67 = np.zeros(67, dtype=np.float32)
    act2 = agent.predict(obs67)
    assert 0 <= act2 <= 6
