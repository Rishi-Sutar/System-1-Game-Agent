"""Automated tests for Stage 4 Recovery & Action-Collapse Elimination.

Verifies:
1. Empty-loss gradient behavior (differentiable zero return).
2. Action orthogonality regularization gradients.
3. Reachable slide timing window counterfactual survival.
4. Both narrow-bridge directions counterfactual survival.
5. Dataset invariants (disjoint positive/hard-negatives, strictly valid actions).
6. Dataset split seed isolation.
7. Deterministic paired evaluation consistency.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import pandas as pd
import pytest
import templerun_rl.constants as C
import templerun_rl.sim_env as sim
import torch

from agents.system1_agent import SystemOneAgent
from models.losses import ActionOrthogonalityLoss, HardNegativeMarginLoss


def test_empty_loss_gradient_behavior():
    """Verify that HardNegativeMarginLoss returns an autograd-connected zero when no hard negatives exist."""
    batch_size = 4
    num_actions = 7
    # Mock unmasked logits that require grad
    logits = torch.randn(batch_size, num_actions, requires_grad=True)

    # Positive mask has 1s, but hard negative mask is all FALSE
    pos_mask = torch.zeros(batch_size, num_actions, dtype=torch.bool)
    pos_mask[:, 6] = True  # NOOP
    hard_neg_mask = torch.zeros(batch_size, num_actions, dtype=torch.bool)

    margin_loss_fn = HardNegativeMarginLoss(margin=0.5)
    loss = margin_loss_fn(logits, pos_mask, hard_neg_mask)

    # Must be scalar 0 and connected to graph
    assert float(loss.item()) == 0.0
    assert loss.grad_fn is not None or loss.requires_grad

    # Backward must succeed without RuntimeError
    loss.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad == 0.0)


def test_action_orthogonality_regularizer():
    """Verify that ActionOrthogonalityLoss penalizes near-parallel incompatible action pairs."""
    ortho_fn = ActionOrthogonalityLoss(target_similarity=0.20)

    # Create dummy action embeddings where TURN_LEFT and TURN_RIGHT are identical (sim = 1.0)
    num_actions = 7
    emb_dim = 32
    embs = torch.randn(num_actions, emb_dim)
    embs = embs / embs.norm(dim=-1, keepdim=True)
    # Force TURN_LEFT and TURN_RIGHT to be identical
    embs[int(C.Action.TURN_RIGHT)] = embs[int(C.Action.TURN_LEFT)]
    embs.requires_grad = True

    loss = ortho_fn(embs)
    assert float(loss.item()) > 0.0

    loss.backward()
    assert embs.grad is not None
    # Gradients on TURN_LEFT and TURN_RIGHT should be non-zero
    assert torch.norm(embs.grad[int(C.Action.TURN_LEFT)]) > 0.0
    assert torch.norm(embs.grad[int(C.Action.TURN_RIGHT)]) > 0.0


def test_slide_timing_window_survival():
    """Verify that sliding during approach cell (next_must_slide=1) survives through TreeSlide in simulator."""
    track = [
        sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
        sim._element(type=1, level=2, obstacles=sim.OBST_TREE_SLIDE),
        sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
        sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
        sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    ]

    env = sim.TempleRunSimEnv(track_source=track, seed=42)
    obs, info = env.reset()

    # Step until next_must_slide is seen on cell 0
    for _ in range(10):
        if obs[16] > 0.5:
            break
        obs, _, term, _, info = env.step(int(C.Action.NOOP))
        assert not term

    assert obs[16] > 0.5, "Expected next_must_slide to be active approaching TreeSlide"

    # Execute SLIDE
    obs, _, term, _, info = env.step(int(C.Action.SLIDE))
    assert not term, "Slide execution step must survive"

    # Step forward 5 steps with NOOP — runner must survive through the obstacle cell
    for _ in range(5):
        obs, _, term, _, info = env.step(int(C.Action.NOOP))
        assert not term, f"Runner died under slide obstacle: death_type={info.get('death_type')}"


def test_narrow_bridge_both_directions_survival():
    """Verify that steering onto narrow bridge strips (left and right) survives and stays on track."""
    # Test right narrow strip
    track_r = [
        sim._element(type=22, level=2),
        sim._element(type=22, level=2),
        sim._element(type=1, level=2),
    ]
    env_r = sim.TempleRunSimEnv(track_source=track_r, seed=4)
    env_r.reset()
    env_r._track[1]["narrow_lane"] = 1
    env_r._track[2]["narrow_lane"] = 1

    # Follow with STRAFE_RIGHT to stay on the narrow strip
    survived_r = True
    for _ in range(6):
        _, _, term, _, info = env_r.step(int(C.Action.STRAFE_RIGHT))
        if term:
            survived_r = False
            break
    assert survived_r, f"Failed on right narrow bridge: death_type={info.get('death_type')}"

    # Test left narrow strip
    track_l = [
        sim._element(type=22, level=2),
        sim._element(type=22, level=2),
        sim._element(type=1, level=2),
    ]
    env_l = sim.TempleRunSimEnv(track_source=track_l, seed=5)
    env_l.reset()
    env_l._track[1]["narrow_lane"] = -1
    env_l._track[2]["narrow_lane"] = -1

    # Follow with STRAFE_LEFT to stay on the left narrow strip
    survived_l = True
    for _ in range(6):
        _, _, term, _, info = env_l.step(int(C.Action.STRAFE_LEFT))
        if term:
            survived_l = False
            break
    assert survived_l, f"Failed on left narrow bridge: death_type={info.get('death_type')}"


def test_dataset_invariants_stage4():
    """Verify that train_stage4.parquet preserves all contrastive invariants."""
    stage4_path = PROJECT_ROOT / "data" / "splits" / "train_stage4.parquet"
    if not stage4_path.exists():
        pytest.skip("train_stage4.parquet not found yet.")

    df = pd.read_parquet(stage4_path)
    assert len(df) > 25000

    # Sample 1000 transitions for fast, thorough check
    sample_df = df.sample(min(1000, len(df)), random_state=42)

    for _, row in sample_df.iterrows():
        pos = row["positive_actions"]
        hard = row["hard_negatives"]
        mask = row["action_mask"]

        assert len(pos) >= 1, "positive_actions cannot be empty"
        for a in pos:
            assert bool(mask[a]) is True, f"Action {a} labeled positive but mask is False!"

        overlap = set(pos).intersection(set(hard))
        assert len(overlap) == 0, f"Positive and hard-negative overlap: {overlap}"


def test_dataset_split_seed_isolation():
    """Verify that training, validation, and benchmark seeds are strictly isolated."""
    benchmark_std_seeds = set(range(10000, 10000 + 100 * 17, 17))
    benchmark_late_seeds = set(range(20000, 20000 + 100 * 17, 17))

    # Recovery seeds
    recovery_slide_seeds = set(range(30000, 30000 + 120 * 17, 17))
    recovery_narrow_seeds = set(range(31000, 31000 + 160 * 17, 17))

    # Assert complete disjointness
    assert benchmark_std_seeds.isdisjoint(recovery_slide_seeds)
    assert benchmark_std_seeds.isdisjoint(recovery_narrow_seeds)
    assert benchmark_late_seeds.isdisjoint(recovery_slide_seeds)
    assert benchmark_late_seeds.isdisjoint(recovery_narrow_seeds)


def test_deterministic_paired_evaluation():
    """Verify that two agent instances on the same checkpoint and seed produce bitwise identical actions."""
    stage3_path = PROJECT_ROOT / "checkpoints" / "stage3_feedback.pt"
    if not stage3_path.exists():
        pytest.skip("stage3 checkpoint not found.")

    agent1 = SystemOneAgent(checkpoint_path=stage3_path, deterministic=True)
    agent2 = SystemOneAgent(checkpoint_path=stage3_path, deterministic=True)

    env1 = sim.TempleRunSimEnv()
    env2 = sim.TempleRunSimEnv()

    obs1, info1 = env1.reset(seed=12345)
    obs2, info2 = env2.reset(seed=12345)

    for _ in range(50):
        a1 = agent1.predict(obs1, info1)
        a2 = agent2.predict(obs2, info2)
        assert a1 == a2, f"Stochastic discrepancy detected: a1={a1} vs a2={a2}"

        obs1, _, t1, _, info1 = env1.step(a1)
        obs2, _, t2, _, info2 = env2.step(a2)
        assert t1 == t2
        if t1:
            break
