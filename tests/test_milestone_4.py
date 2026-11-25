"""Unit tests for Milestone 4: Training Pipeline, Dataset Loader, and Evaluation."""

from __future__ import annotations

import sys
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
import torch
from torch.utils.data import DataLoader

from data.dataset import ContrastiveDecisionDataset
from data.splits import create_episode_splits
from models.contrastive_model import SystemOneContrastiveModel
from models.losses import ContrastiveDecisionLoss
from training.evaluation import evaluate_checkpoint
from training.trainer import ContrastiveTrainer


@pytest.fixture
def synthetic_dataframe() -> pd.DataFrame:
    """Create a synthetic DataFrame mimicking TempleRun transition records."""
    np.random.seed(42)
    records = []
    for ep in range(10):
        ep_len = np.random.randint(15, 30)
        for step in range(ep_len):
            obs = np.random.randn(39).astype(np.float32).tolist()
            mask = [True, True, True, True, True, True, True]
            pos = [0]
            hard = [1, 2]
            records.append(
                {
                    "episode_id": ep,
                    "step": step,
                    "policy_type": "test_pol",
                    "action": 0,
                    "action_name": "NOOP",
                    "action_mask": mask,
                    "positive_actions": pos,
                    "hard_negatives": hard,
                    "reward": 1.0,
                    "terminated": step == ep_len - 1,
                    "truncated": False,
                    "outcome": "died" if step == ep_len - 1 else "in_progress",
                    "obs": obs,
                    "next_obs": obs,
                }
            )
    return pd.DataFrame(records)


def test_splits_no_leakage(synthetic_dataframe: pd.DataFrame):
    """Verify that episode-level splitting guarantees zero leakage across splits."""
    train_df, val_df, test_df = create_episode_splits(
        synthetic_dataframe,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=123,
    )

    train_eps = set(train_df["episode_id"].unique())
    val_eps = set(val_df["episode_id"].unique())
    test_eps = set(test_df["episode_id"].unique())

    # Strictly mutually disjoint
    assert len(train_eps.intersection(val_eps)) == 0, "Train and Val share episodes!"
    assert len(train_eps.intersection(test_eps)) == 0, "Train and Test share episodes!"
    assert len(val_eps.intersection(test_eps)) == 0, "Val and Test share episodes!"

    # Total covers all transitions
    assert len(train_df) + len(val_df) + len(test_df) == len(synthetic_dataframe)


def test_contrastive_dataset_loader(synthetic_dataframe: pd.DataFrame):
    """Verify tensor formatting, shapes, and DataLoader batching."""
    dataset = ContrastiveDecisionDataset(synthetic_dataframe)
    assert len(dataset) == len(synthetic_dataframe)

    sample = dataset[0]
    assert sample["state"].shape == (39,)
    assert sample["state"].dtype == torch.float32
    assert sample["action_mask"].shape == (7,)
    assert sample["action_mask"].dtype == torch.bool
    assert sample["positive_mask"].shape == (7,)
    assert sample["positive_mask"].dtype == torch.bool
    assert sample["hard_negative_mask"].shape == (7,)
    assert sample["hard_negative_mask"].dtype == torch.bool
    assert sample["executed_action"].dtype == torch.long
    assert sample["reward"].dtype == torch.float32

    # Check DataLoader batching
    loader = DataLoader(dataset, batch_size=16, shuffle=False)
    batch = next(iter(loader))
    assert batch["state"].shape == (16, 39)
    assert batch["action_mask"].shape == (16, 7)
    assert batch["positive_mask"].shape == (16, 7)
    assert batch["hard_negative_mask"].shape == (16, 7)


def test_trainer_fit_and_metrics(synthetic_dataframe: pd.DataFrame, tmp_path: Path):
    """Test full trainer execution, loss reduction, and checkpoint creation."""
    train_df, val_df, _ = create_episode_splits(synthetic_dataframe, train_ratio=0.7, val_ratio=0.3, test_ratio=0.0)

    train_loader = DataLoader(ContrastiveDecisionDataset(train_df), batch_size=16, shuffle=True)
    val_loader = DataLoader(ContrastiveDecisionDataset(val_df), batch_size=16, shuffle=False)

    model = SystemOneContrastiveModel(state_dim=39, num_actions=7, embedding_dim=16)
    loss_fn = ContrastiveDecisionLoss(margin=0.5, hard_negative_weight=0.5)

    trainer = ContrastiveTrainer(model=model, loss_fn=loss_fn, lr=1e-2, device="cpu")

    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=3,
        checkpoint_dir=tmp_path / "ckpts",
        verbose=False,
    )

    assert len(history) == 3
    for record in history:
        assert "train_loss" in record
        assert "val_loss" in record
        assert 0.0 <= record["val_acc"] <= 1.0
        assert 0.0 <= record["val_avoid_hard_neg"] <= 1.0

    # Verify best checkpoint exists and contains valid keys
    best_ckpt = tmp_path / "ckpts" / "best_model.pt"
    assert best_ckpt.exists()
    ckpt_data = torch.load(str(best_ckpt), map_location="cpu")
    assert "model_state_dict" in ckpt_data
    assert "optimizer_state_dict" in ckpt_data
    assert "val_loss" in ckpt_data


def test_evaluation_pipeline(synthetic_dataframe: pd.DataFrame, tmp_path: Path):
    """Test evaluate_checkpoint functionality on synthetic data."""
    model = SystemOneContrastiveModel(state_dim=39, num_actions=7, embedding_dim=16)
    ckpt_path = tmp_path / "dummy_model.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    test_parquet = tmp_path / "test.parquet"
    synthetic_dataframe.to_parquet(test_parquet, index=False)

    results = evaluate_checkpoint(
        checkpoint_path=ckpt_path,
        test_path=test_parquet,
        batch_size=16,
        benchmark_latency=True,
    )

    assert "accuracy_top1" in results
    assert 0.0 <= results["accuracy_top1"] <= 1.0
    assert "hard_negative_rate" in results
    assert 0.0 <= results["hard_negative_rate"] <= 1.0
    assert results["validity_rate"] == 1.0  # Physical validity should be 100%
    assert "scenario_breakdown" in results
    assert "junction_turn" in results["scenario_breakdown"]
    assert "must_jump" in results["scenario_breakdown"]
    assert "must_slide" in results["scenario_breakdown"]
    assert "straight_track" in results["scenario_breakdown"]
    assert "latency_cpu_ms" in results
    assert results["latency_cpu_ms"]["mean"] > 0
    assert results["latency_cpu_ms"]["throughput_steps_per_sec"] > 0
