"""Episode-level dataset splitting utilities to prevent temporal data leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def create_episode_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset at the EPISODE level to prevent temporal correlation leakage.

    In sequential dynamic games, steps t and t+1 within the same run share continuous
    physics states. Randomly splitting steps into train and test leads to artificial
    memorization (leakage). Splitting whole episodes guarantees the model is evaluated
    on completely unseen track sequences.

    Args:
        df: Transition DataFrame containing 'episode_id'.
        train_ratio: Fraction of episodes for training.
        val_ratio: Fraction of episodes for validation.
        test_ratio: Fraction of episodes for held-out testing.
        seed: Random seed for reproducible episode shuffling.

    Returns:
        (train_df, val_df, test_df)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "Ratios must sum to 1.0"

    episode_ids = df["episode_id"].unique()
    rng = np.random.default_rng(seed)
    shuffled_episodes = rng.permutation(episode_ids)

    n_total = len(shuffled_episodes)
    n_train = max(1, int(n_total * train_ratio))
    n_val = max(1, int(n_total * val_ratio))

    train_eps = set(shuffled_episodes[:n_train])
    val_eps = set(shuffled_episodes[n_train : n_train + n_val])
    test_eps = set(shuffled_episodes[n_train + n_val :])

    # Ensure all sets are non-overlapping
    assert len(train_eps.intersection(val_eps)) == 0
    assert len(train_eps.intersection(test_eps)) == 0
    assert len(val_eps.intersection(test_eps)) == 0

    train_df = df[df["episode_id"].isin(train_eps)].copy().reset_index(drop=True)
    val_df = df[df["episode_id"].isin(val_eps)].copy().reset_index(drop=True)
    test_df = df[df["episode_id"].isin(test_eps)].copy().reset_index(drop=True)

    return train_df, val_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save split DataFrames into Parquet files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    paths = {
        "train": out_path / "train.parquet",
        "val": out_path / "val.parquet",
        "test": out_path / "test.parquet",
    }

    train_df.to_parquet(paths["train"], index=False, engine="pyarrow")
    val_df.to_parquet(paths["val"], index=False, engine="pyarrow")
    test_df.to_parquet(paths["test"], index=False, engine="pyarrow")

    print(
        f"Saved splits to {out_path}: "
        f"Train={len(train_df)} transitions ({train_df['episode_id'].nunique()} eps), "
        f"Val={len(val_df)} transitions ({val_df['episode_id'].nunique()} eps), "
        f"Test={len(test_df)} transitions ({test_df['episode_id'].nunique()} eps)"
    )
    return paths
