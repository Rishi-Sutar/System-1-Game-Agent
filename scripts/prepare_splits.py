"""Script to split transition dataset into train, validation, and test sets without episode leakage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from data.splits import create_episode_splits, save_splits


def main():
    parser = argparse.ArgumentParser(description="Create episode-level train/val/test splits.")
    parser.add_argument(
        "--input",
        type=str,
        default="data/processed/train_pool.parquet",
        help="Path to input transition parquet dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/splits",
        help="Directory to save train.parquet, val.parquet, test.parquet.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file {input_path} does not exist.")
        sys.exit(1)

    print(f"Loading transitions from {input_path}...")
    df = pd.read_parquet(input_path)
    print(f"Total transitions: {len(df)} across {df['episode_id'].nunique()} unique episodes.")

    train_df, val_df, test_df = create_episode_splits(
        df=df,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    save_splits(train_df, val_df, test_df, output_dir=args.output_dir)
    print("Splits successfully generated.")


if __name__ == "__main__":
    main()
