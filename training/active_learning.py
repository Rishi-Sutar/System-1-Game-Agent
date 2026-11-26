"""Stage 3: Active Feedback Fine-Tuning with Mined Failure Cases."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.dataset import ContrastiveDecisionDataset
from models.contrastive_model import SystemOneContrastiveModel
from models.losses import ContrastiveDecisionLoss
from training.trainer import ContrastiveTrainer
from training.weighted_sampler import build_weighted_sampler


def run_stage3_feedback_finetuning(
    base_train_path: str | Path = "data/splits/train.parquet",
    val_path: str | Path = "data/splits/val.parquet",
    mined_failures_path: str | Path = "data/processed/mined_failures.parquet",
    stage2_checkpoint: str | Path = "checkpoints/stage2_hard_neg.pt",
    output_dir: str | Path = "checkpoints",
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-4,
    margin: float = 0.6,
    hard_negative_weight: float = 1.2,
    use_weighted_sampler: bool = True,
    max_sampler_weight: float = 6.0,
    early_stopping_patience: int | None = 3,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[SystemOneContrastiveModel, list[dict]]:
    """Execute Stage 3: Active Learning Fine-Tuning using Gameplay Feedback.

    Merges the original training pool with mined failure edge cases and applies
    elevated margin ranking (margin=0.6, weight=1.2) with a conservative learning
    rate (1e-4) to suppress fatal mistakes discovered during live gameplay.
    """
    torch.manual_seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and merge datasets
    base_df = pd.read_parquet(base_train_path)
    mined_path = Path(mined_failures_path)
    if mined_path.exists():
        mined_df = pd.read_parquet(mined_path)
        combined_train = pd.concat([base_df, mined_df], ignore_index=True)
        if verbose:
            print(f"Merged {len(mined_df)} mined failure records with {len(base_df)} base transitions.")
    else:
        combined_train = base_df
        if verbose:
            print(f"Mined failure file {mined_path} not found. Training on base set ({len(base_df)} transitions).")

    train_dataset = ContrastiveDecisionDataset(combined_train)
    val_dataset = ContrastiveDecisionDataset(val_path)

    if use_weighted_sampler:
        sampler, _, _ = build_weighted_sampler(train_dataset, max_weight=max_sampler_weight, seed=seed)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 2. Load Stage 2 checkpoint
    stage2_file = Path(stage2_checkpoint)
    if not stage2_file.exists():
        raise FileNotFoundError(f"Stage 2 checkpoint not found at: {stage2_file}")

    checkpoint = torch.load(str(stage2_file), map_location="cpu")
    state_dict = checkpoint["model_state_dict"]
    emb_dim = state_dict["action_encoder.projection.3.weight"].shape[0]

    model = SystemOneContrastiveModel(state_dim=39, num_actions=7, embedding_dim=emb_dim)
    model.load_state_dict(state_dict)

    if verbose:
        print("=" * 70)
        print("STAGE 3: ACTIVE FEEDBACK FINE-TUNING")
        print(f"Total Training Samples: {len(train_dataset)}")
        print(f"Hyperparameters: epochs={epochs}, lr={lr}, margin={margin}, hard_wt={hard_negative_weight}")
        print("=" * 70)

    # 3. High-margin loss
    loss_fn = ContrastiveDecisionLoss(margin=margin, hard_negative_weight=hard_negative_weight)

    # 4. Trainer with conservative fine-tuning learning rate
    trainer = ContrastiveTrainer(
        model=model,
        loss_fn=loss_fn,
        lr=lr,
        weight_decay=1e-4,
        device="cpu",
    )

    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        checkpoint_dir=out_dir / "stage3",
        early_stopping_patience=early_stopping_patience,
        verbose=verbose,
    )

    stage3_ckpt = out_dir / "stage3_feedback.pt"
    best_stage3 = out_dir / "stage3" / "best_model.pt"
    if best_stage3.exists():
        import shutil
        shutil.copyfile(best_stage3, stage3_ckpt)
        if verbose:
            print(f"\nStage 3 Best Checkpoint saved to: {stage3_ckpt}")

    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3 Active Feedback Fine-Tuning")
    parser.add_argument("--base-train", type=str, default="data/splits/train.parquet")
    parser.add_argument("--val-path", type=str, default="data/splits/val.parquet")
    parser.add_argument("--mined-failures", type=str, default="data/processed/mined_failures.parquet")
    parser.add_argument("--stage2-ckpt", type=str, default="checkpoints/stage2_hard_neg.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    run_stage3_feedback_finetuning(
        base_train_path=args.base_train,
        val_path=args.val_path,
        mined_failures_path=args.mined_failures,
        stage2_checkpoint=args.stage2_ckpt,
        output_dir=args.out_dir,
        epochs=args.epochs,
        lr=args.lr,
    )

