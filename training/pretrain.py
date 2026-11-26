"""Stage 1: Foundational Contrastive Pretraining for System 1 Model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from data.dataset import ContrastiveDecisionDataset
from models.contrastive_model import SystemOneContrastiveModel
from models.losses import ContrastiveDecisionLoss
from training.trainer import ContrastiveTrainer
from training.weighted_sampler import build_weighted_sampler, summarize_sampled_indices


def run_stage1_pretraining(
    train_path: str | Path = "data/splits/train.parquet",
    val_path: str | Path = "data/splits/val.parquet",
    output_dir: str | Path = "checkpoints",
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    margin: float = 0.3,
    hard_negative_weight: float = 0.2,
    use_weighted_sampler: bool = True,
    max_sampler_weight: float = 6.0,
    early_stopping_patience: int | None = 5,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[SystemOneContrastiveModel, list[dict[str, Any]]]:
    """Execute Stage 1 Contrastive Pretraining.

    In Stage 1, the dual encoders learn to project game states and action IDs
    into a joint 32-dimensional embedding space where safe/optimal actions
    have high cosine similarity with the current state.

    The loss focuses heavily on InfoNCE (80-90% weight), with mild hard negative
    margin separation.
    """
    torch.manual_seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 70)
        print("STAGE 1: FOUNDATIONAL CONTRASTIVE PRETRAINING")
        print(f"Loading data: train={train_path}, val={val_path}")
        print(
            f"Hyperparameters: epochs={epochs}, batch_size={batch_size}, lr={lr}, "
            f"margin={margin}, hard_wt={hard_negative_weight}, "
            f"weighted_sampler={use_weighted_sampler} (cap={max_sampler_weight}), "
            f"patience={early_stopping_patience}"
        )
        print("=" * 70)

    # 1. Datasets & Loaders
    train_dataset = ContrastiveDecisionDataset(train_path)
    val_dataset = ContrastiveDecisionDataset(val_path)

    if use_weighted_sampler:
        sampler, _weights, sampler_meta = build_weighted_sampler(
            train_dataset,
            max_weight=max_sampler_weight,
            seed=seed,
        )
        sampled_indices = list(sampler)
        sample_report = summarize_sampled_indices(sampled_indices, train_dataset.positive_masks)
        # Re-create fresh generator sampler so training iteration begins identically at step 0
        sampler, _, _ = build_weighted_sampler(train_dataset, max_weight=max_sampler_weight, seed=seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=False,
        )
        if verbose:
            print(f"Sampler raw positive counts   : {sampler_meta['raw_positive_counts']}")
            print(f"Sampler action weights        : {sampler_meta['action_weights']}")
            print(f"Sampler epoch positive shares : {sample_report['sampled_positive_shares']}")
            print(
                f"Sampler replacement diagnostics: unique_coverage={sample_report['unique_coverage_ratio']*100:.1f}%, "
                f"duplication_factor={sample_report['duplication_factor']:.2f}x"
            )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    if verbose:
        print(f"Dataset sizes: Train = {len(train_dataset)} samples, Val = {len(val_dataset)} samples")

    # 2. Model Initialization (Scratch initialization, pure CPU; architecture preserved)
    model = SystemOneContrastiveModel(
        state_dim=39,
        num_actions=7,
        embedding_dim=32,
        initial_temperature=0.07,
        learnable_temperature=True,
    )

    # 3. Composite Loss with Stage 1 weighting
    loss_fn = ContrastiveDecisionLoss(
        margin=margin,
        hard_negative_weight=hard_negative_weight,
    )

    # 4. Trainer
    trainer = ContrastiveTrainer(
        model=model,
        loss_fn=loss_fn,
        lr=lr,
        weight_decay=weight_decay,
        device="cpu",
    )

    # 5. Training loop with validation checkpointing & early stopping
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        checkpoint_dir=out_dir / "stage1",
        early_stopping_patience=early_stopping_patience,
        verbose=verbose,
    )

    # Save dedicated Stage 1 checkpoint
    stage1_ckpt = out_dir / "stage1_best.pt"
    best_stage1 = out_dir / "stage1" / "best_model.pt"
    if best_stage1.exists():
        import shutil
        shutil.copyfile(best_stage1, stage1_ckpt)
        if verbose:
            best_val = min(history, key=lambda h: h["val_loss"])
            print(f"\nStage 1 Best Checkpoint saved to: {stage1_ckpt} (epoch={best_val['epoch']})")
            print(f"Best Val Per-Action Positive Accuracy: { {k: round(v*100, 1) for k, v in best_val['val_per_action_acc'].items()} }")

    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 1 Pretraining")
    parser.add_argument("--train-path", type=str, default="data/splits/train.parquet")
    parser.add_argument("--val-path", type=str, default="data/splits/val.parquet")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-weighted-sampler", action="store_true")
    parser.add_argument("--max-sampler-weight", type=float, default=6.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    run_stage1_pretraining(
        train_path=args.train_path,
        val_path=args.val_path,
        output_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_weighted_sampler=not args.no_weighted_sampler,
        max_sampler_weight=args.max_sampler_weight,
        early_stopping_patience=args.patience,
    )
