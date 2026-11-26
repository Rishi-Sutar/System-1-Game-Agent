"""Stage 2: Hard Negative Fine-Tuning for System 1 Model."""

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
from training.weighted_sampler import build_weighted_sampler


def run_stage2_hard_negative_training(
    train_path: str | Path = "data/splits/train.parquet",
    val_path: str | Path = "data/splits/val.parquet",
    stage1_checkpoint: str | Path = "checkpoints/stage1_best.pt",
    output_dir: str | Path = "checkpoints",
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    margin: float = 0.5,
    hard_negative_weight: float = 1.0,
    use_weighted_sampler: bool = True,
    max_sampler_weight: float = 6.0,
    early_stopping_patience: int | None = 4,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[SystemOneContrastiveModel, list[dict[str, Any]]]:
    """Execute Stage 2 Hard Negative Fine-Tuning.

    In Stage 2, the model weights are initialized from Stage 1.
    The objective is to enforce strong contrastive separation against catastrophic
    mistakes (e.g. jumping on a slide obstacle, turning off-junction, or failing to turn).

    We increase the hard negative loss weight (w_hard = 1.0) and enforce a larger margin
    (gamma = 0.5), with a reduced learning rate (3e-4) to refine boundaries without
    disrupting the learned positive representations.
    """
    torch.manual_seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage1_path = Path(stage1_checkpoint)
    if not stage1_path.exists():
        raise FileNotFoundError(f"Stage 1 checkpoint not found at: {stage1_path}. Run pretraining first.")

    if verbose:
        print("=" * 70)
        print("STAGE 2: HARD NEGATIVE CONTRASTIVE FINE-TUNING")
        print(f"Loading Stage 1 weights from: {stage1_path}")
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
        sampler, _, _ = build_weighted_sampler(train_dataset, max_weight=max_sampler_weight, seed=seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=False,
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

    # 2. Model Initialization and Weight Loading
    model = SystemOneContrastiveModel(
        state_dim=39,
        num_actions=7,
        embedding_dim=32,
        initial_temperature=0.07,
        learnable_temperature=True,
    )

    checkpoint = torch.load(str(stage1_path), map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    if verbose:
        print(f"Loaded Stage 1 weights (Trained for {checkpoint.get('epoch', '?')} epochs, Val Loss: {checkpoint.get('val_loss', 0.0):.4f})")

    # 3. Stage 2 Loss with elevated hard negative penalty
    loss_fn = ContrastiveDecisionLoss(
        margin=margin,
        hard_negative_weight=hard_negative_weight,
    )

    # 4. Trainer with reduced learning rate for fine-tuning
    trainer = ContrastiveTrainer(
        model=model,
        loss_fn=loss_fn,
        lr=lr,
        weight_decay=weight_decay,
        device="cpu",
    )

    # 5. Training loop with early stopping
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        checkpoint_dir=out_dir / "stage2",
        early_stopping_patience=early_stopping_patience,
        verbose=verbose,
    )

    # Save dedicated Stage 2 checkpoint
    stage2_ckpt = out_dir / "stage2_hard_neg.pt"
    best_stage2 = out_dir / "stage2" / "best_model.pt"
    if best_stage2.exists():
        import shutil
        shutil.copyfile(best_stage2, stage2_ckpt)
        if verbose:
            best_val = min(history, key=lambda h: h["val_loss"])
            print(f"\nStage 2 Best Checkpoint saved to: {stage2_ckpt} (epoch={best_val['epoch']})")
            print(f"Best Val Per-Action Positive Accuracy: { {k: round(v*100, 1) for k, v in best_val['val_per_action_acc'].items()} }")

    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2 Hard Negative Training")
    parser.add_argument("--train-path", type=str, default="data/splits/train.parquet")
    parser.add_argument("--val-path", type=str, default="data/splits/val.parquet")
    parser.add_argument("--stage1-ckpt", type=str, default="checkpoints/stage1_best.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-weighted-sampler", action="store_true")
    parser.add_argument("--max-sampler-weight", type=float, default=6.0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    run_stage2_hard_negative_training(
        train_path=args.train_path,
        val_path=args.val_path,
        stage1_checkpoint=args.stage1_ckpt,
        output_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_weighted_sampler=not args.no_weighted_sampler,
        max_sampler_weight=args.max_sampler_weight,
        early_stopping_patience=args.patience,
    )
