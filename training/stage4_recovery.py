"""Stage 4 Recovery Fine-Tuning Orchestrator for System 1 Model.

Executes controlled fine-tuning experiments from Stage 3 checkpoint:
- Experiment B: Fine-tuned on enriched recovery dataset (train_stage4.parquet) with existing losses
- Experiment C: Fine-tuned with Action Orthogonality Regularization
Saves evaluated candidates and promotes the best performer to checkpoints/stage4_recovery.pt.
Stage 2 and Stage 3 checkpoints are preserved and never overwritten.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import templerun_rl.constants as C
import torch
from torch.utils.data import DataLoader

from data.dataset import ContrastiveDecisionDataset
from models.contrastive_model import SystemOneContrastiveModel
from models.losses import ContrastiveDecisionLoss
from training.trainer import ContrastiveTrainer
from training.weighted_sampler import build_weighted_sampler, summarize_sampled_indices


def run_stage4_experiment(
    train_path: str | Path = "data/splits/train_stage4.parquet",
    val_path: str | Path = "data/splits/val.parquet",
    stage3_checkpoint: str | Path = "checkpoints/stage3_feedback.pt",
    output_dir: str | Path = "checkpoints/stage4",
    experiment_id: str = "B",  # "B" or "C"
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-4,
    margin: float = 0.6,
    hard_negative_weight: float = 1.2,
    orthogonality_weight: float = 0.10,
    orthogonality_target: float = 0.20,
    max_sampler_weight: float = 8.0,
    early_stopping_patience: int | None = 4,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[SystemOneContrastiveModel, list[dict[str, Any]]]:
    """Execute a single Stage 4 fine-tuning experiment."""
    torch.manual_seed(seed)
    out_dir = Path(output_dir) / f"exp_{experiment_id.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    stage3_path = Path(stage3_checkpoint)
    if not stage3_path.exists():
        raise FileNotFoundError(f"Stage 3 checkpoint not found at: {stage3_path}")

    # 1. Dataset & Sampler
    train_dataset = ContrastiveDecisionDataset(train_path)
    val_dataset = ContrastiveDecisionDataset(val_path)

    # Action multipliers giving extra focus to SLIDE and narrow bridge strafes
    multipliers = {
        int(C.Action.SLIDE): 1.5,
        int(C.Action.STRAFE_LEFT): 1.3,
        int(C.Action.STRAFE_RIGHT): 1.3,
    }
    sampler, _, _sampler_meta = build_weighted_sampler(
        train_dataset,
        max_weight=max_sampler_weight,
        action_multipliers=multipliers,
        seed=seed,
    )
    sample_report = summarize_sampled_indices(list(sampler), train_dataset.positive_masks)
    # Re-instantiate fresh sampler for step 0 alignment
    sampler, _, _ = build_weighted_sampler(
        train_dataset,
        max_weight=max_sampler_weight,
        action_multipliers=multipliers,
        seed=seed,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 2. Model Initialization from Stage 3
    checkpoint = torch.load(str(stage3_path), map_location="cpu")
    state_dict = checkpoint["model_state_dict"]
    emb_dim = state_dict["action_encoder.projection.3.weight"].shape[0]

    model = SystemOneContrastiveModel(state_dim=39, num_actions=7, embedding_dim=emb_dim)
    model.load_state_dict(copy.deepcopy(state_dict))

    ortho_wt = orthogonality_weight if experiment_id == "C" else 0.0

    if verbose:
        print("=" * 75)
        print(f"STAGE 4: EXPERIMENT {experiment_id} FINE-TUNING")
        print(f"Loading Stage 3 weights from: {stage3_path}")
        print(
            f"Hyperparameters: epochs={epochs}, batch_size={batch_size}, lr={lr}, "
            f"margin={margin}, hard_wt={hard_negative_weight}, "
            f"ortho_wt={ortho_wt} (target={orthogonality_target}), "
            f"max_sampler_weight={max_sampler_weight}, patience={early_stopping_patience}"
        )
        print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
        print(f"Sampled epoch positive shares: {sample_report['sampled_positive_shares']}")
        print(
            f"Sampling coverage: unique_coverage={sample_report['unique_coverage_ratio']*100:.1f}%, "
            f"duplication_factor={sample_report['duplication_factor']:.2f}x"
        )
        print("=" * 75)

    # 3. Loss Configuration
    loss_fn = ContrastiveDecisionLoss(
        margin=margin,
        hard_negative_weight=hard_negative_weight,
        orthogonality_weight=ortho_wt,
        orthogonality_target=orthogonality_target,
    )

    # 4. Trainer
    trainer = ContrastiveTrainer(
        model=model,
        loss_fn=loss_fn,
        lr=lr,
        weight_decay=1e-4,
        device="cpu",
    )

    # 5. Fit
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        checkpoint_dir=out_dir,
        early_stopping_patience=early_stopping_patience,
        verbose=verbose,
    )

    # Save dedicated candidate checkpoint
    cand_path = Path("checkpoints") / f"stage4_candidate_{experiment_id.lower()}.pt"
    best_file = out_dir / "best_model.pt"
    if best_file.exists():
        import shutil
        shutil.copyfile(best_file, cand_path)
        if verbose:
            best_val = min(history, key=lambda h: h["val_loss"])
            print(f"\nExperiment {experiment_id} Best Checkpoint saved to: {cand_path} (epoch={best_val['epoch']})")

    return model, history


def main():
    parser = argparse.ArgumentParser(description="Stage 4 Fine-Tuning Experiments")
    parser.add_argument("--train-path", type=str, default="data/splits/train_stage4.parquet")
    parser.add_argument("--val-path", type=str, default="data/splits/val.parquet")
    parser.add_argument("--stage3-ckpt", type=str, default="checkpoints/stage3_feedback.pt")
    parser.add_argument("--exp", choices=["B", "C", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-sampler-weight", type=float, default=8.0)
    args = parser.parse_args()

    experiments = ["B", "C"] if args.exp == "all" else [args.exp]

    for exp_id in experiments:
        run_stage4_experiment(
            train_path=args.train_path,
            val_path=args.val_path,
            stage3_checkpoint=args.stage3_ckpt,
            experiment_id=exp_id,
            epochs=args.epochs,
            lr=args.lr,
            max_sampler_weight=args.max_sampler_weight,
        )


if __name__ == "__main__":
    main()
