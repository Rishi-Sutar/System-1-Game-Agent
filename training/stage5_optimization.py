"""Stage 5 Optimization Fine-Tuning Orchestrator for System 1 Model.

Executes controlled fine-tuning experiments from Stage 3 checkpoint:
- Experiment 5B: Fine-tuned on Stage 5 enriched dataset (precision junction timing, straight centering,
  wide-gap takeoff, narrow bridge recovery) with standard contrastive + hard negative losses.
- Experiment 5C: Fine-tuned with mild Action Orthogonality Regularization (ortho_wt=0.04, target=0.25).

Stage 2, Stage 3, and Stage 4 checkpoints are preserved and never overwritten.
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


def run_stage5_experiment(
    train_path: str | Path = "data/splits/train_stage5.parquet",
    val_path: str | Path = "data/splits/val.parquet",
    stage3_checkpoint: str | Path = "checkpoints/stage3_feedback.pt",
    output_dir: str | Path = "checkpoints/stage5",
    experiment_id: str = "B",  # "B" or "C"
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1e-4,
    margin: float = 0.6,
    hard_negative_weight: float = 1.2,
    orthogonality_weight: float = 0.04,
    orthogonality_target: float = 0.25,
    max_sampler_weight: float = 6.0,
    early_stopping_patience: int | None = 4,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[SystemOneContrastiveModel, list[dict[str, Any]]]:
    """Execute a single Stage 5 fine-tuning experiment."""
    torch.manual_seed(seed)
    out_dir = Path(output_dir) / f"exp_{experiment_id.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    stage3_path = Path(stage3_checkpoint)
    if not stage3_path.exists():
        raise FileNotFoundError(f"Stage 3 checkpoint not found at: {stage3_path}")

    # 1. Dataset & Sampler
    train_dataset = ContrastiveDecisionDataset(train_path)
    val_dataset = ContrastiveDecisionDataset(val_path)

    # Balanced multipliers: slight boost to rare actions without causing over-strafing
    multipliers = {
        int(C.Action.SLIDE): 1.2,
        int(C.Action.STRAFE_LEFT): 1.1,
        int(C.Action.STRAFE_RIGHT): 1.1,
        int(C.Action.TURN_LEFT): 1.2,
        int(C.Action.TURN_RIGHT): 1.2,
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
        print(f"STAGE 5: EXPERIMENT {experiment_id} FINE-TUNING")
        print(f"Loading Stage 3 weights from: {stage3_path}")
        print(
            f"Hyperparameters: epochs={epochs}, batch_size={batch_size}, lr={lr}, "
            f"margin={margin}, hard_wt={hard_negative_weight}, "
            f"ortho_wt={ortho_wt} (target={orthogonality_target}), "
            f"max_sampler_wt={max_sampler_weight}"
        )
        print("Effective Action Distribution in Sampled Batches:")
        for act_name, pct in sample_report["sampled_positive_shares"].items():
            print(f"  {act_name:<14}: {pct*100:5.2f}%")
        print("=" * 75)

    # 3. Loss Configuration
    loss_fn = ContrastiveDecisionLoss(
        margin=margin,
        hard_negative_weight=hard_negative_weight,
        orthogonality_weight=ortho_wt,
        orthogonality_target=orthogonality_target,
    )

    # 4. Trainer Setup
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
    cand_path = Path("checkpoints") / f"stage5_candidate_{experiment_id.lower()}.pt"
    best_file = out_dir / "best_model.pt"
    if best_file.exists():
        import shutil
        shutil.copyfile(best_file, cand_path)
        if verbose:
            best_val = min(history, key=lambda h: h["val_loss"])
            print(f"\nExperiment {experiment_id} Best Checkpoint saved to: {cand_path} (epoch={best_val['epoch']})")

    return model, history


def main():
    parser = argparse.ArgumentParser(description="Stage 5 Optimization Fine-Tuning")
    parser.add_argument("--train-data", type=str, default="data/splits/train_stage5.parquet")
    parser.add_argument("--val-data", type=str, default="data/splits/val.parquet")
    parser.add_argument("--stage3-checkpoint", type=str, default="checkpoints/stage3_feedback.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    # 1. Run Experiment 5B (Timing & Centering Calibration)
    print("\n>>> STARTING EXPERIMENT 5B <<<")
    _model_b, hist_b = run_stage5_experiment(
        train_path=args.train_data,
        val_path=args.val_data,
        stage3_checkpoint=args.stage3_checkpoint,
        output_dir="checkpoints/stage5",
        experiment_id="B",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        orthogonality_weight=0.0,
    )
    val_b = min(hist_b, key=lambda h: h["val_loss"])

    # 2. Run Experiment 5C (Full Calibration + Mild Orthogonality)
    print("\n>>> STARTING EXPERIMENT 5C <<<")
    _model_c, hist_c = run_stage5_experiment(
        train_path=args.train_data,
        val_path=args.val_data,
        stage3_checkpoint=args.stage3_checkpoint,
        output_dir="checkpoints/stage5",
        experiment_id="C",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        orthogonality_weight=0.04,
        orthogonality_target=0.25,
    )
    val_c = min(hist_c, key=lambda h: h["val_loss"])

    print("\n" + "=" * 75)
    print("STAGE 5 CANDIDATES VALIDATION SUMMARY")
    print("=" * 75)
    print(f"Candidate 5B: Val Loss={val_b.get('val_loss', 0.0):.4f}, Top-1 Acc={val_b.get('val_top1_acc', 0.0)*100:.1f}%, Rare Recall={val_b.get('val_rare_recall', 0.0)*100:.1f}%, Avoid Hard Neg={val_b.get('val_avoid_hard_neg', 0.0)*100:.1f}%")
    print(f"Candidate 5C: Val Loss={val_c.get('val_loss', 0.0):.4f}, Top-1 Acc={val_c.get('val_top1_acc', 0.0)*100:.1f}%, Rare Recall={val_c.get('val_rare_recall', 0.0)*100:.1f}%, Avoid Hard Neg={val_c.get('val_avoid_hard_neg', 0.0)*100:.1f}%")


if __name__ == "__main__":
    main()
