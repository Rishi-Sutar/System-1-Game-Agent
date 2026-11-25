"""Unified training orchestrator for System 1 Contrastive Model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.evaluation import evaluate_checkpoint, print_evaluation_report
from training.hard_negative import run_stage2_hard_negative_training
from training.pretrain import run_stage1_pretraining


def main():
    parser = argparse.ArgumentParser(description="System 1 Training and Evaluation Orchestrator")
    parser.add_argument(
        "--stage",
        choices=["1", "2", "all", "eval"],
        default="all",
        help="Training stage to execute ('1': Stage 1 pretrain, '2': Stage 2 fine-tune, 'all': both, 'eval': evaluate existing).",
    )
    parser.add_argument("--train-path", type=str, default="data/splits/train.parquet")
    parser.add_argument("--val-path", type=str, default="data/splits/val.parquet")
    parser.add_argument("--test-path", type=str, default="data/splits/test.parquet")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--stage1-epochs", type=int, default=15)
    parser.add_argument("--stage2-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-stage1", type=float, default=1e-3)
    parser.add_argument("--lr-stage2", type=float, default=3e-4)
    parser.add_argument("--eval-checkpoint", type=str, default=None, help="Specific checkpoint for 'eval' stage.")
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ["1", "all"]:
        print("\n>>> STARTING STAGE 1: CONTRASTIVE PRETRAINING <<<")
        run_stage1_pretraining(
            train_path=args.train_path,
            val_path=args.val_path,
            output_dir=ckpt_dir,
            epochs=args.stage1_epochs,
            batch_size=args.batch_size,
            lr=args.lr_stage1,
        )

    if args.stage in ["2", "all"]:
        print("\n>>> STARTING STAGE 2: HARD NEGATIVE FINE-TUNING <<<")
        run_stage2_hard_negative_training(
            train_path=args.train_path,
            val_path=args.val_path,
            stage1_checkpoint=ckpt_dir / "stage1_best.pt",
            output_dir=ckpt_dir,
            epochs=args.stage2_epochs,
            batch_size=args.batch_size,
            lr=args.lr_stage2,
        )

    # Evaluate best checkpoint
    target_ckpt = args.eval_checkpoint
    if target_ckpt is None:
        if (ckpt_dir / "stage2_hard_neg.pt").exists():
            target_ckpt = str(ckpt_dir / "stage2_hard_neg.pt")
        elif (ckpt_dir / "stage1_best.pt").exists():
            target_ckpt = str(ckpt_dir / "stage1_best.pt")

    if target_ckpt and Path(target_ckpt).exists():
        print(f"\n>>> EVALUATING CHECKPOINT: {target_ckpt} ON TEST SET <<<")
        results = evaluate_checkpoint(target_ckpt, test_path=args.test_path)
        print_evaluation_report(results)

        # Save evaluation results as JSON
        eval_json_path = ckpt_dir / "eval_results.json"
        with open(eval_json_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved evaluation metrics to: {eval_json_path}")


if __name__ == "__main__":
    main()
