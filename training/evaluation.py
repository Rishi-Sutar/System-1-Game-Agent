"""Comprehensive Evaluation and Benchmarking Suite for System 1 Model."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import templerun_rl.constants as C
import torch
from torch.utils.data import DataLoader

from data.dataset import ContrastiveDecisionDataset
from models.contrastive_model import SystemOneContrastiveModel
from models.inference import SystemOneInferenceEngine


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    test_path: str | Path = "data/splits/test.parquet",
    batch_size: int = 128,
    benchmark_latency: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    """Perform rigorous evaluation of a trained model checkpoint on test data.

    Computes:
    - Overall Top-1 Contrastive Accuracy (optimal action chosen)
    - Safe Action Accuracy
    - Hard Negative Selection Rate (catastrophic mistake rate, lower is better)
    - Physical Action Validity Rate (must be 100%)
    - Per-Obstacle Scenario Breakdown:
      * Junction / Turns
      * Low Hurdle / Pit (Must Jump)
      * High Barrier / Flame (Must Slide)
      * Straight Running
    - CPU Inference Latency & Throughput
    """
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_file}")

    # 1. Load Model
    checkpoint = torch.load(str(ckpt_file), map_location=device)
    state_dict = checkpoint["model_state_dict"]
    emb_dim = state_dict["action_encoder.projection.3.weight"].shape[0]

    model = SystemOneContrastiveModel(
        state_dim=39,
        num_actions=7,
        embedding_dim=emb_dim,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # 2. Load Test Dataset
    test_dataset = ContrastiveDecisionDataset(test_path)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    total_samples = 0
    correct_top1 = 0
    hard_neg_selections = 0
    valid_selections = 0

    # Obstacle categories tracking
    categories = {
        "junction_turn": {"total": 0, "correct": 0, "hard_neg": 0},
        "must_jump": {"total": 0, "correct": 0, "hard_neg": 0},
        "must_slide": {"total": 0, "correct": 0, "hard_neg": 0},
        "straight_track": {"total": 0, "correct": 0, "hard_neg": 0},
        "approach_jump": {"total": 0, "correct": 0, "hard_neg": 0},
        "approach_slide": {"total": 0, "correct": 0, "hard_neg": 0},
        "lane_correction": {"total": 0, "correct": 0, "hard_neg": 0},
    }

    action_counts = {C.Action(i).name: 0 for i in range(C.N_ACTIONS)}
    per_action_pos_hits = [0] * C.N_ACTIONS
    per_action_pos_totals = [0] * C.N_ACTIONS

    with torch.no_grad():
        for batch in test_loader:
            states = batch["state"].to(device)
            action_masks = batch["action_mask"].to(device)
            pos_masks = batch["positive_mask"].to(device)
            hard_masks = batch["hard_negative_mask"].to(device)
            b_size = states.shape[0]

            outputs = model(states, action_mask=action_masks)
            probs = outputs["probabilities"]
            chosen_actions = torch.argmax(probs, dim=-1)  # (B,)

            # Positive hits
            is_pos = pos_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            correct_top1 += int(is_pos.sum().item())

            # Hard negative hits
            is_hard = hard_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            hard_neg_selections += int(is_hard.sum().item())

            # Physical validity
            is_valid = action_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            valid_selections += int(is_valid.sum().item())

            for act_id in range(C.N_ACTIONS):
                has_p = pos_masks[:, act_id]
                cnt_p = int(has_p.sum().item())
                if cnt_p > 0:
                    per_action_pos_totals[act_id] += cnt_p
                    per_action_pos_hits[act_id] += int(((chosen_actions == act_id) & has_p).sum().item())

            total_samples += b_size

            # Per-sample category breakdown
            for i in range(b_size):
                act = int(chosen_actions[i].item())
                action_counts[C.Action(act).name] += 1

                st = states[i].cpu().numpy()
                is_turn = bool(st[11] > 0.5)
                must_jump = bool(st[6] > 0.5)
                must_slide = bool(st[7] > 0.5)
                next_jump = bool(st[15] > 0.5)
                next_slide = bool(st[16] > 0.5)
                lane_norm = float(st[28])
                narrow_norm = float(st[29])
                needs_lane_corr = (
                    ((0.10 <= narrow_norm <= 0.90) and abs(narrow_norm - 0.5) > 0.05 and abs(lane_norm - narrow_norm) > 0.06)
                    or lane_norm < 0.25
                    or lane_norm > 0.75
                )

                if is_turn:
                    cat = "junction_turn"
                elif must_jump:
                    cat = "must_jump"
                elif must_slide:
                    cat = "must_slide"
                else:
                    cat = "straight_track"

                categories[cat]["total"] += 1
                if bool(is_pos[i].item()):
                    categories[cat]["correct"] += 1
                if bool(is_hard[i].item()):
                    categories[cat]["hard_neg"] += 1

                if next_jump and not must_jump:
                    categories["approach_jump"]["total"] += 1
                    categories["approach_jump"]["correct"] += int(bool(is_pos[i].item()))
                    categories["approach_jump"]["hard_neg"] += int(bool(is_hard[i].item()))
                if next_slide and not must_slide:
                    categories["approach_slide"]["total"] += 1
                    categories["approach_slide"]["correct"] += int(bool(is_pos[i].item()))
                    categories["approach_slide"]["hard_neg"] += int(bool(is_hard[i].item()))
                if needs_lane_corr and not (is_turn or must_jump or must_slide):
                    categories["lane_correction"]["total"] += 1
                    categories["lane_correction"]["correct"] += int(bool(is_pos[i].item()))
                    categories["lane_correction"]["hard_neg"] += int(bool(is_hard[i].item()))

    # Aggregate rates
    per_action_recall = {
        C.Action(a).name: (per_action_pos_hits[a] / per_action_pos_totals[a] if per_action_pos_totals[a] > 0 else 0.0)
        for a in range(C.N_ACTIONS)
    }
    positive_label_counts = {C.Action(a).name: int(per_action_pos_totals[a]) for a in range(C.N_ACTIONS)}

    results = {
        "checkpoint": str(ckpt_file),
        "total_test_samples": total_samples,
        "accuracy_top1": correct_top1 / total_samples if total_samples > 0 else 0.0,
        "hard_negative_rate": hard_neg_selections / total_samples if total_samples > 0 else 0.0,
        "avoidance_hard_neg": 1.0 - (hard_neg_selections / total_samples if total_samples > 0 else 0.0),
        "validity_rate": valid_selections / total_samples if total_samples > 0 else 0.0,
        "temperature": float(model.temperature.item()),
        "action_distribution": {k: v / total_samples for k, v in action_counts.items()},
        "positive_label_counts": positive_label_counts,
        "per_action_recall": per_action_recall,
        "scenario_breakdown": {},
    }

    for cat_name, d in categories.items():
        cnt = d["total"]
        if cnt > 0:
            results["scenario_breakdown"][cat_name] = {
                "count": cnt,
                "percentage": cnt / total_samples * 100,
                "accuracy": d["correct"] / cnt,
                "hard_neg_rate": d["hard_neg"] / cnt,
            }
        else:
            results["scenario_breakdown"][cat_name] = {
                "count": 0,
                "percentage": 0.0,
                "accuracy": 0.0,
                "hard_neg_rate": 0.0,
            }

    # 3. CPU Latency Benchmark using InferenceEngine
    if benchmark_latency:
        engine = SystemOneInferenceEngine(model=model)
        sample_obs = np.random.randn(39).astype(np.float32)
        sample_mask = np.ones(7, dtype=bool)

        # Warmup
        for _ in range(50):
            engine.predict(sample_obs, sample_mask)

        # Benchmark 1000 single steps
        n_iters = 1000
        latencies_ms = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            engine.predict(sample_obs, sample_mask)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        latencies_ms = np.array(latencies_ms)
        results["latency_cpu_ms"] = {
            "mean": float(np.mean(latencies_ms)),
            "std": float(np.std(latencies_ms)),
            "median": float(np.median(latencies_ms)),
            "p95": float(np.percentile(latencies_ms, 95)),
            "p99": float(np.percentile(latencies_ms, 99)),
            "throughput_steps_per_sec": float(1000.0 / np.mean(latencies_ms)),
        }

    return results


def print_evaluation_report(results: dict[str, Any]):
    """Format and display evaluation results in a readable summary."""
    print("=" * 70)
    print("SYSTEM 1 MODEL EVALUATION REPORT")
    print(f"Checkpoint: {results['checkpoint']}")
    print(f"Test Samples: {results['total_test_samples']}")
    print(f"Learned Temperature (tau): {results['temperature']:.4f}")
    print("-" * 70)
    print(f"Top-1 Contrastive Accuracy : {results['accuracy_top1']*100:.2f}%")
    print(f"Hard Negative Mistake Rate : {results['hard_negative_rate']*100:.2f}% (Target: < 2.0%)")
    print(f"Hard Negative Avoidance    : {results['avoidance_hard_neg']*100:.2f}%")
    print(f"Physical Action Validity   : {results['validity_rate']*100:.2f}% (Expected: 100.0%)")
    print("-" * 70)
    print("Scenario Breakdown:")
    for cat, info in results["scenario_breakdown"].items():
        print(
            f"  - {cat:<18}: {info['count']:>4} samples ({info['percentage']:>5.1f}%) | "
            f"Acc: {info['accuracy']*100:>5.1f}% | "
            f"Hard Neg: {info['hard_neg_rate']*100:>4.1f}%"
        )
    print("-" * 70)
    print("Per-Action Positive Recall (Test Counts):")
    for act_name, rec in results.get("per_action_recall", {}).items():
        cnt = results.get("positive_label_counts", {}).get(act_name, 0)
        print(f"  - {act_name:<14}: {rec*100:>5.1f}% (n={cnt})")
    print("-" * 70)
    if "latency_cpu_ms" in results:
        lat = results["latency_cpu_ms"]
        print("CPU Inference Latency (Single Step):")
        print(f"  Mean   : {lat['mean']*1000:.1f} us ({lat['mean']:.4f} ms)")
        print(f"  Median : {lat['median']*1000:.1f} us ({lat['median']:.4f} ms)")
        print(f"  P95    : {lat['p95']*1000:.1f} us ({lat['p95']:.4f} ms)")
        print(f"  P99    : {lat['p99']*1000:.1f} us ({lat['p99']:.4f} ms)")
        print(f"  Throughput: {lat['throughput_steps_per_sec']:.0f} decisions/sec")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate System 1 Model Checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint .pt")
    parser.add_argument("--test-path", type=str, default="data/splits/test.parquet")
    args = parser.parse_args()

    res = evaluate_checkpoint(args.checkpoint, test_path=args.test_path)
    print_evaluation_report(res)
