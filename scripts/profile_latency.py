"""Benchmark isolated model-only CPU inference latency."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

from scripts.independent_benchmark import run_latency_profile


def main():
    models = {
        "Stage 2 (Hard Neg)": "checkpoints/stage2_hard_neg.pt",
        "Stage 3 (Feedback)": "checkpoints/stage3_feedback.pt",
        "Preserved M5 Baseline": "backups/baseline_m5/checkpoints/stage2_hard_neg.pt",
    }

    results = {}
    print("=" * 80)
    print("ISOLATED MODEL-ONLY CPU INFERENCE BENCHMARK (10,000 iterations / 1,000 warmup)")
    print("=" * 80)
    for name, ckpt in models.items():
        results[name] = {}
        for threads in [1, 2]:
            res = run_latency_profile(checkpoint_path=ckpt, num_iterations=10000, warmup=1000, num_threads=threads)
            results[name][f"threads_{threads}"] = res
            print(
                f"{name:<22} | Threads: {threads} | "
                f"Mean: {res['mean_ms']*1000:>5.1f} µs ({res['mean_ms']:.4f} ms) | "
                f"Median: {res['median_ms']*1000:>5.1f} µs | "
                f"P95: {res['p95_ms']*1000:>5.1f} µs | "
                f"P99: {res['p99_ms']*1000:>5.1f} µs | "
                f"Throughput: {res['throughput_fps']:>5.0f} fps"
            )

    out_file = Path("results/latency_profiles.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved latency profiles to {out_file}")

if __name__ == "__main__":
    main()
