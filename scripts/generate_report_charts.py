"""Generate publication-grade visualization figures for the independent benchmark."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_ep = pd.read_csv("results/paired_benchmark_episodes.csv")

    # 1. Distance Gained Comparison by Scenario
    _fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=False)

    agents_order = [
        "Stage 3 (Feedback)",
        "Stage 2 (Hard Neg)",
        "Rule-Based",
        "PPO Baseline",
        "Random (Masked)",
        "Preserved M5 Baseline",
    ]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd", "#8c564b", "#d62728"]

    for idx, (scen, title) in enumerate([("standard", "Standard Benchmark (100 Seeds)"), ("late_game", "Late-Game Curriculum Benchmark (100 Seeds)")]):
        ax = axes[idx]
        sub = df_ep[df_ep["scenario_type"] == scen]
        data = [sub[sub["agent"] == a]["distance_gained"].to_numpy() for a in agents_order]

        bp = ax.boxplot(data, tick_labels=[a.replace(" (", "\n(") for a in agents_order], patch_artist=True)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)
        for median in bp["medians"]:
            median.set(color="black", linewidth=1.8)

        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_ylabel("Distance Gained (meters)", fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.tick_params(axis="x", rotation=20, labelsize=9)

    plt.suptitle("Independent Closed-Loop Survival Benchmark (1,200 Total Episodes)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    dist_fig = fig_dir / "paired_distance_distribution.png"
    plt.savefig(dist_fig, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {dist_fig}")

    # 2. Bootstrap Difference Distribution
    _fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    rng = np.random.default_rng(42)

    for idx, scen in enumerate(["standard", "late_game"]):
        ax = axes[idx]
        sub = df_ep[df_ep["scenario_type"] == scen]
        piv = sub.pivot(index="seed", columns="agent", values="distance_gained")
        diffs = (piv["Stage 3 (Feedback)"] - piv["Stage 2 (Hard Neg)"]).dropna().to_numpy()

        n_pairs = len(diffs)
        boot_means = [np.mean(diffs[rng.integers(0, n_pairs, size=n_pairs)]) for _ in range(10000)]
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

        ax.hist(boot_means, bins=40, color="#2ca02c" if idx == 1 else "#1f77b4", alpha=0.7, edgecolor="black")
        ax.axvline(np.mean(diffs), color="red", linestyle="--", linewidth=2, label=f"Mean Diff: {np.mean(diffs):+.1f} m")
        ax.axvline(ci_low, color="black", linestyle=":", linewidth=1.5, label=f"95% CI: [{ci_low:+.1f}, {ci_high:+.1f}]")
        ax.axvline(ci_high, color="black", linestyle=":", linewidth=1.5)
        ax.axvline(0.0, color="gray", linestyle="-", linewidth=1)

        clean_title = "Standard" if scen == "standard" else "Late-Game"
        ax.set_title(f"{clean_title}: Stage 3 minus Stage 2", fontsize=12, fontweight="bold")
        ax.set_xlabel("Bootstrap Mean Difference in Distance Gained (m)", fontsize=10)
        ax.set_ylabel("Bootstrap Samples (Count)", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("Bootstrap Paired Difference Distributions (10,000 Resamples)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    diff_fig = fig_dir / "bootstrap_paired_differences.png"
    plt.savefig(diff_fig, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {diff_fig}")

    # 3. Latency vs Distance Scatter
    df_sum = pd.read_csv("results/paired_benchmark_summary.csv")
    plt.figure(figsize=(9, 5.5))
    for _, r in df_sum.iterrows():
        marker = "o" if r["scenario_type"] == "standard" else "s"
        lbl = f"{r['agent']} ({r['scenario_type']})"
        plt.scatter(
            r["model_latency_mean_ms"],
            r["mean_distance_gained"],
            s=180,
            marker=marker,
            label=lbl,
            edgecolors="black",
            linewidth=1.2,
            zorder=3,
        )
    plt.axvline(1.0, color="red", linestyle="--", label="Target Latency Ceiling (1.0 ms)")
    plt.axvline(100.0, color="gray", linestyle=":", label="10 Hz Game Frame Budget (100 ms)")
    plt.xscale("log")
    plt.xlabel("Model-Only Mean Latency (ms, log scale)", fontsize=11)
    plt.ylabel("Mean Distance Gained (m)", fontsize=11)
    plt.title("Model Decision Latency vs. Mean Distance Gained", fontsize=13, fontweight="bold")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8.5)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    lat_fig = fig_dir / "latency_vs_distance.png"
    plt.savefig(lat_fig, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {lat_fig}")

if __name__ == "__main__":
    main()
