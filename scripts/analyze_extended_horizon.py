"""Analyze the extended-horizon evaluation results."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def main():
    p = Path("results/extended_horizon_episodes.csv")
    df = pd.read_csv(p)

    print("=" * 85)
    print("EXTENDED HORIZON (MAX_STEPS=3000) AGGREGATE SUMMARY & PAIRED COMPARISON")
    print("=" * 85)

    for scen in ["standard", "late_game"]:
        sub = df[df["scenario_type"] == scen]
        print(f"\n==================== SCENARIO: {scen.upper()} ====================")
        for agent in ["Stage 2 (Hard Neg)", "Stage 3 (Feedback)"]:
            a_sub = sub[sub["agent"] == agent]
            d_arr = a_sub["distance_gained"].to_numpy()
            st_arr = a_sub["episode_steps"].to_numpy()
            coll_rate = float(a_sub["terminated"].mean() * 100.0)
            trunc_rate = float(a_sub["truncated"].mean() * 100.0)
            print(
                f"{agent:<22} | MeanDist: {np.mean(d_arr):>7.1f}m | MedianDist: {np.median(d_arr):>7.1f}m | "
                f"P10: {np.percentile(d_arr, 10):>6.1f}m | P90: {np.percentile(d_arr, 90):>7.1f}m | "
                f"MaxDist: {np.max(d_arr):>7.1f}m | Collisions: {coll_rate:>5.1f}% | "
                f"Truncations: {trunc_rate:>5.1f}% | MeanSteps: {np.mean(st_arr):>6.1f}"
            )

        # Paired analysis
        piv = sub.pivot(index="seed", columns="agent", values="distance_gained")
        diffs = (piv["Stage 3 (Feedback)"] - piv["Stage 2 (Hard Neg)"]).dropna().to_numpy()
        n_pairs = len(diffs)
        s3_w = int((diffs > 1e-3).sum())
        s2_w = int((diffs < -1e-3).sum())
        ties = int((np.abs(diffs) <= 1e-3).sum())

        rng = np.random.default_rng(42)
        boot_means = [np.mean(diffs[rng.integers(0, n_pairs, size=n_pairs)]) for _ in range(10000)]
        mean_ci = np.percentile(boot_means, [2.5, 97.5])
        t_stat, t_pval = stats.ttest_rel(piv["Stage 3 (Feedback)"], piv["Stage 2 (Hard Neg)"])
        w_res = stats.wilcoxon(piv["Stage 3 (Feedback)"], piv["Stage 2 (Hard Neg)"])

        print(f"\nPAIRED DIFFERENCES (Stage 3 minus Stage 2, {n_pairs} pairs):")
        print(f"  Stage 3 Wins      : {s3_w} ({s3_w/n_pairs*100.0:.1f}%)")
        print(f"  Stage 2 Wins      : {s2_w} ({s2_w/n_pairs*100.0:.1f}%)")
        print(f"  Ties              : {ties} ({ties/n_pairs*100.0:.1f}%)")
        print(f"  Mean Paired Diff  : {np.mean(diffs):>+7.1f} m (95% CI: [{mean_ci[0]:>+7.1f}, {mean_ci[1]:>+7.1f}])")
        print(f"  Median Paired Diff: {np.median(diffs):>+7.1f} m")
        print(f"  Std Paired Diff   : {np.std(diffs, ddof=1):>7.1f} m")
        print(f"  Paired t-test     : t = {t_stat:.3f}, p = {t_pval:.4e}")
        print(f"  Wilcoxon test     : W = {w_res.statistic:.1f}, p = {w_res.pvalue:.4e}")

if __name__ == "__main__":
    main()
