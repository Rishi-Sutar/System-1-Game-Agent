"""Comprehensive paired analysis comparing Stage 3 vs Stage 2 on identical seeds."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def run_paired_analysis():
    episodes_csv = Path("results/paired_benchmark_episodes.csv")
    df = pd.read_csv(episodes_csv)

    s2_df = df[df["agent"] == "Stage 2 (Hard Neg)"]
    s3_df = df[df["agent"] == "Stage 3 (Feedback)"]

    analysis_rows = []
    summary_rows = []

    rng = np.random.default_rng(42)
    n_bootstrap = 10000

    for scen in ["standard", "late_game"]:
        sub_s2 = s2_df[s2_df["scenario_type"] == scen].set_index("seed")
        sub_s3 = s3_df[s3_df["scenario_type"] == scen].set_index("seed")

        common_seeds = sorted(set(sub_s2.index).intersection(set(sub_s3.index)))

        diffs = []
        s3_wins = 0
        s2_wins = 0
        ties = 0

        for seed in common_seeds:
            r2 = sub_s2.loc[seed]
            r3 = sub_s3.loc[seed]

            dist2 = float(r2["distance_gained"])
            dist3 = float(r3["distance_gained"])
            d_dist = dist3 - dist2
            diffs.append(d_dist)

            steps2 = int(r2["episode_steps"])
            steps3 = int(r3["episode_steps"])

            status2 = "TRUNCATED" if r2["truncated"] else f"DIED(type={r2['death_type']})"
            status3 = "TRUNCATED" if r3["truncated"] else f"DIED(type={r3['death_type']})"

            if abs(d_dist) < 1e-3:
                winner = "Tie"
                ties += 1
            elif d_dist > 0:
                winner = "Stage 3"
                s3_wins += 1
            else:
                winner = "Stage 2"
                s2_wins += 1

            analysis_rows.append({
                "scenario_type": scen,
                "seed": seed,
                "start_distance": float(r2["start_distance"]),
                "stage2_dist_gained": dist2,
                "stage3_dist_gained": dist3,
                "diff_dist_gained": d_dist,
                "stage2_steps": steps2,
                "stage3_steps": steps3,
                "diff_steps": steps3 - steps2,
                "stage2_status": status2,
                "stage3_status": status3,
                "winner": winner,
                "stage2_jump_attempts": int(r2["jump_attempts"]),
                "stage2_jump_successes": int(r2["jump_successes"]),
                "stage3_jump_attempts": int(r3["jump_attempts"]),
                "stage3_jump_successes": int(r3["jump_successes"]),
                "stage2_slide_attempts": int(r2["slide_attempts"]),
                "stage2_slide_successes": int(r2["slide_successes"]),
                "stage3_slide_attempts": int(r3["slide_attempts"]),
                "stage3_slide_successes": int(r3["slide_successes"]),
                "stage2_turn_attempts": int(r2["turn_attempts"]),
                "stage2_turn_successes": int(r2["turn_successes"]),
                "stage3_turn_attempts": int(r3["turn_attempts"]),
                "stage3_turn_successes": int(r3["turn_successes"]),
                "stage2_narrow_attempts": int(r2["narrow_attempts"]),
                "stage2_narrow_successes": int(r2["narrow_successes"]),
                "stage3_narrow_attempts": int(r3["narrow_attempts"]),
                "stage3_narrow_successes": int(r3["narrow_successes"]),
                "stage2_model_latency_ms": float(r2["model_latency_mean_ms"]),
                "stage3_model_latency_ms": float(r3["model_latency_mean_ms"]),
                "stage2_loop_latency_ms": float(r2["loop_latency_mean_ms"]),
                "stage3_loop_latency_ms": float(r3["loop_latency_mean_ms"]),
            })

        diff_arr = np.array(diffs, dtype=float)
        n_pairs = len(diff_arr)

        # Bootstrap resampling
        boot_means = np.empty(n_bootstrap, dtype=float)
        boot_medians = np.empty(n_bootstrap, dtype=float)
        for b in range(n_bootstrap):
            sample = diff_arr[rng.integers(0, n_pairs, size=n_pairs)]
            boot_means[b] = np.mean(sample)
            boot_medians[b] = np.median(sample)

        mean_ci = np.percentile(boot_means, [2.5, 97.5])
        median_ci = np.percentile(boot_medians, [2.5, 97.5])

        # Hypothesis tests
        _t_stat, t_pval = stats.ttest_rel(sub_s3.loc[common_seeds, "distance_gained"], sub_s2.loc[common_seeds, "distance_gained"])
        try:
            w_res = stats.wilcoxon(sub_s3.loc[common_seeds, "distance_gained"], sub_s2.loc[common_seeds, "distance_gained"])
            w_pval = float(w_res.pvalue)
        except ValueError:
            w_pval = float("nan")

        dist2_all = sub_s2.loc[common_seeds, "distance_gained"].to_numpy()
        dist3_all = sub_s3.loc[common_seeds, "distance_gained"].to_numpy()

        summary_rows.append({
            "scenario_type": scen,
            "total_seeds": n_pairs,
            "stage3_wins": s3_wins,
            "stage3_win_pct": round(s3_wins / n_pairs * 100.0, 2),
            "stage2_wins": s2_wins,
            "stage2_win_pct": round(s2_wins / n_pairs * 100.0, 2),
            "ties": ties,
            "tie_pct": round(ties / n_pairs * 100.0, 2),
            "mean_paired_diff": float(np.mean(diff_arr)),
            "mean_diff_ci_low": float(mean_ci[0]),
            "mean_diff_ci_high": float(mean_ci[1]),
            "median_paired_diff": float(np.median(diff_arr)),
            "median_diff_ci_low": float(median_ci[0]),
            "median_diff_ci_high": float(median_ci[1]),
            "std_paired_diff": float(np.std(diff_arr, ddof=1)),
            "p_val_ttest": float(t_pval),
            "p_val_wilcoxon": float(w_pval),
            "stage2_mean_dist": float(np.mean(dist2_all)),
            "stage3_mean_dist": float(np.mean(dist3_all)),
            "stage2_median_dist": float(np.median(dist2_all)),
            "stage3_median_dist": float(np.median(dist3_all)),
            "stage2_p10_dist": float(np.percentile(dist2_all, 10)),
            "stage3_p10_dist": float(np.percentile(dist3_all, 10)),
            "stage2_p90_dist": float(np.percentile(dist2_all, 90)),
            "stage3_p90_dist": float(np.percentile(dist3_all, 90)),
            "stage2_collision_rate": float(sub_s2.loc[common_seeds, "terminated"].mean()),
            "stage3_collision_rate": float(sub_s3.loc[common_seeds, "terminated"].mean()),
            "stage2_truncation_rate": float(sub_s2.loc[common_seeds, "truncated"].mean()),
            "stage3_truncation_rate": float(sub_s3.loc[common_seeds, "truncated"].mean()),
            "stage2_total_jumps": f"{int(sub_s2.loc[common_seeds, 'jump_successes'].sum())}/{int(sub_s2.loc[common_seeds, 'jump_attempts'].sum())}",
            "stage3_total_jumps": f"{int(sub_s3.loc[common_seeds, 'jump_successes'].sum())}/{int(sub_s3.loc[common_seeds, 'jump_attempts'].sum())}",
            "stage2_total_slides": f"{int(sub_s2.loc[common_seeds, 'slide_successes'].sum())}/{int(sub_s2.loc[common_seeds, 'slide_attempts'].sum())}",
            "stage3_total_slides": f"{int(sub_s3.loc[common_seeds, 'slide_successes'].sum())}/{int(sub_s3.loc[common_seeds, 'slide_attempts'].sum())}",
            "stage2_total_turns": f"{int(sub_s2.loc[common_seeds, 'turn_successes'].sum())}/{int(sub_s2.loc[common_seeds, 'turn_attempts'].sum())}",
            "stage3_total_turns": f"{int(sub_s3.loc[common_seeds, 'turn_successes'].sum())}/{int(sub_s3.loc[common_seeds, 'turn_attempts'].sum())}",
            "stage2_total_narrows": f"{int(sub_s2.loc[common_seeds, 'narrow_successes'].sum())}/{int(sub_s2.loc[common_seeds, 'narrow_attempts'].sum())}",
            "stage3_total_narrows": f"{int(sub_s3.loc[common_seeds, 'narrow_successes'].sum())}/{int(sub_s3.loc[common_seeds, 'narrow_attempts'].sum())}",
        })

    analysis_df = pd.DataFrame(analysis_rows)
    summary_df = pd.DataFrame(summary_rows)

    out_p1 = Path("results/paired_checkpoint_analysis.csv")
    out_p2 = Path("results/paired_checkpoint_summary.csv")

    analysis_df.to_csv(out_p1, index=False)
    summary_df.to_csv(out_p2, index=False)

    print(f"Saved per-seed analysis to: {out_p1} ({len(analysis_df)} rows)")
    print(f"Saved summary comparison to: {out_p2}")
    print("\nSummary comparison table:")
    print(summary_df.to_string())

if __name__ == "__main__":
    run_paired_analysis()
