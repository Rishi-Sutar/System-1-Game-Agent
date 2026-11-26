"""Identify divergence seeds where Stage 4 died earlier than Stage 3 and vice-versa."""

import pandas as pd


def find_divergences():
    df = pd.read_csv("results/stage4_benchmark_episodes.csv")
    s3 = df[df["agent"] == "Stage 3 (Feedback)"].set_index(["scenario_type", "seed"])
    s4 = df[df["agent"] == "Stage 4 (Recovery)"].set_index(["scenario_type", "seed"])
    
    merged = s3.join(s4, lsuffix="_s3", rsuffix="_s4")
    merged["diff_dist"] = merged["distance_gained_s4"] - merged["distance_gained_s3"]
    merged["diff_steps"] = merged["episode_steps_s4"] - merged["episode_steps_s3"]
    
    print("=" * 80)
    print("DIVERGENCE SUMMARY (STAGE 4 vs STAGE 3)")
    print("=" * 80)
    
    for scen in ["standard", "late_game"]:
        sub = merged.xs(scen, level="scenario_type")
        s4_worse = sub[sub["diff_dist"] < -1.0]
        s4_better = sub[sub["diff_dist"] > 1.0]
        ties = sub[abs(sub["diff_dist"]) <= 1.0]
        
        print(f"\nScenario: {scen.upper()}")
        print(f"  Stage 4 Worse (S4 < S3): {len(s4_worse)} episodes")
        print(f"  Stage 4 Better (S4 > S3): {len(s4_better)} episodes")
        print(f"  Tied (within 1m):        {len(ties)} episodes")
        
        print("\n  Top seeds where Stage 4 died earlier than Stage 3:")
        cols = [
            "distance_gained_s3", "distance_gained_s4", "diff_dist",
            "death_type_s3", "death_type_s4",
            "narrow_successes_s3", "narrow_successes_s4",
            "slide_successes_s3", "slide_successes_s4",
            "turn_successes_s3", "turn_successes_s4",
            "unnecessary_action_count_s3", "unnecessary_action_count_s4"
        ]
        s4_worse_sorted = s4_worse.sort_values(by="diff_dist", ascending=True)
        print(s4_worse_sorted[cols].head(10).to_string())
        
        print("\n  Top seeds where Stage 4 outperformed Stage 3:")
        s4_better_sorted = s4_better.sort_values(by="diff_dist", ascending=False)
        print(s4_better_sorted[cols].head(10).to_string())

if __name__ == "__main__":
    find_divergences()
