"""Detailed statistical analysis and breakdown of Stage 4 Benchmark results."""

import numpy as np
import pandas as pd


def analyze_benchmarks():
    ep_df = pd.read_csv("results/stage4_benchmark_episodes.csv")
    
    agents = ["Stage 4 (Recovery)", "Stage 3 (Feedback)", "Stage 2 (Hard Neg)", "Preserved M5 Baseline", "Rule-Based"]
    scenarios = ["standard", "late_game"]
    
    print("=" * 80)
    print("STAGE 4 BENCHMARK COMPREHENSIVE BREAKDOWN")
    print("=" * 80)
    
    for scen in scenarios:
        scen_df = ep_df[ep_df["scenario_type"] == scen]
        print(f"\n--- SCENARIO: {scen.upper()} (100 Seeds) ---")
        
        table_rows = []
        for ag in agents:
            sub = scen_df[scen_df["agent"] == ag]
            if len(sub) == 0:
                continue
            
            d_gain = sub["distance_gained"].to_numpy()
            j_att = sub["jump_attempts"].sum()
            j_succ = sub["jump_successes"].sum()
            s_att = sub["slide_attempts"].sum()
            s_succ = sub["slide_successes"].sum()
            t_att = sub["turn_attempts"].sum()
            t_succ = sub["turn_successes"].sum()
            n_att = sub["narrow_attempts"].sum()
            n_succ = sub["narrow_successes"].sum()
            
            table_rows.append({
                "Agent": ag,
                "Mean Dist": f"{np.mean(d_gain):.1f}m",
                "Median Dist": f"{np.median(d_gain):.1f}m",
                "Max Dist": f"{np.max(d_gain):.1f}m",
                "Collisions": f"{int(sub['terminated'].sum())}/100",
                "Truncations": f"{int(sub['truncated'].sum())}/100",
                "Jump Succ": f"{j_succ}/{j_att} ({j_succ/j_att*100.0:.1f}%)" if j_att > 0 else "N/A",
                "Slide Succ": f"{s_succ}/{s_att} ({s_succ/s_att*100.0:.1f}%)" if s_att > 0 else "N/A",
                "Turn Succ": f"{t_succ}/{t_att} ({t_succ/t_att*100.0:.1f}%)" if t_att > 0 else "N/A",
                "Narrow Succ": f"{n_succ}/{n_att} ({n_succ/n_att*100.0:.1f}%)" if n_att > 0 else "N/A",
                "Latency (ms)": f"{sub['model_latency_mean_ms'].mean():.3f}ms",
            })
            
        print(pd.DataFrame(table_rows).to_string(index=False))
        
    # Paired comparisons
    print("\n" + "=" * 80)
    print("DETAILED PAIRED HEAD-TO-HEAD COMPARISON")
    print("=" * 80)
    
    pairs = [
        ("Stage 4 (Recovery)", "Stage 3 (Feedback)"),
        ("Stage 4 (Recovery)", "Stage 2 (Hard Neg)"),
    ]
    
    for ag_a, ag_b in pairs:
        print(f"\n>>> Head-to-Head: {ag_a} vs {ag_b} <<<")
        for scen in scenarios:
            scen_df = ep_df[ep_df["scenario_type"] == scen]
            piv = scen_df.pivot(index="seed", columns="agent", values="distance_gained")
            diff = (piv[ag_a] - piv[ag_b]).to_numpy()
            
            wins_a = int((diff > 1e-3).sum())
            wins_b = int((diff < -1e-3).sum())
            ties = int((np.abs(diff) <= 1e-3).sum())
            
            print(f"  [{scen.upper()}]:")
            print(f"    Record: {ag_a} {wins_a} wins ({wins_a}%), {ag_b} {wins_b} wins ({wins_b}%), Ties {ties} ({ties}%)")
            print(f"    Mean Paired Diff: {np.mean(diff):+.2f} m, Median Paired Diff: {np.median(diff):+.2f} m")
            print(f"    Std Diff: {np.std(diff, ddof=1):.2f} m")
            
            # Attributed deaths comparison
            piv_narrow = scen_df.pivot(index="seed", columns="agent", values="narrow_successes")
            piv_narrow_att = scen_df.pivot(index="seed", columns="agent", values="narrow_attempts")
            n_fails_a = int((piv_narrow_att[ag_a] - piv_narrow[ag_a]).sum())
            n_fails_b = int((piv_narrow_att[ag_b] - piv_narrow[ag_b]).sum())
            print(f"    Narrow Bridge Total Fails: {ag_a}={n_fails_a}, {ag_b}={n_fails_b}")

if __name__ == "__main__":
    analyze_benchmarks()
