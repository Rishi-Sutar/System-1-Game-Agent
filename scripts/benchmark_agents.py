"""Automated closed-loop benchmarking suite for Temple Run agents."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import templerun_rl.sim_env as sim

from agents.system1_agent import SystemOneAgent
from baselines.ppo_adapter import PPOAgent
from baselines.random_agent import RandomAgent
from baselines.rule_based_agent import RuleBasedAgent


def run_agent_episode(
    env: sim.TempleRunSimEnv,
    agent: Any,
    seed: int,
    max_steps: int = 2000,
) -> dict[str, Any]:
    """Run a single closed-loop episode for an agent."""
    if hasattr(agent, "reset"):
        agent.reset()

    obs, info = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0
    latencies = []

    # Obstacle tracking
    encounters = {"turn": 0, "jump": 0, "slide": 0}
    stumbles = 0

    for _ in range(max_steps):
        t0 = time.perf_counter()
        action = agent.predict(obs, info)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

        # Track obstacle encounters
        if obs[11] > 0.5:
            encounters["turn"] += 1
        elif obs[6] > 0.5:
            encounters["jump"] += 1
        elif obs[7] > 0.5:
            encounters["slide"] += 1

        next_obs, reward, terminated, truncated, next_info = env.step(action)
        total_reward += reward
        steps += 1

        raw_state = next_info.get("raw_state", {})
        stumbles = int(raw_state.get("stumble_count", 0))

        obs = next_obs
        info = next_info

        if terminated or truncated:
            break

    raw_state = info.get("raw_state", {})
    distance = float(raw_state.get("distance", 0.0))

    return {
        "seed": seed,
        "steps": steps,
        "distance": distance,
        "reward": total_reward,
        "stumbles": stumbles,
        "terminated": bool(terminated),
        "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "median_latency_ms": float(np.median(latencies)) if latencies else 0.0,
        "turn_encounters": encounters["turn"],
        "jump_encounters": encounters["jump"],
        "slide_encounters": encounters["slide"],
    }


def benchmark_all_agents(
    episodes: int = 15,
    max_steps: int = 2000,
    base_seed: int = 1000,
    system1_checkpoint: str | Path | None = None,
    output_dir: str | Path = "data/benchmark",
    figures_dir: str | Path = "docs/figures",
) -> pd.DataFrame:
    """Benchmark Random, Masked Random, Rule-Based, PPO, and System 1 Agents."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_path = Path(figures_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    env = sim.TempleRunSimEnv()

    # Agent candidates
    agents: dict[str, Any] = {
        "Random (Unmasked)": RandomAgent(masked=False, seed=42),
        "Random (Masked)": RandomAgent(masked=True, seed=42),
        "Rule-Based": RuleBasedAgent(),
    }

    # Add PPO baseline if model file exists
    try:
        agents["PPO Baseline"] = PPOAgent()
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"Warning: Could not initialize PPOAgent ({e}), skipping PPO.")

    # Add our System 1 neural model
    try:
        agents["System 1 Model (Ours)"] = SystemOneAgent(checkpoint_path=system1_checkpoint)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"Warning: Could not initialize SystemOneAgent ({e}), skipping System 1.")

    all_records = []

    print("=" * 75)
    print(f"STARTING MULTI-AGENT CLOSED-LOOP BENCHMARK ({episodes} episodes per agent)")
    print("=" * 75)

    for agent_name, agent in agents.items():
        print(f"\nBenchmarking [{agent_name}]...")
        for ep_idx in range(episodes):
            seed = base_seed + ep_idx * 17
            ep_res = run_agent_episode(env=env, agent=agent, seed=seed, max_steps=max_steps)
            ep_res["agent"] = agent_name
            all_records.append(ep_res)
            print(
                f"  Episode {ep_idx+1:02d}/{episodes:02d} | Seed: {seed} | "
                f"Dist: {ep_res['distance']:>7.1f}m | Steps: {ep_res['steps']:>4d} | "
                f"Latency: {ep_res['mean_latency_ms']:.3f} ms"
            )

    df = pd.DataFrame(all_records)

    # Save raw records
    csv_file = out_path / "benchmark_episodes.csv"
    df.to_csv(csv_file, index=False)
    print(f"\nSaved raw episode benchmark data to: {csv_file}")

    # Generate summary aggregate statistics
    summary_list = []
    for agent_name, grp in df.groupby("agent"):
        summary_list.append(
            {
                "Agent": agent_name,
                "Mean Distance (m)": float(grp["distance"].mean()),
                "Median Distance (m)": float(grp["distance"].median()),
                "Max Distance (m)": float(grp["distance"].max()),
                "Std Distance (m)": float(grp["distance"].std()),
                "Mean Steps": float(grp["steps"].mean()),
                "Mean Stumbles": float(grp["stumbles"].mean()),
                "Mean Latency (ms)": float(grp["mean_latency_ms"].mean()),
                "Throughput (fps)": float(1000.0 / grp["mean_latency_ms"].mean()) if grp["mean_latency_ms"].mean() > 0 else 0.0,
            }
        )

    summary_df = pd.DataFrame(summary_list).sort_values(by="Mean Distance (m)", ascending=False).reset_index(drop=True)
    summary_json = out_path / "benchmark_summary.json"
    summary_df.to_json(summary_json, orient="records", indent=2)

    print("\n" + "=" * 75)
    print("BENCHMARK AGGREGATE SUMMARY LEADERBOARD")
    print("=" * 75)
    print(summary_df.to_string(index=False))
    print("=" * 75)

    # Generate Comparison Charts
    generate_benchmark_charts(df, summary_df, fig_path)

    return summary_df


def generate_benchmark_charts(df: pd.DataFrame, summary_df: pd.DataFrame, fig_dir: Path):
    """Generate high-contrast publication-quality comparison charts."""
    # 1. Survival Distance Boxplot
    plt.figure(figsize=(10, 6))
    agents = summary_df["Agent"].tolist()
    data_by_agent = [df[df["agent"] == a]["distance"].to_numpy() for a in agents]

    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"]
    bp = plt.boxplot(data_by_agent, tick_labels=agents, patch_artist=True, medianprops={"color": "black", "linewidth": 1.5})
    for patch, color in zip(bp["boxes"], colors[:len(bp["boxes"])]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    plt.title("Closed-Loop Survival Distance Comparison (Meters)", fontsize=14, fontweight="bold", pad=15)
    plt.ylabel("Distance Traveled (m)", fontsize=12)
    plt.xticks(rotation=15, ha="right", fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    dist_chart = fig_dir / "benchmark_survival_distance.png"
    plt.savefig(dist_chart, dpi=200)
    plt.close()
    print(f"Saved distance chart to: {dist_chart}")

    # 2. Latency vs Distance Scatter Plot
    plt.figure(figsize=(9, 5.5))
    for idx, row in summary_df.iterrows():
        plt.scatter(
            row["Mean Latency (ms)"],
            row["Mean Distance (m)"],
            s=220,
            label=row["Agent"],
            edgecolor="black",
            linewidth=1.2,
            zorder=3,
        )
        plt.annotate(
            row["Agent"],
            (row["Mean Latency (ms)"], row["Mean Distance (m)"]),
            textcoords="offset points",
            xytext=(10, 5),
            fontweight="bold",
            fontsize=10,
        )

    # Real-time frame budget threshold (100 ms)
    plt.axvline(100.0, color="red", linestyle=":", label="10 Hz Real-Time Limit (100 ms)", alpha=0.7)
    plt.title("Agent Decision Latency vs. Survival Performance", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Mean Decision Latency per Step (ms, log scale)", fontsize=12)
    plt.ylabel("Mean Survival Distance (m)", fontsize=12)
    plt.xscale("log")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    lat_chart = fig_dir / "benchmark_latency_comparison.png"
    plt.savefig(lat_chart, dpi=200)
    plt.close()
    print(f"Saved latency vs distance chart to: {lat_chart}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Closed-Loop Agent Benchmarking")
    parser.add_argument("--episodes", type=int, default=15, help="Episodes per agent.")
    parser.add_argument("--steps", type=int, default=2000, help="Max steps per episode.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/stage2_hard_neg.pt")
    args = parser.parse_args()

    benchmark_all_agents(
        episodes=args.episodes,
        max_steps=args.steps,
        system1_checkpoint=args.checkpoint,
    )
