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
import templerun_rl.constants as C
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
    """Run a single closed-loop episode and collect behavioral & survival telemetry."""
    if hasattr(agent, "reset"):
        agent.reset()

    obs, info = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0
    latencies = []

    encounters = {"turn": 0, "jump": 0, "slide": 0}
    action_counts = {C.Action(i).name: 0 for i in range(C.N_ACTIONS)}

    # Event-level maneuver success tracking (entry-based opportunity counting)
    jump_opps = 0
    slide_opps = 0
    turn_opps = 0
    clear_straight_steps = 0
    unnecessary_actions = 0

    prev_cell_idx = getattr(env, "_cell_index", -1)
    active_opp: str | None = None
    terminated = False

    for _ in range(max_steps):
        t0 = time.perf_counter()
        action = agent.predict(obs, info)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
        action_counts[C.Action(int(action)).name] += 1

        if obs[11] > 0.5:
            encounters["turn"] += 1
        elif obs[6] > 0.5:
            encounters["jump"] += 1
        elif obs[7] > 0.5:
            encounters["slide"] += 1

        # Track unique obstacle/junction approach opportunities once per hazard event
        if obs[11] > 0.5 and active_opp != f"turn_{prev_cell_idx}":
            turn_opps += 1
            active_opp = f"turn_{prev_cell_idx}"
        elif (obs[6] > 0.5 or obs[15] > 0.5) and active_opp != f"jump_{prev_cell_idx + (0 if obs[6] > 0.5 else 1)}":
            jump_opps += 1
            active_opp = f"jump_{prev_cell_idx + (0 if obs[6] > 0.5 else 1)}"
        elif (obs[7] > 0.5 or obs[16] > 0.5) and active_opp != f"slide_{prev_cell_idx + (0 if obs[7] > 0.5 else 1)}":
            slide_opps += 1
            active_opp = f"slide_{prev_cell_idx + (0 if obs[7] > 0.5 else 1)}"

        # Unnecessary action on clear centered straight track
        lane_norm = float(obs[28])
        narrow_norm = float(obs[29])
        narrow_aligned = not ((0.10 <= narrow_norm <= 0.90) and abs(narrow_norm - 0.5) > 0.05 and abs(lane_norm - narrow_norm) > 0.06)
        is_clear_centered = (
            obs[11] <= 0.5
            and obs[12] <= 0.5
            and obs[6] <= 0.5
            and obs[7] <= 0.5
            and obs[15] <= 0.5
            and obs[16] <= 0.5
            and 0.25 <= lane_norm <= 0.75
            and narrow_aligned
            and obs[3] > 0.5
            and obs[2] <= 0.5
        )
        if is_clear_centered:
            clear_straight_steps += 1
            if int(action) != int(C.Action.NOOP):
                unnecessary_actions += 1

        next_obs, reward, terminated, truncated, next_info = env.step(action)
        total_reward += reward
        steps += 1
        prev_cell_idx = getattr(env, "_cell_index", prev_cell_idx + 1)

        obs = next_obs
        info = next_info

        if terminated or truncated:
            break

    raw_state = info.get("raw_state", {})
    distance = float(raw_state.get("distance", 0.0))
    stumbles = int(raw_state.get("stumble_count", 0))
    death_type = info.get("death_type")

    # Determine whether failure occurred on a jump, slide, or junction opportunity
    failed_jump = bool(terminated and (obs[6] > 0.5 or obs[15] > 0.5 or death_type in {2, 4}))
    failed_slide = bool(terminated and (obs[7] > 0.5 or obs[16] > 0.5 or death_type in {3, 5}))
    failed_turn = bool(terminated and (obs[11] > 0.5 or (death_type == 1 and not failed_jump and not failed_slide)))

    jump_successes = max(0, jump_opps - (1 if failed_jump and jump_opps > 0 else 0))
    slide_successes = max(0, slide_opps - (1 if failed_slide and slide_opps > 0 else 0))
    turn_successes = max(0, turn_opps - (1 if failed_turn and turn_opps > 0 else 0))

    res: dict[str, Any] = {
        "seed": seed,
        "steps": steps,
        "distance": distance,
        "reward": total_reward,
        "stumbles": stumbles,
        "terminated": bool(terminated),
        "death_type": death_type,
        "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "median_latency_ms": float(np.median(latencies)) if latencies else 0.0,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "turn_encounters": encounters["turn"],
        "jump_encounters": encounters["jump"],
        "slide_encounters": encounters["slide"],
        "jump_opps": jump_opps,
        "jump_successes": jump_successes,
        "slide_opps": slide_opps,
        "slide_successes": slide_successes,
        "turn_opps": turn_opps,
        "turn_successes": turn_successes,
        "clear_straight_steps": clear_straight_steps,
        "unnecessary_actions": unnecessary_actions,
    }
    for act_name, cnt in action_counts.items():
        res[f"act_{act_name}"] = cnt
    return res


def benchmark_all_agents(
    episodes: int = 20,
    max_steps: int = 2000,
    base_seed: int = 2000,
    system1_checkpoint: str | Path | None = None,
    sim_config: dict[str, Any] | None = None,
    output_dir: str | Path = "data/benchmark",
    figures_dir: str | Path = "docs/figures",
    summary_prefix: str = "benchmark",
) -> pd.DataFrame:
    """Benchmark Random, Masked Random, Rule-Based, PPO, and System 1 Agents."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_path = Path(figures_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    env = sim.TempleRunSimEnv(config=sim_config)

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
    print(f"STARTING MULTI-AGENT CLOSED-LOOP BENCHMARK ({episodes} held-out episodes/agent)")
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
    csv_file = out_path / f"{summary_prefix}_episodes.csv"
    df.to_csv(csv_file, index=False)
    print(f"\nSaved raw episode benchmark data to: {csv_file}")

    # Generate summary aggregate statistics
    summary_list = []
    for agent_name, grp in df.groupby("agent"):
        total_steps = max(1, int(grp["steps"].sum()))
        j_opps = int(grp["jump_opps"].sum())
        s_opps = int(grp["slide_opps"].sum())
        t_opps = int(grp["turn_opps"].sum())
        clr_steps = max(1, int(grp["clear_straight_steps"].sum()))
        act_dist = {
            C.Action(i).name: round(float(grp[f"act_{C.Action(i).name}"].sum() / total_steps), 4)
            for i in range(C.N_ACTIONS)
        }
        summary_list.append(
            {
                "Agent": agent_name,
                "Mean Distance (m)": float(grp["distance"].mean()),
                "Median Distance (m)": float(grp["distance"].median()),
                "P10 Distance (m)": float(np.percentile(grp["distance"], 10)),
                "P90 Distance (m)": float(np.percentile(grp["distance"], 90)),
                "Max Distance (m)": float(grp["distance"].max()),
                "Std Distance (m)": float(grp["distance"].std()),
                "Mean Steps": float(grp["steps"].mean()),
                "Collision Rate": float(grp["terminated"].mean()),
                "Mean Stumbles": float(grp["stumbles"].mean()),
                "Jump Success Rate": float(grp["jump_successes"].sum() / j_opps) if j_opps > 0 else None,
                "Slide Success Rate": float(grp["slide_successes"].sum() / s_opps) if s_opps > 0 else None,
                "Junction Completion Rate": float(grp["turn_successes"].sum() / t_opps) if t_opps > 0 else None,
                "Unnecessary Action Rate": float(grp["unnecessary_actions"].sum() / clr_steps),
                "Mean Latency (ms)": float(grp["mean_latency_ms"].mean()),
                "P95 Latency (ms)": float(grp["p95_latency_ms"].mean()),
                "Throughput (fps)": float(1000.0 / grp["mean_latency_ms"].mean()) if grp["mean_latency_ms"].mean() > 0 else 0.0,
                "Action Distribution": act_dist,
            }
        )

    summary_df = pd.DataFrame(summary_list).sort_values(by="Mean Distance (m)", ascending=False).reset_index(drop=True)
    summary_json = out_path / f"{summary_prefix}_summary.json"
    summary_df.to_json(summary_json, orient="records", indent=2)

    display_cols = [
        "Agent",
        "Mean Distance (m)",
        "Median Distance (m)",
        "Max Distance (m)",
        "Jump Success Rate",
        "Slide Success Rate",
        "Junction Completion Rate",
        "Unnecessary Action Rate",
        "Mean Latency (ms)",
    ]
    print("\n" + "=" * 95)
    print("BENCHMARK AGGREGATE SUMMARY LEADERBOARD")
    print("=" * 95)
    print(summary_df[display_cols].to_string(index=False))
    print("\nLive Action Distributions:")
    for _, r in summary_df.iterrows():
        print(f"  {r['Agent']:<24}: {r['Action Distribution']}")
    print("=" * 95)

    # Generate Comparison Charts
    if summary_prefix == "benchmark":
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
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per agent.")
    parser.add_argument("--steps", type=int, default=2000, help="Max steps per episode.")
    parser.add_argument("--base-seed", type=int, default=2000, help="Held-out starting seed.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--late-game", action="store_true", help="Also run deep-distance benchmark (>300m/1600m slides & narrows).")
    args = parser.parse_args()

    benchmark_all_agents(
        episodes=args.episodes,
        max_steps=args.steps,
        base_seed=args.base_seed,
        system1_checkpoint=args.checkpoint,
    )
    if args.late_game:
        print("\n>>> RUNNING LATE-GAME SCENARIO BENCHMARK (start 350-2600m: slides + narrows active) <<<")
        benchmark_all_agents(
            episodes=args.episodes,
            max_steps=args.steps,
            base_seed=args.base_seed + 5000,
            system1_checkpoint=args.checkpoint,
            sim_config={"start_distance": 350.0, "curriculum_max_start_dist": 2250.0, "curriculum_deep_start_frac": 1.0},
            summary_prefix="benchmark_late",
        )
