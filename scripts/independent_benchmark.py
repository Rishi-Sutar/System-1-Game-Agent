"""Independent, Paired Multi-Agent Closed-Loop Benchmarking Harness.

Validates and compares System 1 models (Stage 2 vs Stage 3) and baselines
under strictly identical seeds, environments, and physical constraints.
"""

from __future__ import annotations

import argparse
import hashlib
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

import numpy as np
import pandas as pd
import templerun_rl.constants as C
import templerun_rl.sim_env as sim
import torch
from scipy import stats

from agents.system1_agent import SystemOneAgent
from baselines.ppo_adapter import PPOAgent
from baselines.random_agent import RandomAgent
from baselines.rule_based_agent import RuleBasedAgent
from game.action_controller import compute_action_mask


def compute_sha256(path: str | Path) -> str:
    """Compute SHA-256 hash of a file."""
    p = Path(path)
    if not p.exists():
        return "NOT_FOUND"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run_independent_episode(
    env: sim.TempleRunSimEnv,
    agent: Any,
    seed: int,
    scenario_type: str = "standard",
    agent_name: str = "Unknown",
    checkpoint_id: str = "N/A",
    max_steps: int = 2000,
) -> dict[str, Any]:
    """Run a single closed-loop episode and record complete per-episode telemetry.

    Measures model-only latency separately from full environment loop latency,
    and isolates obstacle encounters, narrow strips, invalid actions, and termination types.
    """
    if hasattr(agent, "reset"):
        agent.reset()

    obs, info = env.reset(seed=seed)
    raw_state_init = info.get("raw_state", {})
    start_distance = float(raw_state_init.get("distance", 0.0))

    total_reward = 0.0
    steps = 0
    model_latencies: list[float] = []
    loop_latencies: list[float] = []

    action_counts = {C.Action(i).name: 0 for i in range(C.N_ACTIONS)}

    jump_opps = 0
    slide_opps = 0
    turn_opps = 0
    narrow_opps = 0

    clear_straight_steps = 0
    unnecessary_actions = 0
    invalid_action_attempts = 0

    prev_cell_idx = getattr(env, "_cell_index", -1)
    active_jump_id: str | None = None
    active_slide_id: str | None = None
    active_turn_id: str | None = None
    active_narrow_id: str | None = None

    terminated = False
    truncated = False

    for _ in range(max_steps):
        t_loop_0 = time.perf_counter()

        # Check physical validity mask prior to action selection
        valid_mask = compute_action_mask(obs)

        # Isolated model prediction timing
        t_model_0 = time.perf_counter()
        action = agent.predict(obs, info)
        t_model_1 = time.perf_counter()

        # If agent has internal forward-pass latency, prefer that for model_latency
        if hasattr(agent, "last_decision") and getattr(agent.last_decision, "latency_ms", None) is not None:
            model_lat = float(agent.last_decision.latency_ms)
        else:
            model_lat = (t_model_1 - t_model_0) * 1000.0
        model_latencies.append(model_lat)

        action_idx = int(action)
        action_counts[C.Action(action_idx).name] += 1

        # Check if chosen action violated physical validity
        if not valid_mask[action_idx]:
            invalid_action_attempts += 1

        # Track unique obstacle/junction/narrow opportunities
        # Turn opportunity
        if obs[11] > 0.5:
            turn_id = f"turn_{prev_cell_idx}"
            if active_turn_id != turn_id:
                turn_opps += 1
                active_turn_id = turn_id

        # Jump opportunity (current must_jump or lookahead next_must_jump)
        if obs[6] > 0.5 or obs[15] > 0.5:
            target_cell = prev_cell_idx if obs[6] > 0.5 else prev_cell_idx + 1
            jump_id = f"jump_{target_cell}"
            if active_jump_id != jump_id:
                jump_opps += 1
                active_jump_id = jump_id

        # Slide opportunity (current must_slide or lookahead next_must_slide)
        if obs[7] > 0.5 or obs[16] > 0.5:
            target_cell = prev_cell_idx if obs[7] > 0.5 else prev_cell_idx + 1
            slide_id = f"slide_{target_cell}"
            if active_slide_id != slide_id:
                slide_opps += 1
                active_slide_id = slide_id

        # Narrow bridge opportunity (narrow_target_lane active: safe lane != 0.5)
        lane_norm = float(obs[28])
        narrow_norm = float(obs[29])
        is_narrow_active = bool(abs(narrow_norm - 0.5) > 0.05)
        if is_narrow_active:
            narrow_id = f"narrow_{prev_cell_idx}"
            if active_narrow_id != narrow_id:
                narrow_opps += 1
                active_narrow_id = narrow_id

        # Unnecessary action on clear centered straight track
        narrow_aligned = not (is_narrow_active and abs(lane_norm - narrow_norm) > 0.06)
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
            if action_idx != int(C.Action.NOOP):
                unnecessary_actions += 1

        # Advance environment
        next_obs, reward, terminated, truncated, next_info = env.step(action)
        t_loop_1 = time.perf_counter()
        loop_latencies.append((t_loop_1 - t_loop_0) * 1000.0)

        total_reward += reward
        steps += 1
        prev_cell_idx = getattr(env, "_cell_index", prev_cell_idx + 1)

        obs = next_obs
        info = next_info

        if steps >= max_steps and not terminated:
            truncated = True

        if terminated or truncated:
            break

    raw_state_final = info.get("raw_state", {})
    final_distance = float(raw_state_final.get("distance", start_distance))
    distance_gained = max(0.0, final_distance - start_distance)
    stumbles = int(raw_state_final.get("stumble_count", 0))
    death_type = info.get("death_type") if terminated else None

    # Failure attribution
    failed_jump = bool(terminated and (obs[6] > 0.5 or obs[15] > 0.5 or death_type in {2, 4}))
    failed_slide = bool(terminated and (obs[7] > 0.5 or obs[16] > 0.5 or death_type in {3, 5}))
    failed_turn = bool(terminated and (obs[11] > 0.5 or (death_type == 1 and not failed_jump and not failed_slide and abs(obs[29] - 0.5) <= 0.05)))
    failed_narrow = bool(terminated and death_type == 1 and abs(obs[29] - 0.5) > 0.05 and not failed_turn)

    jump_successes = max(0, jump_opps - (1 if failed_jump and jump_opps > 0 else 0))
    slide_successes = max(0, slide_opps - (1 if failed_slide and slide_opps > 0 else 0))
    turn_successes = max(0, turn_opps - (1 if failed_turn and turn_opps > 0 else 0))
    narrow_successes = max(0, narrow_opps - (1 if failed_narrow and narrow_opps > 0 else 0))

    record: dict[str, Any] = {
        "agent": agent_name,
        "checkpoint_id": checkpoint_id,
        "scenario_type": scenario_type,
        "seed": seed,
        "start_distance": start_distance,
        "final_distance": final_distance,
        "distance_gained": distance_gained,
        "episode_steps": steps,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "death_type": death_type,
        "stumbles": stumbles,
        "total_reward": total_reward,
        "jump_attempts": jump_opps,
        "jump_successes": jump_successes,
        "slide_attempts": slide_opps,
        "slide_successes": slide_successes,
        "turn_attempts": turn_opps,
        "turn_successes": turn_successes,
        "narrow_attempts": narrow_opps,
        "narrow_successes": narrow_successes,
        "invalid_action_attempts": invalid_action_attempts,
        "unnecessary_action_count": unnecessary_actions,
        "clear_straight_steps": clear_straight_steps,
        "total_decisions": steps,
        "model_latency_mean_ms": float(np.mean(model_latencies)) if model_latencies else 0.0,
        "model_latency_median_ms": float(np.median(model_latencies)) if model_latencies else 0.0,
        "model_latency_p95_ms": float(np.percentile(model_latencies, 95)) if model_latencies else 0.0,
        "loop_latency_mean_ms": float(np.mean(loop_latencies)) if loop_latencies else 0.0,
        "loop_latency_p95_ms": float(np.percentile(loop_latencies, 95)) if loop_latencies else 0.0,
    }
    for act_name, count in action_counts.items():
        record[f"act_{act_name}"] = count

    return record


def build_candidate_agents() -> dict[str, tuple[Any, str]]:
    """Instantiate the 6 candidate evaluation agents with metadata."""
    stage2_path = PROJECT_ROOT / "checkpoints" / "stage2_hard_neg.pt"
    stage3_path = PROJECT_ROOT / "checkpoints" / "stage3_feedback.pt"
    m5_path = PROJECT_ROOT / "backups" / "baseline_m5" / "checkpoints" / "stage2_hard_neg.pt"

    agents: dict[str, tuple[Any, str]] = {}

    # 1. Stage 2 Candidate
    if stage2_path.exists():
        h2 = compute_sha256(stage2_path)[:12]
        agents["Stage 2 (Hard Neg)"] = (
            SystemOneAgent(checkpoint_path=stage2_path),
            f"stage2_hard_neg.pt ({h2})",
        )

    # 2. Stage 3 Candidate
    if stage3_path.exists():
        h3 = compute_sha256(stage3_path)[:12]
        agents["Stage 3 (Feedback)"] = (
            SystemOneAgent(checkpoint_path=stage3_path),
            f"stage3_feedback.pt ({h3})",
        )

    # 3. Preserved Baseline M5
    if m5_path.exists():
        hm5 = compute_sha256(m5_path)[:12]
        agents["Preserved M5 Baseline"] = (
            SystemOneAgent(checkpoint_path=m5_path),
            f"baseline_m5_stage2.pt ({hm5})",
        )

    # 4. Rule-Based Agent
    agents["Rule-Based"] = (RuleBasedAgent(), "RuleBasedAgent (N/A)")

    # 5. PPO Baseline
    try:
        agents["PPO Baseline"] = (PPOAgent(), "TempleRun-RL PPO v1 (N/A)")
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"Warning: Failed to load PPO baseline: {e}")

    # 6. Random (Masked) Agent
    agents["Random (Masked)"] = (RandomAgent(masked=True, seed=42), "RandomMasked (N/A)")

    return agents


def run_paired_benchmark(
    seeds: list[int],
    scenario_type: str = "standard",
    sim_config: dict[str, Any] | None = None,
    max_steps: int = 2000,
    agents: dict[str, tuple[Any, str]] | None = None,
) -> pd.DataFrame:
    """Execute paired benchmark across all candidate agents on identical seeds."""
    if agents is None:
        agents = build_candidate_agents()

    env = sim.TempleRunSimEnv(config=sim_config)
    records: list[dict[str, Any]] = []

    print("\n" + "=" * 80)
    print(f"RUNNING PAIRED BENCHMARK [{scenario_type.upper()}] — {len(seeds)} SEEDS × {len(agents)} AGENTS")
    print("=" * 80)

    for seed_idx, seed in enumerate(seeds):
        print(f"\n[Seed {seed_idx+1:03d}/{len(seeds):03d} | seed={seed}]")
        for agent_name, (agent, ckpt_id) in agents.items():
            ep_rec = run_independent_episode(
                env=env,
                agent=agent,
                seed=seed,
                scenario_type=scenario_type,
                agent_name=agent_name,
                checkpoint_id=ckpt_id,
                max_steps=max_steps,
            )
            records.append(ep_rec)
            status_str = "TRUNCATED" if ep_rec["truncated"] else f"DIED(type={ep_rec['death_type']})"
            print(
                f"  {agent_name:<24} | DistGained: {ep_rec['distance_gained']:>7.1f}m | "
                f"Steps: {ep_rec['episode_steps']:>4d} | {status_str:<15} | "
                f"ModelLat: {ep_rec['model_latency_mean_ms']:.3f}ms | LoopLat: {ep_rec['loop_latency_mean_ms']:.3f}ms"
            )

    return pd.DataFrame(records)


def compute_aggregate_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute aggregate statistical summary with mathematically safe denominators."""
    summary_rows = []

    for (agent_name, scenario), grp in df.groupby(["agent", "scenario_type"]):
        total_steps = max(1, int(grp["episode_steps"].sum()))
        j_opps = int(grp["jump_attempts"].sum())
        s_opps = int(grp["slide_attempts"].sum())
        t_opps = int(grp["turn_attempts"].sum())
        n_opps = int(grp["narrow_attempts"].sum())
        clr_steps = max(1, int(grp["clear_straight_steps"].sum()))
        n_episodes = len(grp)

        act_dist = {
            C.Action(i).name: round(float(grp[f"act_{C.Action(i).name}"].sum() / total_steps), 4)
            for i in range(C.N_ACTIONS)
        }

        dist_arr = grp["distance_gained"].to_numpy()

        summary_rows.append(
            {
                "agent": agent_name,
                "scenario_type": scenario,
                "episodes": n_episodes,
                "mean_distance_gained": float(np.mean(dist_arr)),
                "median_distance_gained": float(np.median(dist_arr)),
                "std_distance_gained": float(np.std(dist_arr)),
                "p10_distance_gained": float(np.percentile(dist_arr, 10)),
                "p90_distance_gained": float(np.percentile(dist_arr, 90)),
                "min_distance_gained": float(np.min(dist_arr)),
                "max_distance_gained": float(np.max(dist_arr)),
                "mean_steps": float(grp["episode_steps"].mean()),
                "collision_rate": float(grp["terminated"].mean()),
                "truncation_rate": float(grp["truncated"].mean()),
                "mean_stumbles": float(grp["stumbles"].mean()),
                "jump_success_rate": float(grp["jump_successes"].sum() / j_opps) if j_opps > 0 else np.nan,
                "slide_success_rate": float(grp["slide_successes"].sum() / s_opps) if s_opps > 0 else np.nan,
                "junction_completion_rate": float(grp["turn_successes"].sum() / t_opps) if t_opps > 0 else np.nan,
                "narrow_bridge_success_rate": float(grp["narrow_successes"].sum() / n_opps) if n_opps > 0 else np.nan,
                "unnecessary_action_rate": float(grp["unnecessary_action_count"].sum() / clr_steps),
                "invalid_action_rate": float(grp["invalid_action_attempts"].sum() / total_steps),
                "model_latency_mean_ms": float(grp["model_latency_mean_ms"].mean()),
                "model_latency_median_ms": float(grp["model_latency_median_ms"].mean()),
                "model_latency_p95_ms": float(grp["model_latency_p95_ms"].mean()),
                "loop_latency_mean_ms": float(grp["loop_latency_mean_ms"].mean()),
                "loop_latency_p95_ms": float(grp["loop_latency_p95_ms"].mean()),
                "action_distribution": str(act_dist),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return summary_df.sort_values(by=["scenario_type", "mean_distance_gained"], ascending=[True, False]).reset_index(drop=True)


def compute_paired_differences(
    df: pd.DataFrame,
    agent_a: str = "Stage 3 (Feedback)",
    agent_b: str = "Stage 2 (Hard Neg)",
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute paired differences (A - B) and 95% bootstrap confidence intervals per scenario."""
    results: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(seed)

    scenarios = df["scenario_type"].unique()

    for scen in scenarios:
        sub_df = df[df["scenario_type"] == scen]
        piv = sub_df.pivot(index="seed", columns="agent", values="distance_gained")
        if agent_a not in piv.columns or agent_b not in piv.columns:
            continue

        valid_piv = piv[[agent_a, agent_b]].dropna()
        n_pairs = len(valid_piv)
        diffs = (valid_piv[agent_a] - valid_piv[agent_b]).to_numpy()

        mean_diff = float(np.mean(diffs))
        median_diff = float(np.median(diffs))
        std_diff = float(np.std(diffs, ddof=1)) if n_pairs > 1 else 0.0

        # Paired tests
        t_stat, t_pval = stats.ttest_rel(valid_piv[agent_a], valid_piv[agent_b])
        try:
            w_res = stats.wilcoxon(valid_piv[agent_a], valid_piv[agent_b])
            w_stat, w_pval = float(w_res.statistic), float(w_res.pvalue)
        except ValueError:
            w_stat, w_pval = float("nan"), float("nan")

        # Bootstrap resampling (10,000 iterations)
        boot_means = np.empty(n_bootstrap, dtype=float)
        boot_medians = np.empty(n_bootstrap, dtype=float)

        for b in range(n_bootstrap):
            idx = rng.integers(0, n_pairs, size=n_pairs)
            sample_diffs = diffs[idx]
            boot_means[b] = np.mean(sample_diffs)
            boot_medians[b] = np.median(sample_diffs)

        mean_ci_lower = float(np.percentile(boot_means, 2.5))
        mean_ci_upper = float(np.percentile(boot_means, 97.5))
        median_ci_lower = float(np.percentile(boot_medians, 2.5))
        median_ci_upper = float(np.percentile(boot_medians, 97.5))

        # Check step-cap truncation overlap
        trunc_piv = sub_df.pivot(index="seed", columns="agent", values="truncated")
        both_trunc = int(((trunc_piv[agent_a] == True) & (trunc_piv[agent_b] == True)).sum())

        results[scen] = {
            "n_pairs": n_pairs,
            "mean_diff": mean_diff,
            "median_diff": median_diff,
            "std_diff": std_diff,
            "mean_95_ci": (mean_ci_lower, mean_ci_upper),
            "median_95_ci": (median_ci_lower, median_ci_upper),
            "t_stat": float(t_stat),
            "t_pval": float(t_pval),
            "wilcoxon_stat": w_stat,
            "wilcoxon_pval": w_pval,
            "both_truncated_seeds": both_trunc,
        }

    return results


def run_latency_profile(
    checkpoint_path: str | Path,
    num_iterations: int = 10000,
    warmup: int = 500,
    num_threads: int = 1,
) -> dict[str, float]:
    """Isolate and profile model-only CPU inference under warm-up and thread control."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)

    agent = SystemOneAgent(checkpoint_path=checkpoint_path)
    engine = agent.engine

    # Dummy observation vector (39 features)
    dummy_obs = np.random.uniform(0.0, 1.0, size=(39,)).astype(np.float32)
    dummy_mask = np.ones(7, dtype=bool)

    # Warmup
    for _ in range(warmup):
        _ = engine.predict(dummy_obs, action_mask=dummy_mask)

    # Repeated measurement
    latencies = np.empty(num_iterations, dtype=float)
    for i in range(num_iterations):
        t0 = time.perf_counter()
        _ = engine.predict(dummy_obs, action_mask=dummy_mask)
        latencies[i] = (time.perf_counter() - t0) * 1000.0

    torch.set_num_threads(prev_threads)

    return {
        "num_threads": num_threads,
        "iterations": num_iterations,
        "mean_ms": float(np.mean(latencies)),
        "median_ms": float(np.median(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "throughput_fps": float(1000.0 / np.mean(latencies)) if np.mean(latencies) > 0 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Independent Multi-Agent Benchmark Harness")
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes per agent per scenario.")
    parser.add_argument("--steps", type=int, default=2000, help="Max steps per episode.")
    parser.add_argument("--standard-start-seed", type=int, default=10000, help="Starting seed for standard benchmark.")
    parser.add_argument("--late-start-seed", type=int, default=20000, help="Starting seed for late-game benchmark.")
    parser.add_argument("--out-dir", type=str, default="results", help="Output directory for CSVs.")
    parser.add_argument("--smoke-test", action="store_true", help="Run quick 3-episode smoke test.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        print(">>> RUNNING SMOKE TEST (3 episodes) <<<")
        std_seeds = [9990, 9991, 9992]
        late_seeds = [9995, 9996, 9997]
    else:
        std_seeds = [args.standard_start_seed + i * 17 for i in range(args.episodes)]
        late_seeds = [args.late_start_seed + i * 17 for i in range(args.episodes)]

    agents = build_candidate_agents()

    # 1. Standard Benchmark Run
    std_df = run_paired_benchmark(
        seeds=std_seeds,
        scenario_type="standard",
        sim_config=None,
        max_steps=args.steps,
        agents=agents,
    )

    # 2. Late-Game Benchmark Run
    late_config = {
        "start_distance": 350.0,
        "curriculum_max_start_dist": 2250.0,
        "curriculum_deep_start_frac": 1.0,
    }
    late_df = run_paired_benchmark(
        seeds=late_seeds,
        scenario_type="late_game",
        sim_config=late_config,
        max_steps=args.steps,
        agents=agents,
    )

    full_df = pd.concat([std_df, late_df], ignore_index=True)

    # Save per-episode records
    episodes_csv = out_dir / "paired_benchmark_episodes.csv"
    full_df.to_csv(episodes_csv, index=False)
    print(f"\nSaved raw episode records to: {episodes_csv}")

    # Compute and save aggregate summary
    summary_df = compute_aggregate_summary(full_df)
    summary_csv = out_dir / "paired_benchmark_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved aggregate summary to: {summary_csv}")

    # Compute paired statistical comparison (Stage 3 vs Stage 2)
    paired_stats = compute_paired_differences(full_df, agent_a="Stage 3 (Feedback)", agent_b="Stage 2 (Hard Neg)")
    print("\n" + "=" * 80)
    print("PAIRED STATISTICAL DIFFERENCES: STAGE 3 (Feedback) minus STAGE 2 (Hard Neg)")
    print("=" * 80)
    for scen, s in paired_stats.items():
        print(f"Scenario: {scen.upper()} ({s['n_pairs']} pairs)")
        print(f"  Mean Difference     : {s['mean_diff']:+.2f} m (95% CI: [{s['mean_95_ci'][0]:+.2f}, {s['mean_95_ci'][1]:+.2f}])")
        print(f"  Median Difference   : {s['median_diff']:+.2f} m (95% CI: [{s['median_95_ci'][0]:+.2f}, {s['median_95_ci'][1]:+.2f}])")
        print(f"  Paired t-test       : t = {s['t_stat']:.3f}, p = {s['t_pval']:.4e}")
        print(f"  Wilcoxon Signed-Rank: W = {s['wilcoxon_stat']:.1f}, p = {s['wilcoxon_pval']:.4e}")
        print(f"  Mutual Truncations  : {s['both_truncated_seeds']}/{s['n_pairs']}")

    print("\nLeaderboard Summary:")
    disp_cols = ["agent", "scenario_type", "mean_distance_gained", "median_distance_gained", "jump_success_rate", "slide_success_rate", "junction_completion_rate", "model_latency_mean_ms"]
    print(summary_df[disp_cols].to_string(index=False))


if __name__ == "__main__":
    main()
