"""Stage 4 Recovery & Action-Collapse Elimination Benchmark Harness.

Executes paired 100-episode Standard and Late-Game benchmarks comparing:
- Stage 4 (Recovery)
- Stage 3 (Feedback)
- Stage 2 (Hard Neg)
- Preserved M5 Baseline
- Rule-Based Agent

Ensures identical seeds, identical environment configurations, max_episode_steps=3000,
single-thread PyTorch execution, full telemetry tracking, and bootstrap paired analysis.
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
    max_steps: int = 3000,
) -> dict[str, Any]:
    """Run a single closed-loop episode and record complete per-episode telemetry."""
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

        if hasattr(agent, "last_decision") and getattr(agent.last_decision, "latency_ms", None) is not None:
            model_lat = float(agent.last_decision.latency_ms)
        else:
            model_lat = (t_model_1 - t_model_0) * 1000.0
        model_latencies.append(model_lat)

        action_idx = int(action)
        action_counts[C.Action(action_idx).name] += 1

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


def build_evaluation_agents() -> dict[str, tuple[Any, str]]:
    """Build candidate agents for Stage 4 evaluation."""
    agents: dict[str, tuple[Any, str]] = {}

    s4_path = PROJECT_ROOT / "checkpoints" / "stage4_recovery.pt"
    s3_path = PROJECT_ROOT / "checkpoints" / "stage3_feedback.pt"
    s2_path = PROJECT_ROOT / "checkpoints" / "stage2_hard_neg.pt"
    m5_path = PROJECT_ROOT / "backups" / "baseline_m5" / "checkpoints" / "stage2_hard_neg.pt"

    if s4_path.exists():
        h4 = compute_sha256(s4_path)[:12]
        agents["Stage 4 (Recovery)"] = (
            SystemOneAgent(checkpoint_path=s4_path),
            f"stage4_recovery.pt ({h4})",
        )

    if s3_path.exists():
        h3 = compute_sha256(s3_path)[:12]
        agents["Stage 3 (Feedback)"] = (
            SystemOneAgent(checkpoint_path=s3_path),
            f"stage3_feedback.pt ({h3})",
        )

    if s2_path.exists():
        h2 = compute_sha256(s2_path)[:12]
        agents["Stage 2 (Hard Neg)"] = (
            SystemOneAgent(checkpoint_path=s2_path),
            f"stage2_hard_neg.pt ({h2})",
        )

    if m5_path.exists():
        hm5 = compute_sha256(m5_path)[:12]
        agents["Preserved M5 Baseline"] = (
            SystemOneAgent(checkpoint_path=m5_path),
            f"baseline_m5_stage2.pt ({hm5})",
        )

    agents["Rule-Based"] = (RuleBasedAgent(), "RuleBasedAgent (N/A)")

    return agents


def run_paired_benchmark(
    seeds: list[int],
    scenario_type: str = "standard",
    sim_config: dict[str, Any] | None = None,
    max_steps: int = 3000,
    agents: dict[str, tuple[Any, str]] | None = None,
) -> pd.DataFrame:
    """Execute paired benchmark across all candidate agents on identical seeds."""
    if agents is None:
        agents = build_evaluation_agents()

    env = sim.TempleRunSimEnv(config=sim_config, max_episode_steps=max_steps)
    records: list[dict[str, Any]] = []

    print("\n" + "=" * 80)
    print(f"RUNNING BENCHMARK [{scenario_type.upper()}] — {len(seeds)} SEEDS × {len(agents)} AGENTS (max_steps={max_steps})")
    print("=" * 80)

    for seed_idx, seed in enumerate(seeds):
        t0 = time.perf_counter()
        row_str = f"[Seed {seed_idx+1:03d}/{len(seeds):03d} | seed={seed}] "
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
            status_char = "T" if ep_rec["truncated"] else "D"
            row_str += f"{agent_name[:3]}:{ep_rec['distance_gained']:.0f}m({status_char}) "

        t_seed = time.perf_counter() - t0
        if len(seeds) <= 10 or (seed_idx + 1) % 10 == 0 or seed_idx == 0:
            print(f"{row_str} [{t_seed:.2f}s]")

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


def compute_paired_comparison(
    df: pd.DataFrame,
    agent_a: str,
    agent_b: str,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute paired differences (A - B), wins/losses/ties, and 95% bootstrap CI."""
    results: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(seed)

    scenarios = df["scenario_type"].unique()

    for scen in scenarios:
        sub_df = df[df["scenario_type"] == scen]
        piv_dist = sub_df.pivot(index="seed", columns="agent", values="distance_gained")
        piv_trunc = sub_df.pivot(index="seed", columns="agent", values="truncated")
        sub_df.pivot(index="seed", columns="agent", values="terminated")

        if agent_a not in piv_dist.columns or agent_b not in piv_dist.columns:
            continue

        valid = piv_dist[[agent_a, agent_b]].dropna()
        n_pairs = len(valid)
        diffs = (valid[agent_a] - valid[agent_b]).to_numpy()

        a_wins = int((diffs > 1e-3).sum())
        b_wins = int((diffs < -1e-3).sum())
        ties = int((np.abs(diffs) <= 1e-3).sum())

        mean_diff = float(np.mean(diffs))
        median_diff = float(np.median(diffs))
        std_diff = float(np.std(diffs, ddof=1)) if n_pairs > 1 else 0.0

        # Paired tests
        if np.all(np.abs(diffs) <= 1e-6):
            t_stat, t_pval = 0.0, 1.0
            w_stat, w_pval = 0.0, 1.0
        else:
            t_stat, t_pval = stats.ttest_rel(valid[agent_a], valid[agent_b])
            try:
                w_res = stats.wilcoxon(valid[agent_a], valid[agent_b])
                w_stat, w_pval = float(w_res.statistic), float(w_res.pvalue)
            except ValueError:
                w_stat, w_pval = float("nan"), float("nan")

        # Bootstrap resampling
        boot_means = np.empty(n_bootstrap, dtype=float)
        boot_medians = np.empty(n_bootstrap, dtype=float)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n_pairs, size=n_pairs)
            sample_diffs = diffs[idx]
            boot_means[b] = np.mean(sample_diffs)
            boot_medians[b] = np.median(sample_diffs)

        mean_ci = (float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5)))
        median_ci = (float(np.percentile(boot_medians, 2.5)), float(np.percentile(boot_medians, 97.5)))

        both_trunc = int(((piv_trunc[agent_a] == True) & (piv_trunc[agent_b] == True)).sum())

        results[scen] = {
            "n_pairs": n_pairs,
            "agent_a": agent_a,
            "agent_b": agent_b,
            "a_wins": a_wins,
            "a_win_pct": round(a_wins / n_pairs * 100.0, 2),
            "b_wins": b_wins,
            "b_win_pct": round(b_wins / n_pairs * 100.0, 2),
            "ties": ties,
            "tie_pct": round(ties / n_pairs * 100.0, 2),
            "mean_diff": mean_diff,
            "median_diff": median_diff,
            "std_diff": std_diff,
            "mean_95_ci": mean_ci,
            "median_95_ci": median_ci,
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
    """Isolate and profile model-only CPU inference under warm-up and single-thread control."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)

    agent = SystemOneAgent(checkpoint_path=checkpoint_path)
    engine = agent.engine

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
    parser = argparse.ArgumentParser(description="Stage 4 Recovery & Benchmark Harness")
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per scenario.")
    parser.add_argument("--steps", type=int, default=3000, help="Max steps per episode (extended horizon).")
    parser.add_argument("--standard-start-seed", type=int, default=10000)
    parser.add_argument("--late-start-seed", type=int, default=20000)
    parser.add_argument("--smoke-test", action="store_true", help="Run 3 episodes for smoke test.")
    parser.add_argument("--out-dir", type=str, default="results", help="Output directory.")
    args = parser.parse_args()

    # Ensure single thread CPU execution
    torch.set_num_threads(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        print(">>> RUNNING SMOKE TEST (3 episodes, max_steps=1000) <<<")
        std_seeds = [10000, 10017, 10034]
        late_seeds = [20000, 20017, 20034]
        max_steps = 1000
    else:
        std_seeds = [args.standard_start_seed + i * 17 for i in range(args.episodes)]
        late_seeds = [args.late_start_seed + i * 17 for i in range(args.episodes)]
        max_steps = args.steps

    agents = build_evaluation_agents()
    print("Loaded Agents:")
    for name, (_, desc) in agents.items():
        print(f"  {name:<24}: {desc}")

    # 1. Standard Benchmark Run
    t_std_start = time.perf_counter()
    std_df = run_paired_benchmark(
        seeds=std_seeds,
        scenario_type="standard",
        sim_config=None,
        max_steps=max_steps,
        agents=agents,
    )
    t_std_dur = time.perf_counter() - t_std_start

    # 2. Late-Game Benchmark Run
    late_config = {
        "start_distance": 350.0,
        "curriculum_max_start_dist": 2250.0,
        "curriculum_deep_start_frac": 1.0,
    }
    t_late_start = time.perf_counter()
    late_df = run_paired_benchmark(
        seeds=late_seeds,
        scenario_type="late_game",
        sim_config=late_config,
        max_steps=max_steps,
        agents=agents,
    )
    t_late_dur = time.perf_counter() - t_late_start

    full_df = pd.concat([std_df, late_df], ignore_index=True)

    # Save per-episode records
    episodes_csv = out_dir / "stage4_benchmark_episodes.csv"
    full_df.to_csv(episodes_csv, index=False)
    print(f"\nSaved raw episode records to: {episodes_csv}")

    # Compute and save aggregate summary
    summary_df = compute_aggregate_summary(full_df)
    summary_csv = out_dir / "stage4_benchmark_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved aggregate summary to: {summary_csv}")

    # Run paired statistical comparisons
    print("\n" + "=" * 80)
    print("PAIRED STATISTICAL COMPARISON: Stage 4 (Recovery) vs Stage 3 (Feedback)")
    print("=" * 80)
    paired_s4_s3 = compute_paired_comparison(full_df, agent_a="Stage 4 (Recovery)", agent_b="Stage 3 (Feedback)")
    for scen, s in paired_s4_s3.items():
        print(f"\nScenario: {scen.upper()} ({s['n_pairs']} pairs)")
        print(f"  Wins: Stage 4 = {s['a_wins']} ({s['a_win_pct']}%), Stage 3 = {s['b_wins']} ({s['b_win_pct']}%), Ties = {s['ties']} ({s['tie_pct']}%)")
        print(f"  Mean Difference (S4 - S3)  : {s['mean_diff']:+.2f} m (95% CI: [{s['mean_95_ci'][0]:+.2f}, {s['mean_95_ci'][1]:+.2f}])")
        print(f"  Median Difference (S4 - S3): {s['median_diff']:+.2f} m (95% CI: [{s['median_95_ci'][0]:+.2f}, {s['median_95_ci'][1]:+.2f}])")
        print(f"  Paired t-test              : t = {s['t_stat']:.3f}, p = {s['t_pval']:.4e}")
        print(f"  Wilcoxon Signed-Rank       : W = {s['wilcoxon_stat']:.1f}, p = {s['wilcoxon_pval']:.4e}")
        print(f"  Both Truncated             : {s['both_truncated_seeds']}/{s['n_pairs']}")

    print("\n" + "=" * 80)
    print("PAIRED STATISTICAL COMPARISON: Stage 4 (Recovery) vs Stage 2 (Hard Neg)")
    print("=" * 80)
    paired_s4_s2 = compute_paired_comparison(full_df, agent_a="Stage 4 (Recovery)", agent_b="Stage 2 (Hard Neg)")
    for scen, s in paired_s4_s2.items():
        print(f"\nScenario: {scen.upper()} ({s['n_pairs']} pairs)")
        print(f"  Wins: Stage 4 = {s['a_wins']} ({s['a_win_pct']}%), Stage 2 = {s['b_wins']} ({s['b_win_pct']}%), Ties = {s['ties']} ({s['tie_pct']}%)")
        print(f"  Mean Difference (S4 - S2)  : {s['mean_diff']:+.2f} m (95% CI: [{s['mean_95_ci'][0]:+.2f}, {s['mean_95_ci'][1]:+.2f}])")
        print(f"  Median Difference (S4 - S2): {s['median_diff']:+.2f} m (95% CI: [{s['median_95_ci'][0]:+.2f}, {s['median_95_ci'][1]:+.2f}])")
        print(f"  Paired t-test              : t = {s['t_stat']:.3f}, p = {s['t_pval']:.4e}")
        print(f"  Wilcoxon Signed-Rank       : W = {s['wilcoxon_stat']:.1f}, p = {s['wilcoxon_pval']:.4e}")

    # Latency profile
    print("\n" + "=" * 80)
    print("CPU INFERENCE LATENCY PROFILING (10,000 iterations, 1 thread)")
    print("=" * 80)
    lat_s4 = run_latency_profile(PROJECT_ROOT / "checkpoints" / "stage4_recovery.pt")
    lat_s3 = run_latency_profile(PROJECT_ROOT / "checkpoints" / "stage3_feedback.pt")
    lat_s2 = run_latency_profile(PROJECT_ROOT / "checkpoints" / "stage2_hard_neg.pt")
    print(f"Stage 4 Latency: Mean={lat_s4['mean_ms']:.4f}ms, Median={lat_s4['median_ms']:.4f}ms, P95={lat_s4['p95_ms']:.4f}ms, FPS={lat_s4['throughput_fps']:.1f}")
    print(f"Stage 3 Latency: Mean={lat_s3['mean_ms']:.4f}ms, Median={lat_s3['median_ms']:.4f}ms, P95={lat_s3['p95_ms']:.4f}ms, FPS={lat_s3['throughput_fps']:.1f}")
    print(f"Stage 2 Latency: Mean={lat_s2['mean_ms']:.4f}ms, Median={lat_s2['median_ms']:.4f}ms, P95={lat_s2['p95_ms']:.4f}ms, FPS={lat_s2['throughput_fps']:.1f}")

    print("\nBenchmark Leaderboard Summary:")
    disp_cols = [
        "agent",
        "scenario_type",
        "mean_distance_gained",
        "median_distance_gained",
        "collision_rate",
        "truncation_rate",
        "slide_success_rate",
        "narrow_bridge_success_rate",
        "model_latency_mean_ms",
    ]
    print(summary_df[disp_cols].to_string(index=False))
    print(f"\nExecution Duration: Standard={t_std_dur:.1f}s, Late-Game={t_late_dur:.1f}s, Total={t_std_dur+t_late_dur:.1f}s")


if __name__ == "__main__":
    main()
