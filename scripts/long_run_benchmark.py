"""Long-Run Mastery Benchmark Harness (Milestone 5).

Evaluates Stage 7 Contrastive Dual-Encoder against Stage 6 DAgger, Stage 5C,
Stage 3, RuleBased, and the shipped TempleRun-RL PPO Baseline.

Evaluates on:
- World A (DEFAULT_SIM_CONFIG, legacy zero-buffer instant turn world)
- World B (sim_world.json, device-calibrated turn approach buffer & latencies)

Uses 100 untouched evaluation seeds (30000 + i*17), max_episode_steps=15000,
single-thread CPU execution, strict physical action masking, and paired statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import templerun_rl.constants as C
import templerun_rl.sim_env as sim
import torch
from scipy import stats

from agents.system1_agent import SystemOneAgent
from baselines.ppo_adapter import PPOAgent
from baselines.rule_based_agent import RuleBasedAgent
from game.action_controller import compute_action_mask


def compute_sha256(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        return "NOT_FOUND"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_world_config(world: str) -> dict[str, Any]:
    if world.upper() == "A":
        return dict(sim.DEFAULT_SIM_CONFIG)
    world_b_path = PROJECT_ROOT / "TempleRun-RL" / "configs" / "sim_world.json"
    if world_b_path.exists():
        with open(world_b_path, encoding="utf-8") as f:
            sw = json.load(f)
    else:
        sw = {}
    return {
        "turn_approach_buffer": True,
        "turn_linger_frames": 3,
        **sw,
    }


def run_episode(
    env: sim.TempleRunSimEnv,
    agent: Any,
    seed: int,
    agent_name: str,
    max_steps: int = 15000,
    allow_approach_turn: bool = False,
) -> dict[str, Any]:
    if hasattr(agent, "reset"):
        agent.reset()

    obs, info = env.reset(seed=seed)
    raw_state_init = info.get("raw_state", {})
    start_distance = float(raw_state_init.get("distance", 0.0))

    total_reward = 0.0
    steps = 0
    model_latencies: list[float] = []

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
        valid_mask = compute_action_mask(obs[:39], allow_approach_turn=allow_approach_turn)

        t0 = time.perf_counter()
        action = agent.predict(obs, info)
        t1 = time.perf_counter()

        model_lat = (t1 - t0) * 1000.0
        model_latencies.append(model_lat)

        action_idx = int(action)
        action_counts[C.Action(action_idx).name] += 1

        if not valid_mask[action_idx]:
            invalid_action_attempts += 1

        # Turn opportunity
        if obs[11] > 0.5:
            turn_id = f"turn_{prev_cell_idx}"
            if active_turn_id != turn_id:
                turn_opps += 1
                active_turn_id = turn_id

        # Jump opportunity
        if obs[6] > 0.5 or obs[15] > 0.5:
            target_cell = prev_cell_idx if obs[6] > 0.5 else prev_cell_idx + 1
            jump_id = f"jump_{target_cell}"
            if active_jump_id != jump_id:
                jump_opps += 1
                active_jump_id = jump_id

        # Slide opportunity
        if obs[7] > 0.5 or obs[16] > 0.5:
            target_cell = prev_cell_idx if obs[7] > 0.5 else prev_cell_idx + 1
            slide_id = f"slide_{target_cell}"
            if active_slide_id != slide_id:
                slide_opps += 1
                active_slide_id = slide_id

        # Narrow bridge tracking
        lane_norm = float(obs[28])
        narrow_norm = float(obs[29])
        is_narrow_active = narrow_norm < 0.40 or narrow_norm > 0.60
        if is_narrow_active:
            narrow_id = f"narrow_{prev_cell_idx}"
            if active_narrow_id != narrow_id:
                narrow_opps += 1
                active_narrow_id = narrow_id

        # Unnecessary action on clear centered straight track
        is_clear_centered = (
            obs[11] <= 0.5
            and obs[12] <= 0.5
            and obs[6] <= 0.5
            and obs[7] <= 0.5
            and obs[15] <= 0.5
            and obs[16] <= 0.5
            and 0.42 <= lane_norm <= 0.58
            and not is_narrow_active
            and obs[3] > 0.5
            and obs[2] <= 0.5
        )
        if is_clear_centered:
            clear_straight_steps += 1
            if action_idx != int(C.Action.NOOP):
                unnecessary_actions += 1

        next_obs, reward, terminated, truncated, next_info = env.step(action)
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
    death_type = int(info.get("death_type") or 0) if terminated else 0

    record = {
        "agent": agent_name,
        "seed": seed,
        "start_distance": start_distance,
        "final_distance": final_distance,
        "distance_gained": distance_gained,
        "steps": steps,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "death_type": death_type,
        "stumbles": stumbles,
        "total_reward": total_reward,
        "jump_opps": jump_opps,
        "slide_opps": slide_opps,
        "turn_opps": turn_opps,
        "narrow_opps": narrow_opps,
        "invalid_action_attempts": invalid_action_attempts,
        "unnecessary_actions": unnecessary_actions,
        "clear_straight_steps": clear_straight_steps,
        "unnecessary_action_rate": (unnecessary_actions / max(1, clear_straight_steps)),
        "latency_mean_ms": float(np.mean(model_latencies)) if model_latencies else 0.0,
        "latency_median_ms": float(np.median(model_latencies)) if model_latencies else 0.0,
        "latency_p95_ms": float(np.percentile(model_latencies, 95)) if model_latencies else 0.0,
        "latency_p99_ms": float(np.percentile(model_latencies, 99)) if model_latencies else 0.0,
    }
    for act_name, count in action_counts.items():
        record[f"act_{act_name}"] = count
    return record


def _evaluate_agent_worker(
    agent_name: str,
    agent_kind: str,
    ckpt_path: str,
    allow_approach_turn: bool,
    sim_cfg: dict[str, Any],
    seeds: list[int],
    max_steps: int,
) -> tuple[str, list[dict[str, Any]]]:
    """Worker process evaluating one agent across all seeds with single-thread PyTorch CPU."""
    torch.set_num_threads(1)
    env = sim.TempleRunSimEnv(config=sim_cfg, max_episode_steps=max_steps, reward_mode="distance")

    if agent_kind == "system1":
        ag = SystemOneAgent(checkpoint_path=ckpt_path, allow_approach_turn=allow_approach_turn)
    elif agent_kind == "ppo":
        ag = PPOAgent(model_path=ckpt_path)
    elif agent_kind == "rule_based":
        ag = RuleBasedAgent(env)
    else:
        raise ValueError(f"Unknown agent kind: {agent_kind}")

    recs: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    n_seeds = len(seeds)
    for idx, seed in enumerate(seeds):
        rec = run_episode(
            env,
            ag,
            seed,
            agent_name,
            max_steps=max_steps,
            allow_approach_turn=allow_approach_turn,
        )
        recs.append(rec)
        if (idx + 1) % 25 == 0 or (idx + 1) == n_seeds:
            elapsed = time.perf_counter() - t_start
            cur_dists = [r["distance_gained"] for r in recs]
            print(
                f"  [{agent_name} {idx+1:3d}/{n_seeds}] mean={np.mean(cur_dists):.1f}m "
                f"med={np.median(cur_dists):.1f}m max={np.max(cur_dists):.1f}m ({elapsed:.1f}s)",
                flush=True,
            )
    return agent_name, recs


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 10000, alpha: float = 0.05) -> tuple[float, float]:
    if len(diffs) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(42)
    boot_means = np.empty(n_boot)
    n = len(diffs)
    for i in range(n_boot):
        sample = rng.choice(diffs, size=n, replace=True)
        boot_means[i] = sample.mean()
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def run_benchmark(
    worlds: list[str],
    num_episodes: int = 100,
    max_steps: int = 15000,
    output_path: Path | None = None,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    eval_seeds = [30000 + i * 17 for i in range(num_episodes)]

    all_results: dict[str, Any] = {}

    for w in worlds:
        w = w.upper()
        print("\n========================================================")
        print(f"  RUNNING BENCHMARK: WORLD {w} ({num_episodes} EPISODES, MAX {max_steps} STEPS)")
        print("========================================================")

        sim_cfg = load_world_config(w)

        # Build agent specifications for parallel rollout
        agent_specs: list[dict[str, Any]] = []
        if w == "B":
            # Primary competition world against shipped PPO baseline
            s7_path = PROJECT_ROOT / "checkpoints" / "stage7_world_b.pt"
            s6_path = PROJECT_ROOT / "checkpoints" / "stage6_dagger_b.pt"
            s5c_path = PROJECT_ROOT / "checkpoints" / "stage5_candidate_c.pt"
            ppo_path = PROJECT_ROOT / "TempleRun-RL" / "models" / "templerun_runner_v1.zip"

            if s7_path.exists():
                agent_specs.append({"name": "Stage 7 (PPO-Mastery)", "kind": "system1", "path": str(s7_path), "allow_approach": True})
            if s6_path.exists():
                agent_specs.append({"name": "Stage 6 (DAgger)", "kind": "system1", "path": str(s6_path), "allow_approach": True})
            if s5c_path.exists():
                agent_specs.append({"name": "Stage 5C", "kind": "system1", "path": str(s5c_path), "allow_approach": True})
            if ppo_path.exists():
                agent_specs.append({"name": "PPO Baseline (Shipped)", "kind": "ppo", "path": str(ppo_path), "allow_approach": True})
        else:
            # World A: Regression world
            s7_path = PROJECT_ROOT / "checkpoints" / "stage7_world_a.pt"
            s6_path = PROJECT_ROOT / "checkpoints" / "stage6_dagger_a.pt"
            s5c_path = PROJECT_ROOT / "checkpoints" / "stage5_candidate_c.pt"
            s3_path = PROJECT_ROOT / "checkpoints" / "stage3_feedback.pt"

            if s7_path.exists():
                agent_specs.append({"name": "Stage 7 (PPO-Mastery)", "kind": "system1", "path": str(s7_path), "allow_approach": False})
            if s6_path.exists():
                agent_specs.append({"name": "Stage 6 (DAgger)", "kind": "system1", "path": str(s6_path), "allow_approach": False})
            if s5c_path.exists():
                agent_specs.append({"name": "Stage 5C", "kind": "system1", "path": str(s5c_path), "allow_approach": False})
            if s3_path.exists():
                agent_specs.append({"name": "Stage 3 (Baseline)", "kind": "system1", "path": str(s3_path), "allow_approach": False})
            agent_specs.append({"name": "Rule-Based", "kind": "rule_based", "path": "", "allow_approach": False})

        world_episodes: dict[str, list[dict[str, Any]]] = {}

        print(f"Launching {len(agent_specs)} agents in parallel on 4 CPU workers...")
        with ProcessPoolExecutor(max_workers=min(4, len(agent_specs))) as pool:
            futures = [
                pool.submit(
                    _evaluate_agent_worker,
                    spec["name"],
                    spec["kind"],
                    spec["path"],
                    spec["allow_approach"],
                    sim_cfg,
                    eval_seeds,
                    max_steps,
                )
                for spec in agent_specs
            ]
            for fut in as_completed(futures):
                ag_name, recs = fut.result()
                world_episodes[ag_name] = recs
                dists = [r["distance_gained"] for r in recs]
                print(
                    f"\n[DONE {ag_name} ({w})] mean={np.mean(dists):.1f}m "
                    f"med={np.median(dists):.1f}m max={np.max(dists):.1f}m",
                    flush=True,
                )

        # Summarize World Results
        world_summary: dict[str, Any] = {}
        for ag_name, recs in world_episodes.items():
            dists = np.array([r["distance_gained"] for r in recs])
            truncs = np.array([r["truncated"] for r in recs])
            terms = np.array([r["terminated"] for r in recs])
            invalids = sum(r["invalid_action_attempts"] for r in recs)
            unnecessary = [r["unnecessary_action_rate"] for r in recs]
            lat_mean = [r["latency_mean_ms"] for r in recs]
            lat_med = [r["latency_median_ms"] for r in recs]
            lat_p99 = [r["latency_p99_ms"] for r in recs]

            death_mix: dict[int, int] = {}
            for r in recs:
                dt = r["death_type"]
                death_mix[dt] = death_mix.get(dt, 0) + 1

            world_summary[ag_name] = {
                "count": len(dists),
                "mean_distance": float(np.mean(dists)),
                "std_distance": float(np.std(dists, ddof=1)) if len(dists) > 1 else 0.0,
                "median_distance": float(np.median(dists)),
                "p10_distance": float(np.percentile(dists, 10)),
                "p90_distance": float(np.percentile(dists, 90)),
                "max_distance": float(np.max(dists)),
                "truncation_rate": float(np.mean(truncs)),
                "collision_rate": float(np.mean(terms)),
                "rate_ge_5000m": float(np.mean(dists >= 5000.0)),
                "rate_ge_10000m": float(np.mean(dists >= 10000.0)),
                "rate_ge_16782m": float(np.mean(dists >= 16782.0)),
                "invalid_action_attempts": int(invalids),
                "mean_unnecessary_action_rate": float(np.mean(unnecessary)),
                "latency_mean_ms": float(np.mean(lat_mean)),
                "latency_median_ms": float(np.mean(lat_med)),
                "latency_p99_ms": float(np.mean(lat_p99)),
                "death_type_distribution": death_mix,
            }

        # Paired differences against Stage 7
        stage7_key = "Stage 7 (PPO-Mastery)"
        paired_analysis: dict[str, Any] = {}
        if stage7_key in world_episodes:
            s7_dists = np.array([r["distance_gained"] for r in world_episodes[stage7_key]])
            for ag_name, recs in world_episodes.items():
                if ag_name == stage7_key:
                    continue
                comp_dists = np.array([r["distance_gained"] for r in recs])
                diffs = s7_dists - comp_dists
                ci_lo, ci_hi = bootstrap_ci(diffs)
                wins = int(np.sum(diffs > 0.0))
                losses = int(np.sum(diffs < 0.0))
                ties = int(np.sum(diffs == 0.0))

                # Wilcoxon signed rank test
                nonzero = diffs[diffs != 0.0]
                if len(nonzero) > 10:
                    try:
                        _, p_val = stats.wilcoxon(nonzero)
                    except (ValueError, RuntimeError):
                        p_val = 1.0
                else:
                    p_val = 1.0

                paired_analysis[ag_name] = {
                    "mean_diff": float(np.mean(diffs)),
                    "median_diff": float(np.median(diffs)),
                    "ci_95_lo": float(ci_lo),
                    "ci_95_hi": float(ci_hi),
                    "wins": wins,
                    "losses": losses,
                    "ties": ties,
                    "win_rate": float(wins / len(diffs)),
                    "wilcoxon_p": float(p_val),
                }

        all_results[f"World_{w}"] = {
            "summary": world_summary,
            "paired_with_stage7": paired_analysis,
            "raw_episodes": world_episodes,
        }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n[Saved full results to {output_path}]")

    return all_results


def print_comparison_table(results: dict[str, Any]) -> None:
    for world_key, data in results.items():
        summary = data["summary"]
        paired = data.get("paired_with_stage7", {})

        print("\n==========================================================================================")
        print(f"                                   {world_key} SUMMARY TABLE")
        print("==========================================================================================")
        header = f"{'Agent':<25} | {'Mean (m)':>9} | {'Median (m)':>10} | {'P10 (m)':>8} | {'Max (m)':>9} | {'>=5km':>6} | {'>=10km':>6} | {'Latency':>8}"
        print(header)
        print("-" * len(header))
        for ag_name, s in summary.items():
            print(
                f"{ag_name:<25} | {s['mean_distance']:9.1f} | {s['median_distance']:10.1f} | "
                f"{s['p10_distance']:8.1f} | {s['max_distance']:9.1f} | "
                f"{s['rate_ge_5000m']*100:5.1f}% | {s['rate_ge_10000m']*100:5.1f}% | {s['latency_median_ms']:7.3f}ms"
            )

        if paired:
            print("\n--- Paired Difference vs Stage 7 (Stage 7 - Competitor) ---")
            p_header = f"{'Competitor':<25} | {'Mean Diff':>10} | {'95% CI':>20} | {'Win Rate':>9} | {'Wilcoxon p':>10}"
            print(p_header)
            print("-" * len(p_header))
            for comp_name, p in paired.items():
                ci_str = f"[{p['ci_95_lo']:+.1f}, {p['ci_95_hi']:+.1f}]"
                print(
                    f"{comp_name:<25} | {p['mean_diff']:+10.1f} | {ci_str:>20} | "
                    f"{p['win_rate']*100:8.1f}% | {p['wilcoxon_p']:10.4e}"
                )


def main():
    p = argparse.ArgumentParser(description="Long-run mastery benchmark.")
    p.add_argument("--worlds", nargs="+", default=["B", "A"], help="Worlds to benchmark ('A', 'B')")
    p.add_argument("--episodes", type=int, default=100, help="Episodes per agent")
    p.add_argument("--max-steps", type=int, default=15000, help="Max episode steps")
    p.add_argument(
        "--output",
        type=str,
        default="results/long_run_mastery_benchmark.json",
        help="Path to save output JSON",
    )
    args = p.parse_args()

    res = run_benchmark(
        worlds=args.worlds,
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        output_path=Path(args.output),
    )
    print_comparison_table(res)


if __name__ == "__main__":
    main()
