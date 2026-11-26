"""Extended-Horizon Paired Benchmark for Stage 2 vs Stage 3.

Evaluates whether the 1,000-step ceiling censored surviving runs,
passing explicit max_episode_steps to TempleRunSimEnv and recording
starting distance, distance gained, steps, termination vs truncation.
"""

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

import pandas as pd
import templerun_rl.sim_env as sim

from agents.system1_agent import SystemOneAgent
from scripts.independent_benchmark import compute_sha256, run_independent_episode


def run_extended_benchmark(
    seeds: list[int],
    scenario_type: str = "standard",
    sim_config: dict[str, Any] | None = None,
    max_steps: int = 3000,
    stage2_ckpt: str | Path = "checkpoints/stage2_hard_neg.pt",
    stage3_ckpt: str | Path = "checkpoints/stage3_feedback.pt",
) -> pd.DataFrame:
    """Run paired evaluation between Stage 2 and Stage 3 with extended step horizon."""
    # Explicitly pass max_episode_steps to TempleRunSimEnv
    env = sim.TempleRunSimEnv(config=sim_config, max_episode_steps=max_steps)

    s2_hash = compute_sha256(stage2_ckpt)[:12]
    s3_hash = compute_sha256(stage3_ckpt)[:12]

    agent_s2 = SystemOneAgent(checkpoint_path=stage2_ckpt)
    agent_s3 = SystemOneAgent(checkpoint_path=stage3_ckpt)

    candidates = {
        "Stage 2 (Hard Neg)": (agent_s2, f"stage2_hard_neg.pt ({s2_hash})"),
        "Stage 3 (Feedback)": (agent_s3, f"stage3_feedback.pt ({s3_hash})"),
    }

    records: list[dict[str, Any]] = []

    print("\n" + "=" * 80)
    print(f"EXTENDED HORIZON [{scenario_type.upper()}] — {len(seeds)} SEEDS, MAX_STEPS={max_steps}")
    print("=" * 80)

    for s_idx, seed in enumerate(seeds):
        t_seed_start = time.perf_counter()
        for name, (agent, ckpt_id) in candidates.items():
            ep_rec = run_independent_episode(
                env=env,
                agent=agent,
                seed=seed,
                scenario_type=scenario_type,
                agent_name=name,
                checkpoint_id=ckpt_id,
                max_steps=max_steps,
            )
            ep_rec["max_episode_steps_setting"] = max_steps
            records.append(ep_rec)

        t_seed_elapsed = time.perf_counter() - t_seed_start
        # Print progress every 10 seeds or on smoke test
        if len(seeds) <= 10 or (s_idx + 1) % 10 == 0 or s_idx == 0:
            rec_s2 = records[-2]
            rec_s3 = records[-1]
            print(
                f"[Seed {s_idx+1:03d}/{len(seeds):03d} | seed={seed} ({t_seed_elapsed:.2f}s)] | "
                f"S2: {rec_s2['distance_gained']:>7.1f}m ({rec_s2['episode_steps']}st, {'TRUNC' if rec_s2['truncated'] else 'DIED'}) | "
                f"S3: {rec_s3['distance_gained']:>7.1f}m ({rec_s3['episode_steps']}st, {'TRUNC' if rec_s3['truncated'] else 'DIED'}) | "
                f"Diff(S3-S2): {rec_s3['distance_gained'] - rec_s2['distance_gained']:>+7.1f}m"
            )

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="Extended Horizon Evaluation")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=3000, help="Extended max steps per episode.")
    parser.add_argument("--standard-start-seed", type=int, default=10000)
    parser.add_argument("--late-start-seed", type=int, default=20000)
    parser.add_argument("--out-file", type=str, default="results/extended_horizon_episodes.csv")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        std_seeds = [10000, 10017, 10034]
        late_seeds = [20000, 20017, 20034]
        print(f">>> RUNNING EXTENDED HORIZON SMOKE TEST (3 seeds, max_steps={args.steps}) <<<")
    else:
        std_seeds = [args.standard_start_seed + i * 17 for i in range(args.episodes)]
        late_seeds = [args.late_start_seed + i * 17 for i in range(args.episodes)]

    # 1. Standard
    t0 = time.perf_counter()
    df_std = run_extended_benchmark(
        seeds=std_seeds,
        scenario_type="standard",
        sim_config=None,
        max_steps=args.steps,
    )
    t_std = time.perf_counter() - t0

    # 2. Late-Game
    late_cfg = {
        "start_distance": 350.0,
        "curriculum_max_start_dist": 2250.0,
        "curriculum_deep_start_frac": 1.0,
    }
    t1 = time.perf_counter()
    df_late = run_extended_benchmark(
        seeds=late_seeds,
        scenario_type="late_game",
        sim_config=late_cfg,
        max_steps=args.steps,
    )
    t_late = time.perf_counter() - t1

    full_df = pd.concat([df_std, df_late], ignore_index=True)

    out_p = Path(args.out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(out_p, index=False)
    print(f"\nSaved extended horizon results to: {out_p}")
    print(f"Elapsed Time: Standard={t_std:.2f}s, Late-Game={t_late:.2f}s, Total={t_std+t_late:.2f}s")


if __name__ == "__main__":
    main()
