"""Milestone 1: Reproducible Physics Failure Reproduction & Architecture Latency Benchmark.

Reproduces and quantifies:
1. Exact parameter counts & single-thread CPU latency for 39-dim vs 67-dim encoders.
2. Counterfactual multi-step survival analysis of World A failures (Stage 3 & Stage 5C)
   across premature turns, 10Hz discretization gaps, step-up crevasse apex misses,
   narrow-bridge NOOP decays, and truly unrecoverable states.
3. World B (TempleRun-RL sim_world.json) failures for current System 1 (linger / latency)
   and shipped PPOAgent (compound cascades / slide traps / turns).

Saves reproducible audit output to `results/milestone1_physics_audit.json`.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from collections import Counter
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

from agents.system1_agent import SystemOneAgent
from baselines.ppo_adapter import PPOAgent
from game.action_controller import compute_action_mask
from models.contrastive_model import SystemOneContrastiveModel
from models.inference import SystemOneInferenceEngine


def benchmark_encoder_specs() -> list[dict[str, Any]]:
    """Measure exact parameter counts and single-thread warmed CPU latency."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    configs = [
        {"name": "legacy_39_d32", "state_dim": 39, "hidden": (128, 64), "act_h": 32, "emb": 32},
        {"name": "compact_67_d32", "state_dim": 67, "hidden": (128, 64), "act_h": 32, "emb": 32},
        {"name": "proposed_67_d64", "state_dim": 67, "hidden": (256, 128), "act_h": 64, "emb": 64},
    ]

    results = []
    rng = np.random.default_rng(42)

    for cfg in configs:
        model = SystemOneContrastiveModel(
            state_dim=cfg["state_dim"],
            num_actions=7,
            embedding_dim=cfg["emb"],
            state_hidden_dims=cfg["hidden"],
            action_hidden_dim=cfg["act_h"],
        )
        model.eval()
        params = sum(p.numel() for p in model.parameters())
        state_params = sum(p.numel() for p in model.state_encoder.parameters())
        engine = SystemOneInferenceEngine(model=model, cache_action_embeddings=True)

        dummy_obs = rng.uniform(0.0, 1.0, size=(cfg["state_dim"],)).astype(np.float32)
        dummy_mask = np.ones(7, dtype=bool)

        for _ in range(500):
            engine.predict(dummy_obs, action_mask=dummy_mask)

        iters = 10000
        lats = np.empty(iters, dtype=float)
        for i in range(iters):
            t0 = time.perf_counter()
            engine.predict(dummy_obs, action_mask=dummy_mask)
            lats[i] = (time.perf_counter() - t0) * 1000.0

        results.append(
            {
                "name": cfg["name"],
                "state_dim": cfg["state_dim"],
                "state_hidden_dims": list(cfg["hidden"]),
                "embedding_dim": cfg["emb"],
                "total_params": int(params),
                "state_encoder_params": int(state_params),
                "mean_ms": round(float(np.mean(lats)), 4),
                "median_ms": round(float(np.median(lats)), 4),
                "p95_ms": round(float(np.percentile(lats, 95)), 4),
                "p99_ms": round(float(np.percentile(lats, 99)), 4),
                "fps": round(float(1000.0 / np.mean(lats)), 1),
            }
        )

    torch.set_num_threads(prev_threads)
    return results


def _follow_through_survives(
    env_snap: sim.TempleRunSimEnv,
    obs: np.ndarray,
    info: dict[str, Any],
    first_actions: list[int],
    agent: Any,
    horizon: int = 8,
    allow_approach_turn: bool = False,
) -> tuple[bool, int | None, float]:
    """Execute forced prefix `first_actions` then resume closed-loop `agent` for `horizon` steps."""
    e = copy.deepcopy(env_snap)
    cur_obs = obs
    cur_info = info
    d0 = float(cur_info.get("raw_state", {}).get("distance", 0.0))

    for act in first_actions:
        mask = compute_action_mask(cur_obs)
        if not mask[int(act)]:
            return False, -1, 0.0
        cur_obs, _, term, trunc, cur_info = e.step(int(act))
        if term:
            return False, cur_info.get("death_type"), float(cur_info.get("raw_state", {}).get("distance", d0) - d0)
        if trunc:
            return True, None, float(cur_info.get("raw_state", {}).get("distance", d0) - d0)

    for _ in range(horizon):
        act = agent.predict(cur_obs, cur_info)
        cur_obs, _, term, trunc, cur_info = e.step(int(act))
        if term:
            return False, cur_info.get("death_type"), float(cur_info.get("raw_state", {}).get("distance", d0) - d0)
        if trunc:
            break

    return True, None, float(cur_info.get("raw_state", {}).get("distance", d0) - d0)


def reproduce_world_a_failures(
    checkpoint_path: str | Path,
    seeds: list[int],
    max_steps: int = 8000,
) -> dict[str, Any]:
    """Replay World A runs, backtrack k=1..4 steps on death, and classify counterfactual fixes."""
    agent = SystemOneAgent(checkpoint_path=checkpoint_path)
    env = sim.TempleRunSimEnv(config=None, max_episode_steps=max_steps)

    mechanism_counts: Counter = Counter()
    death_types: Counter = Counter()
    samples: list[dict[str, Any]] = []
    distances: list[float] = []

    for seed in seeds:
        agent.reset()
        obs, info = env.reset(seed=seed)
        action_trace: list[int] = []
        term_step: int | None = None
        final_dist = 0.0
        death_type = None

        for step in range(max_steps):
            act = agent.predict(obs, info)
            action_trace.append(int(act))
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                final_dist = float(info.get("raw_state", {}).get("distance", 0.0))
                distances.append(final_dist)
                if term:
                    term_step = step
                    death_type = info.get("death_type")
                break

        if term_step is None:
            mechanism_counts["survived_to_horizon"] += 1
            continue

        death_types[int(death_type)] += 1

        # Reconstruct exact simulator snapshots at [term_step - 7 .. term_step]
        # Step-UP crevasse jumps launch 4-7 steps (~0.5-0.8s) before the raised ledge collision!
        re_env = sim.TempleRunSimEnv(config=None, max_episode_steps=max_steps)
        re_obs, re_info = re_env.reset(seed=seed)
        snaps: dict[int, tuple[sim.TempleRunSimEnv, np.ndarray, dict[str, Any], int]] = {}
        max_lb = 7 if int(death_type) == 4 else 3
        back_start = max(0, term_step - max_lb)
        for step in range(term_step + 1):
            a = action_trace[step]
            if step >= back_start:
                snaps[step] = (copy.deepcopy(re_env), re_obs.copy(), copy.deepcopy(re_info), a)
            re_obs, _, _, _, re_info = re_env.step(a)

        _fatal_snap, fatal_obs, fatal_info, fatal_act = snaps[term_step]
        raw_f = fatal_info.get("raw_state", {})
        cp_f = float(raw_f.get("cell_progress", 0.0))
        vel_f = float(raw_f.get("velocity", 0.0))
        lane_f = float(raw_f.get("lane", 0.0))
        lv_f = int(raw_f.get("path_level", 2))
        is_turn_f = bool(fatal_obs[11] > 0.5)
        nrrw_f = float(fatal_obs[29])
        can_tl = bool(fatal_obs[9] > 0.5)
        can_tr = bool(fatal_obs[10] > 0.5)

        # Evaluate counterfactuals at t_fail and lookback steps
        recoverable_actions: dict[str, list[str]] = {}
        for lookback in range(max_lb + 1):
            st = term_step - lookback
            if st not in snaps:
                continue
            s_env, s_obs, s_info, _ = snaps[st]
            mask_s = compute_action_mask(s_obs)
            good: list[str] = []
            # Single-step interventions
            for cand in range(C.N_ACTIONS):
                if not mask_s[cand]:
                    continue
                ok, _, _ = _follow_through_survives(s_env, s_obs, s_info, [cand], agent, horizon=12)
                if ok:
                    good.append(C.Action(cand).name)
            # Also test NOOP wait + Turn sequences on junctions
            if bool(s_obs[11] > 0.5) and not good:
                for turn_act in [int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)]:
                    ok, _, _ = _follow_through_survives(s_env, s_obs, s_info, [int(C.Action.NOOP), turn_act], agent, horizon=12)
                    if ok:
                        good.append(f"NOOP->{C.Action(turn_act).name}")
            if good:
                recoverable_actions[f"t-{lookback}"] = good

        # Classify root physics mechanism
        if int(death_type) == 1 and abs(nrrw_f - 0.5) > 0.05 and not is_turn_f:
            # Narrow bridge failure: check if holding strafe saves it
            if "t-0" in recoverable_actions or "t-1" in recoverable_actions:
                mech = "narrow_noop_decay_recoverable"
            else:
                mech = "narrow_unrecoverable"
        elif int(death_type) == 1 and is_turn_f and fatal_act in (int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)):
            # Turned directly on junction cell and landed past kill/cliff wall
            if "t-0" in recoverable_actions and any("NOOP" in x for x in recoverable_actions["t-0"]):
                mech = "premature_turn_wait_noop_recoverable"
            elif recoverable_actions:
                mech = "premature_turn_multi_step_recoverable"
            else:
                mech = "world_a_turn_window_discretization_impossible"
        elif int(death_type) == 1 and is_turn_f:
            mech = "missed_turn_or_wrong_side_recoverable" if recoverable_actions else "missed_turn_unrecoverable"
        elif int(death_type) == 4:
            # Check if earlier/later jump over t-3..t-0 survives
            if recoverable_actions:
                mech = "jump_or_crevasse_timing_recoverable"
            else:
                mech = "jump_or_crevasse_unrecoverable"
        elif recoverable_actions:
            mech = f"other_dt{death_type}_recoverable"
        else:
            mech = f"other_dt{death_type}_unrecoverable"

        mechanism_counts[mech] += 1

        if len(samples) < 12:
            samples.append(
                {
                    "seed": seed,
                    "dist_m": round(final_dist, 1),
                    "death_type": int(death_type),
                    "mechanism": mech,
                    "fatal_state": {
                        "step": term_step,
                        "vel": round(vel_f, 1),
                        "cp": round(cp_f, 3),
                        "lane": round(lane_f, 2),
                        "path_level": lv_f,
                        "is_turn": is_turn_f,
                        "can_tl": can_tl,
                        "can_tr": can_tr,
                        "narrow_norm": round(nrrw_f, 2),
                        "chosen_action": C.Action(fatal_act).name,
                    },
                    "counterfactual_survivors": recoverable_actions,
                }
            )

    n = len(seeds)
    return {
        "checkpoint": str(checkpoint_path),
        "episodes": n,
        "mean_dist": round(float(np.mean(distances)), 1),
        "median_dist": round(float(np.median(distances)), 1),
        "max_dist": round(float(np.max(distances)), 1),
        "death_types": dict(death_types),
        "mechanisms": {k: {"count": v, "pct": round(100.0 * v / n, 1)} for k, v in mechanism_counts.most_common()},
        "sample_traces": samples,
    }


def reproduce_world_b_failures(
    seeds: list[int],
    max_steps: int = 8000,
) -> dict[str, Any]:
    """Reproduce World B (sim_world.json) failures for Stage 5C and shipped PPO."""
    with open(PROJECT_ROOT / "TempleRun-RL" / "configs" / "sim_world.json") as f:
        sw = json.load(f)
    cfg = {"turn_approach_buffer": True, "turn_linger_frames": 3, **sw}
    env = sim.TempleRunSimEnv(config=cfg, max_episode_steps=max_steps)

    # 1. Stage 5C in World B
    s5c = SystemOneAgent(checkpoint_path="checkpoints/stage5_candidate_c.pt")
    s5c_mechs: Counter = Counter()
    s5c_dists: list[float] = []
    s5c_samples: list[dict[str, Any]] = []

    for seed in seeds[:15]:
        s5c.reset()
        obs, info = env.reset(seed=seed)
        prev_acts: list[int] = []
        for step in range(max_steps):
            act = s5c.predict(obs, info)
            raw = dict(info["raw_state"])
            prev_obs = obs.copy()
            obs, _, term, trunc, info = env.step(act)
            prev_acts.append(int(act))
            if term or trunc:
                d = float(info["raw_state"].get("distance", 0.0))
                s5c_dists.append(d)
                dt = info.get("death_type")
                if dt == 1 and len(prev_acts) >= 2 and prev_acts[-1] in (4, 5) and prev_acts[-2] in (4, 5):
                    mech = "linger_double_turn_stumble"
                elif dt == 1 and bool(prev_obs[11] <= 0.5) and bool(prev_obs[12] <= 0.5):
                    # Missed turn or dead-letter after turn_send_lat
                    mech = "late_turn_or_deadletter"
                elif dt == 4:
                    mech = "jump_exec_lat_or_wide_gap_miss"
                else:
                    mech = f"other_dt{dt}"
                s5c_mechs[mech] += 1
                if len(s5c_samples) < 5:
                    s5c_samples.append({
                        "seed": seed, "step": step, "dist": round(d, 1), "dt": dt, "mech": mech,
                        "last_2_acts": [C.Action(x).name for x in prev_acts[-2:]],
                        "cp": round(float(raw.get("cell_progress", 0.0)), 3),
                        "is_turn": bool(prev_obs[11] > 0.5),
                    })
                break

    # 2. Shipped PPOAgent baseline in World B
    ppo = PPOAgent()
    ppo_dt: Counter = Counter()
    ppo_mechs: Counter = Counter()
    ppo_dists: list[float] = []
    ppo_samples: list[dict[str, Any]] = []

    for seed in seeds:
        ppo.reset()
        obs, info = env.reset(seed=seed)
        prev_obs = obs.copy()
        prev_raw = dict(info["raw_state"])
        last_act = int(C.Action.NOOP)
        for step in range(max_steps):
            act = ppo.predict(obs, info)
            prev_obs = obs.copy()
            prev_raw = dict(info["raw_state"])
            last_act = int(act)
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                d = float(info["raw_state"].get("distance", 0.0))
                ppo_dists.append(d)
                if term:
                    dt = int(info.get("death_type"))
                    ppo_dt[dt] += 1
                    air = bool(prev_obs[1] > 0.5)
                    nrrw = float(prev_obs[29])
                    if dt in (3, 5):
                        mech = "airborne_slide_trap" if air else "missed_slide"
                    elif dt == 4:
                        mech = "wide_gap_or_crevasse_clip"
                    elif dt == 2:
                        mech = "low_obstacle_missed_jump"
                    elif dt == 1 and abs(nrrw - 0.5) > 0.05:
                        mech = "narrow_bridge_fall"
                    elif dt == 1:
                        mech = "turn_or_hole_trap_fall"
                    else:
                        mech = f"other_dt{dt}"
                    ppo_mechs[mech] += 1
                    if len(ppo_samples) < 8:
                        ppo_samples.append({
                            "seed": seed, "step": step, "dist": round(d, 1), "dt": dt, "mech": mech,
                            "vel": round(float(prev_raw.get("velocity", 0.0)), 1),
                            "airborne": air, "act": C.Action(last_act).name,
                            "slh": round(float(prev_obs[37]), 2), "l_mrg": round(float(prev_obs[38]), 2),
                        })
                else:
                    ppo_mechs["truncated_alive"] += 1
                break

    return {
        "stage5c_in_world_b": {
            "episodes": len(s5c_dists),
            "mean_dist": round(float(np.mean(s5c_dists)), 1),
            "median_dist": round(float(np.median(s5c_dists)), 1),
            "mechanisms": dict(s5c_mechs),
            "samples": s5c_samples,
        },
        "ppo_in_world_b": {
            "episodes": len(ppo_dists),
            "mean_dist": round(float(np.mean(ppo_dists)), 1),
            "median_dist": round(float(np.median(ppo_dists)), 1),
            "p90_dist": round(float(np.percentile(ppo_dists, 90)), 1),
            "max_dist": round(float(np.max(ppo_dists)), 1),
            "death_types": dict(ppo_dt),
            "mechanisms": dict(ppo_mechs),
            "samples": ppo_samples,
        },
    }


def main():
    torch.set_num_threads(1)
    seeds_a = [10000 + i * 17 for i in range(40)]
    seeds_b = [10000 + i * 17 for i in range(30)]

    print("1. Measuring exact parameter counts & 1-thread CPU latencies...")
    enc_specs = benchmark_encoder_specs()
    for sp in enc_specs:
        print(f"  {sp['name']:<18} | params={sp['total_params']:6d} | mean={sp['mean_ms']:.4f}ms p95={sp['p95_ms']:.4f}ms fps={sp['fps']}")

    print("\n2. Reproducing & counterfactually classifying World A failures (40 seeds)...")
    wa_s5c = reproduce_world_a_failures("checkpoints/stage5_candidate_c.pt", seeds_a)
    print(f"  Stage 5C World A: mean={wa_s5c['mean_dist']}m, med={wa_s5c['median_dist']}m, max={wa_s5c['max_dist']}m")
    for k, v in wa_s5c["mechanisms"].items():
        print(f"    {k:<45}: {v['count']:2d} ({v['pct']:4.1f}%)")

    wa_s3 = reproduce_world_a_failures("checkpoints/stage3_feedback.pt", seeds_a)
    print(f"  Stage 3  World A: mean={wa_s3['mean_dist']}m, med={wa_s3['median_dist']}m, max={wa_s3['max_dist']}m")
    for k, v in wa_s3["mechanisms"].items():
        print(f"    {k:<45}: {v['count']:2d} ({v['pct']:4.1f}%)")

    print("\n3. Reproducing World B failures for Stage 5C & PPO (30 seeds)...")
    wb = reproduce_world_b_failures(seeds_b)
    print(f"  Stage 5C World B: mean={wb['stage5c_in_world_b']['mean_dist']}m | mechs={wb['stage5c_in_world_b']['mechanisms']}")
    print(f"  PPO      World B: mean={wb['ppo_in_world_b']['mean_dist']}m med={wb['ppo_in_world_b']['median_dist']}m max={wb['ppo_in_world_b']['max_dist']}m | mechs={wb['ppo_in_world_b']['mechanisms']}")

    out_path = PROJECT_ROOT / "results" / "milestone1_physics_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "encoder_benchmarks_1thread": enc_specs,
                "world_a_stage5c": wa_s5c,
                "world_a_stage3": wa_s3,
                "world_b": wb,
            },
            f,
            indent=2,
        )
    print(f"\nSaved complete Milestone 1 audit to: {out_path}")


if __name__ == "__main__":
    main()
