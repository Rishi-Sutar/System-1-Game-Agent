"""Stage 6 Counterfactual Trajectory & DAgger Recovery Collector.

Generates 67-dimensional (39-dim obs + 4x7 one-hot action history) counterfactual-verified
datasets independently for:
  - World A: DEFAULT_SIM_CONFIG (allow_approach_turn=False)
  - World B: TempleRun-RL/configs/sim_world.json + turn_approach_buffer=True + turn_linger_frames=3

Uses strict seed isolation:
  - Train / DAgger collection seeds: 50,000 - 69,999
  - Validation collection seeds    : 70,000 - 74,999
  - Validation gameplay eval seeds : 75,000 - 79,999
  (Never touches 10k/20k legacy seeds or 30k+ final benchmark seeds.)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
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
import pandas as pd
import templerun_rl.constants as C
import templerun_rl.obs as O
import templerun_rl.sim_env as sim

from agents.system1_agent import SystemOneAgent
from game.action_controller import compute_action_mask

DEFAULT_STAGE6_MODEL_CFG: dict[str, Any] = {
    "state_dim": 67,
    "num_actions": C.N_ACTIONS,
    "embedding_dim": 64,
    "state_hidden_dims": [256, 128],
    "action_hidden_dim": 64,
    "action_history_len": 4,
}


def get_stage6_model_config(world: str) -> dict[str, Any]:
    """Return canonical checkpoint metadata for World A or World B 67-dim models."""
    w = world.strip().upper()
    if w not in ("A", "B"):
        raise ValueError(f"Invalid world {world!r}; expected 'A' or 'B'.")
    return {
        **DEFAULT_STAGE6_MODEL_CFG,
        "allow_approach_turn": (w == "B"),
        "world": w,
    }


def load_world_b_config() -> dict[str, Any]:
    """Load TempleRun-RL sim_world.json merged with phone-matched buffer & linger settings."""
    cfg_path = PROJECT_ROOT / "TempleRun-RL" / "configs" / "sim_world.json"
    with open(cfg_path, encoding="utf-8") as f:
        sw = json.load(f)
    return {
        "turn_approach_buffer": True,
        "turn_linger_frames": 3,
        **sw,
    }


def make_sim_env(
    world: str = "B",
    seed: int | None = None,
    max_steps: int = 8000,
    action_history_len: int = 4,
    curriculum_max_start_dist: float = 0.0,
    curriculum_deep_start_frac: float = 0.0,
    curriculum_dist_power: float = 1.0,
) -> sim.TempleRunSimEnv:
    """Construct TempleRunSimEnv for World A or World B with deterministic curriculum options."""
    w = world.strip().upper()
    if w == "A":
        cfg: dict[str, Any] | None = None
        if curriculum_max_start_dist > 0.0 and curriculum_deep_start_frac > 0.0:
            cfg = {
                "curriculum_max_start_dist": float(curriculum_max_start_dist),
                "curriculum_deep_start_frac": float(curriculum_deep_start_frac),
                "curriculum_dist_power": float(curriculum_dist_power),
            }
    elif w == "B":
        cfg = load_world_b_config()
        if curriculum_max_start_dist > 0.0 and curriculum_deep_start_frac > 0.0:
            cfg["curriculum_max_start_dist"] = float(curriculum_max_start_dist)
            cfg["curriculum_deep_start_frac"] = float(curriculum_deep_start_frac)
            cfg["curriculum_dist_power"] = float(curriculum_dist_power)
        else:
            cfg["curriculum_max_start_dist"] = 0.0
            cfg["curriculum_deep_start_frac"] = 0.0
    else:
        raise ValueError(f"Unknown world {world!r}; expected 'A' or 'B'.")

    return sim.TempleRunSimEnv(
        config=cfg,
        seed=seed,
        max_episode_steps=max_steps,
        action_history_len=action_history_len,
    )


def recently_turned_from_obs(obs: np.ndarray, lookback_frames: int = 3) -> bool:
    """Detect TURN_LEFT or TURN_RIGHT in the last N frames from 67-dim action history."""
    if obs.shape[0] < O.OBS_LEN + lookback_frames * C.N_ACTIONS:
        return False
    tail = obs[-lookback_frames * C.N_ACTIONS :].reshape(lookback_frames, C.N_ACTIONS)
    turn_l = int(C.Action.TURN_LEFT)
    turn_r = int(C.Action.TURN_RIGHT)
    return bool(np.any(tail[:, turn_l] > 0.5) or np.any(tail[:, turn_r] > 0.5))


def oracle_continuation_action(obs: np.ndarray, allow_approach_turn: bool = False) -> int:
    """Physics-aware reactive continuation policy used strictly for bounded counterfactual rollouts."""
    base = obs[: O.OBS_LEN]
    mask = compute_action_mask(base, allow_approach_turn=allow_approach_turn)

    is_jumping = bool(base[1] > 0.5)
    is_sliding = bool(base[2] > 0.5)
    is_on_ground = bool(base[3] > 0.5)
    must_jump = bool(base[6] > 0.5)
    must_slide = bool(base[7] > 0.5)
    can_tl = bool(base[9] > 0.5)
    can_tr = bool(base[10] > 0.5)
    is_turn = bool(base[11] > 0.5)
    next_is_turn = bool(base[12] > 0.5)
    next_tl = bool(base[13] > 0.5)
    next_tr = bool(base[14] > 0.5)
    next_jump = bool(base[15] > 0.5)
    next_slide = bool(base[16] > 0.5)
    next_wide = bool(base[17] > 0.5)
    next_higher = bool(base[18] > 0.5)
    vel = 100.0 + float(base[23]) * 120.0
    dt_cp = vel * 0.1 / 60.0
    cp = float(base[27])
    lane_norm = float(base[28])
    narrow_norm = float(base[29])
    pred_jump = float(base[31])
    next2_narrow = float(base[34])
    pred_turn = float(base[35])
    slide_land_hazard = float(base[37])

    # 1. Suppress double turns during World B post-turn linger frames
    just_turned = allow_approach_turn and recently_turned_from_obs(obs, lookback_frames=3)

    # 2. Junction turn & approach buffer handling
    if not just_turned:
        if allow_approach_turn and not is_turn and next_is_turn and (next_tl or next_tr) and pred_turn >= 0.8:
            # World B approach cell (predicted_turn == 1.0): swipe early to buffer across send latency
            cand = int(C.Action.TURN_LEFT) if next_tl else int(C.Action.TURN_RIGHT)
            if mask[cand]:
                return cand
        if is_turn and (can_tl or can_tr):
            if allow_approach_turn:
                cand = int(C.Action.TURN_LEFT) if can_tl else int(C.Action.TURN_RIGHT)
                if mask[cand]:
                    return cand
            else:
                # In World A wait if cp < 0.31 and next frame lands closer to center (0.44)
                wait_better = (cp < 0.31) and ((cp + dt_cp) <= 0.62) and (abs((cp + dt_cp) - 0.44) < abs(cp - 0.44))
                if not wait_better and (cp >= 0.25 or (cp + dt_cp) >= 0.72):
                    cand = int(C.Action.TURN_LEFT) if can_tl else int(C.Action.TURN_RIGHT)
                    if mask[cand]:
                        return cand

    # 3. Slide hazards (grounded & not jumping/sliding)
    if is_on_ground and not is_jumping and not is_sliding:
        slide_cross_soon = next_slide and ((cp + 1.15 * dt_cp) >= 0.95)
        if (must_slide or slide_cross_soon) and mask[int(C.Action.SLIDE)]:
            return int(C.Action.SLIDE)

        # 4. Jump & crevasse timing
        if must_jump and mask[int(C.Action.JUMP)]:
            return int(C.Action.JUMP)
        if next_jump and mask[int(C.Action.JUMP)]:
            # Compound jump-into-slide trap: takeoff near cp~0.50 flies cleanly over flame
            if slide_land_hazard > 0.5:
                if cp >= 0.45:
                    return int(C.Action.JUMP)
            elif next_higher:
                # Step-up raised ledge: jump once arc fraction pred_jump <= 0.33 (still ascending) or about to cross
                if pred_jump <= 0.33 or (cp + (2.1 if allow_approach_turn else 1.15) * dt_cp) >= 0.96:
                    return int(C.Action.JUMP)
            elif next_wide:
                # Wide 2-cell gap: at low speed (<170) single arc spans <2 cells so jump early to re-jump;
                # at high speed jump near gap edge so one arc spans both cells.
                if allow_approach_turn:
                    if (vel < 170.0 and cp <= 0.32) or cp >= 0.78 or (cp + 1.05 * dt_cp) >= 0.94:
                        return int(C.Action.JUMP)
                elif cp >= 0.62 or (cp + 1.05 * dt_cp) >= 0.95:
                    return int(C.Action.JUMP)
            else:
                lead_steps = 2.6 if allow_approach_turn else 1.2
                if (cp + lead_steps * dt_cp) >= 0.96:
                    return int(C.Action.JUMP)

    # 5. Narrow bridge holding (keep lane near +-4.5 without overshooting past outer edge)
    narrow_active = (0.10 <= narrow_norm <= 0.90) and (abs(narrow_norm - 0.5) > 0.05)
    airborne_narrow = (not is_on_ground) and (0.10 <= next2_narrow <= 0.90) and (abs(next2_narrow - 0.5) > 0.05)
    target = narrow_norm if narrow_active else (next2_narrow if airborne_narrow else 0.5)

    if abs(target - 0.5) > 0.05:
        if target < 0.45:
            if lane_norm > target + 0.015 and mask[int(C.Action.STRAFE_LEFT)]:
                return int(C.Action.STRAFE_LEFT)
            if lane_norm < target - 0.09 and mask[int(C.Action.STRAFE_RIGHT)]:
                return int(C.Action.STRAFE_RIGHT)
        else:
            if lane_norm < target - 0.015 and mask[int(C.Action.STRAFE_RIGHT)]:
                return int(C.Action.STRAFE_RIGHT)
            if lane_norm > target + 0.09 and mask[int(C.Action.STRAFE_LEFT)]:
                return int(C.Action.STRAFE_LEFT)
        return int(C.Action.NOOP)

    # 6. Wall recovery toward track center (only outside narrow segments)
    if abs(lane_norm - 0.5) > 0.16 and not (is_turn or next_is_turn):
        if lane_norm < 0.34 and mask[int(C.Action.STRAFE_RIGHT)]:
            return int(C.Action.STRAFE_RIGHT)
        if lane_norm > 0.66 and mask[int(C.Action.STRAFE_LEFT)]:
            return int(C.Action.STRAFE_LEFT)

    return int(C.Action.NOOP)


def classify_state_scenario(obs: np.ndarray, allow_approach_turn: bool = False) -> str:
    """Categorize observation for stratified sampling and telemetry."""
    base = obs[: O.OBS_LEN]
    is_on_ground = bool(base[3] > 0.5)
    must_jump = bool(base[6] > 0.5)
    must_slide = bool(base[7] > 0.5)
    is_turn = bool(base[11] > 0.5)
    next_turn = bool(base[12] > 0.5)
    next_jump = bool(base[15] > 0.5)
    next_slide = bool(base[16] > 0.5)
    cp = float(base[27])
    lane_norm = float(base[28])
    narrow_norm = float(base[29])
    next2_narrow = float(base[34])

    if allow_approach_turn and is_turn and recently_turned_from_obs(obs, 3):
        return "post_turn_linger"
    if is_turn:
        return "junction_turn"
    if next_turn:
        return "junction_approach"
    if not is_on_ground or bool(base[2] > 0.5):
        if abs(next2_narrow - 0.5) > 0.05 or abs(narrow_norm - 0.5) > 0.05:
            return "airborne_narrow"
        return "airborne_or_sliding"
    if must_slide or (next_slide and cp >= 0.35):
        return "slide_window"
    if must_jump:
        return "immediate_jump"
    if next_jump:
        return "lookahead_jump"
    if (0.10 <= narrow_norm <= 0.90) and abs(narrow_norm - 0.5) > 0.05:
        return "narrow_bridge"
    if lane_norm < 0.32 or lane_norm > 0.68:
        return "wall_recovery"
    return "clear_straight"


def _rollout_candidate(
    base_env: sim.TempleRunSimEnv,
    candidate_action: int,
    allow_approach_turn: bool,
    horizon: int,
) -> dict[str, Any]:
    """Clone base_env, take candidate_action once, and continue under survival policy."""
    env = copy.deepcopy(base_env)
    start_raw = env.raw_state()
    start_dist = float(start_raw.get("distance", 0.0))
    start_stumbles = int(start_raw.get("stumble_count", 0))

    obs, reward_1, term, trunc, info = env.step(int(candidate_action))
    survived_step1 = not term
    cum_rew = float(reward_1)
    steps = 1 if survived_step1 else 0

    if survived_step1 and not trunc:
        for _ in range(horizon - 1):
            cont_act = oracle_continuation_action(obs, allow_approach_turn=allow_approach_turn)
            obs, r, term, trunc, info = env.step(cont_act)
            cum_rew += float(r)
            if term:
                break
            steps += 1
            if trunc:
                break

    end_raw = info.get("raw_state", {})
    return {
        "action": int(candidate_action),
        "survived_step1": bool(survived_step1),
        "survived_horizon": bool(not term),
        "steps_survived": int(steps),
        "stumbled": int(end_raw.get("stumble_count", start_stumbles)) > start_stumbles,
        "distance_gained": float(end_raw.get("distance", start_dist)) - start_dist,
        "end_lane_norm": float(obs[28]) if len(obs) > 28 else 0.5,
        "total_reward": float(cum_rew),
        "death_type": info.get("death_type"),
    }


def probe_counterfactual_actions(
    base_env: sim.TempleRunSimEnv,
    obs: np.ndarray,
    allow_approach_turn: bool = False,
    horizon: int = 18,
    force_full_probe: bool = False,
) -> dict[str, Any]:
    """Determine physically verified positive_actions and hard_negatives via rollout."""
    base = obs[: O.OBS_LEN]
    mask = compute_action_mask(base, allow_approach_turn=allow_approach_turn)
    scen = classify_state_scenario(obs, allow_approach_turn=allow_approach_turn)

    lane_norm = float(base[28])
    narrow_norm = float(base[29])
    next2_narrow = float(base[34])
    no_hazards_ahead = (
        base[6] <= 0.5
        and base[7] <= 0.5
        and base[11] <= 0.5
        and base[12] <= 0.5
        and base[15] <= 0.5
        and base[16] <= 0.5
        and base[19] <= 0.5
        and base[20] <= 0.5
        and base[36] <= 0.5
        and base[37] <= 0.5
    )

    # Fast path for clear, centered segments (both grounded and hazard-free airborne/sliding)
    if (
        not force_full_probe
        and scen in ("clear_straight", "airborne_or_sliding")
        and no_hazards_ahead
        and 0.38 <= lane_norm <= 0.62
        and abs(narrow_norm - 0.5) <= 0.05
        and abs(next2_narrow - 0.5) <= 0.05
    ):
        noop_res = _rollout_candidate(base_env, int(C.Action.NOOP), allow_approach_turn, horizon=14)
        if noop_res["survived_horizon"] and not noop_res["stumbled"]:
            hard_negs = [
                a
                for a in (
                    int(C.Action.JUMP),
                    int(C.Action.SLIDE),
                    int(C.Action.STRAFE_LEFT),
                    int(C.Action.STRAFE_RIGHT),
                )
                if mask[a]
            ]
            return {
                "scenario": scen,
                "action_mask": [bool(x) for x in mask],
                "positive_actions": [int(C.Action.NOOP)],
                "hard_negatives": hard_negs,
                "all_actions_failed": False,
                "outcomes": {int(C.Action.NOOP): noop_res},
            }

    valid_actions = [a for a in range(C.N_ACTIONS) if mask[a]]
    outcomes: dict[int, dict[str, Any]] = {
        a: _rollout_candidate(base_env, a, allow_approach_turn, horizon=horizon) for a in valid_actions
    }

    clean_survivors = [a for a, o in outcomes.items() if o["survived_horizon"] and not o["stumbled"]]
    any_survivors = [a for a, o in outcomes.items() if o["survived_horizon"]]

    if not any_survivors:
        return {
            "scenario": scen,
            "action_mask": [bool(x) for x in mask],
            "positive_actions": [],
            "hard_negatives": valid_actions,
            "all_actions_failed": True,
            "outcomes": outcomes,
        }

    pool = clean_survivors if clean_survivors else any_survivors
    dead_or_stumbled = sorted(set(valid_actions) - set(pool))

    is_turn = bool(base[11] > 0.5)
    can_tl = bool(base[9] > 0.5)
    can_tr = bool(base[10] > 0.5)
    next_turn = bool(base[12] > 0.5)
    narrow_active = (0.10 <= narrow_norm <= 0.90) and (abs(narrow_norm - 0.5) > 0.05)
    air_narrow = (not bool(base[3] > 0.5)) and (0.10 <= next2_narrow <= 0.90) and (abs(next2_narrow - 0.5) > 0.05)

    positives: list[int] = []
    extra_neg: list[int] = []

    if is_turn and can_tl and can_tr and not (allow_approach_turn and recently_turned_from_obs(obs, 3)):
        # T-junction: keep both surviving directions positive
        turns = [a for a in (int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)) if a in pool]
        positives = turns if turns else [a for a in pool if a not in (int(C.Action.STRAFE_LEFT), int(C.Action.STRAFE_RIGHT))]
    elif narrow_active or air_narrow or abs(lane_norm - 0.5) > 0.16:
        target = narrow_norm if narrow_active else (next2_narrow if air_narrow else 0.5)
        strafes_in_pool = [a for a in pool if a in (int(C.Action.STRAFE_LEFT), int(C.Action.STRAFE_RIGHT))]
        if target < 0.45 and int(C.Action.STRAFE_LEFT) in pool:
            positives = [int(C.Action.STRAFE_LEFT)]
            if int(C.Action.STRAFE_RIGHT) in valid_actions:
                extra_neg.append(int(C.Action.STRAFE_RIGHT))
        elif target > 0.55 and int(C.Action.STRAFE_RIGHT) in pool:
            positives = [int(C.Action.STRAFE_RIGHT)]
            if int(C.Action.STRAFE_LEFT) in valid_actions:
                extra_neg.append(int(C.Action.STRAFE_LEFT))
        elif abs(lane_norm - 0.5) > 0.16 and not (is_turn or next_turn):
            preferred = int(C.Action.STRAFE_RIGHT) if lane_norm < 0.5 else int(C.Action.STRAFE_LEFT)
            opposite = int(C.Action.STRAFE_LEFT) if preferred == int(C.Action.STRAFE_RIGHT) else int(C.Action.STRAFE_RIGHT)
            if preferred in pool:
                positives = [preferred]
                if opposite in valid_actions:
                    extra_neg.append(opposite)
        if not positives:
            positives = [a for a in pool if a in strafes_in_pool] or pool
    else:
        # Remove gratuitous side strafes when a central non-strafe action survives cleanly
        non_strafes = [a for a in pool if a not in (int(C.Action.STRAFE_LEFT), int(C.Action.STRAFE_RIGHT))]
        candidates = non_strafes if non_strafes else list(pool)

        # Avoid gratuitous JUMP/SLIDE when no hazards anywhere nearby
        if no_hazards_ahead and int(C.Action.NOOP) in candidates:
            positives = [int(C.Action.NOOP)]
            for a in (int(C.Action.JUMP), int(C.Action.SLIDE), int(C.Action.STRAFE_LEFT), int(C.Action.STRAFE_RIGHT)):
                if mask[a]:
                    extra_neg.append(a)
        else:
            # Keep safe actions matching top horizon distance within tight tolerance (0.5m)
            best_d = max(outcomes[a]["distance_gained"] for a in candidates)
            positives = [a for a in candidates if (best_d - outcomes[a]["distance_gained"]) <= 0.5]
            # Suppress spurious TURN spam on lingering World B frames if NOOP survived cleanly
            if allow_approach_turn and is_turn and recently_turned_from_obs(obs, 3):
                for ta in (int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)):
                    if ta in positives:
                        positives.remove(ta)
                    if mask[ta]:
                        extra_neg.append(ta)

    if not positives:
        positives = [pool[0]]

    hard_negs = sorted((set(dead_or_stumbled) | set(extra_neg)) - set(positives))

    return {
        "scenario": scen,
        "action_mask": [bool(x) for x in mask],
        "positive_actions": sorted({int(a) for a in positives}),
        "hard_negatives": [int(a) for a in hard_negs],
        "all_actions_failed": False,
        "outcomes": outcomes,
    }


def _collect_episode_worker(task: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Worker process for collecting counterfactual transitions from one episode."""
    world = str(task["world"])
    seed = int(task["seed"])
    max_steps = int(task["max_steps"])
    curr_dist = float(task["curriculum_dist"])
    straight_keep_prob = float(task["straight_keep_prob"])
    max_probes_per_ep = int(task["max_probes_per_ep"])
    allow_approach = (world == "B")

    env = make_sim_env(
        world=world,
        seed=seed,
        max_steps=max_steps,
        action_history_len=4,
        curriculum_max_start_dist=curr_dist,
        curriculum_deep_start_frac=(1.0 if curr_dist > 0.0 else 0.0),
        curriculum_dist_power=1.0,
    )
    rng = np.random.default_rng(seed + 100003)
    obs, info = env.reset(seed=seed)

    records: list[dict[str, Any]] = []
    stats = {"all_failed_skipped": 0, "probed": 0, "steps_run": 0}

    for step in range(max_steps):
        stats["steps_run"] += 1
        scen = classify_state_scenario(obs, allow_approach_turn=allow_approach)
        if scen == "clear_straight":
            should_probe = rng.random() < straight_keep_prob
        elif scen == "airborne_or_sliding":
            calm_air = (
                obs[19] <= 0.5
                and obs[20] <= 0.5
                and obs[21] <= 0.5
                and obs[22] <= 0.5
                and obs[36] <= 0.5
                and obs[37] <= 0.5
                and 0.38 <= obs[28] <= 0.62
            )
            should_probe = (not calm_air) or (rng.random() < 0.15)
        else:
            should_probe = True

        if should_probe and stats["probed"] < max_probes_per_ep:
            stats["probed"] += 1
            res = probe_counterfactual_actions(env, obs, allow_approach_turn=allow_approach, horizon=18)
            if res["all_actions_failed"]:
                stats["all_failed_skipped"] += 1
            else:
                raw_st = info.get("raw_state", {})
                pos_acts = res["positive_actions"]
                chosen_act = pos_acts[0]
                records.append(
                    {
                        "episode_id": seed,
                        "step": step,
                        "world": world,
                        "scenario": scen,
                        "policy_type": f"counterfactual_world_{world.lower()}",
                        "action": int(chosen_act),
                        "action_name": C.Action(chosen_act).name,
                        "action_mask": res["action_mask"],
                        "positive_actions": pos_acts,
                        "hard_negatives": res["hard_negatives"],
                        "reward": 0.0,
                        "terminated": False,
                        "truncated": False,
                        "outcome": "survived_horizon",
                        "obs": [float(x) for x in obs],
                        "raw_distance": float(raw_st.get("distance", 0.0)),
                        "raw_velocity": float(raw_st.get("velocity", 0.0)),
                    }
                )

        # Exploratory lane jitter on safe clear straights samples off-center recovery states
        if scen == "clear_straight" and rng.random() < 0.05:
            act = int(rng.choice([int(C.Action.STRAFE_LEFT), int(C.Action.STRAFE_RIGHT)]))
            if not compute_action_mask(obs[:39], allow_approach_turn=allow_approach)[act]:
                act = int(C.Action.NOOP)
        else:
            act = oracle_continuation_action(obs, allow_approach_turn=allow_approach)

        obs, _, term, trunc, info = env.step(act)
        if term or trunc:
            break

    return records, stats


def collect_counterfactual_dataset(
    world: str,
    num_episodes: int = 120,
    max_steps: int = 800,
    base_seed: int = 50000,
    curriculum_dists: tuple[float, ...] = (0.0, 500.0, 1600.0, 3500.0, 5000.0),
    straight_keep_prob: float = 0.06,
    max_probes_per_ep: int = 120,
    workers: int = 4,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Collect counterfactual-verified 67-dim dataset in parallel across speed regimes."""
    tasks = [
        {
            "world": world,
            "seed": base_seed + idx * 17,
            "max_steps": max_steps,
            "curriculum_dist": float(curriculum_dists[idx % len(curriculum_dists)]),
            "straight_keep_prob": straight_keep_prob,
            "max_probes_per_ep": max_probes_per_ep,
        }
        for idx in range(num_episodes)
    ]

    all_records: list[dict[str, Any]] = []
    agg_stats = {"all_failed_skipped": 0, "probed": 0, "steps_run": 0}

    if workers > 1 and num_episodes > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_collect_episode_worker, t) for t in tasks]
            for fut in as_completed(futures):
                recs, st = fut.result()
                all_records.extend(recs)
                for k, v in st.items():
                    agg_stats[k] += v
    else:
        for t in tasks:
            recs, st = _collect_episode_worker(t)
            all_records.extend(recs)
            for k, v in st.items():
                agg_stats[k] += v

    df = pd.DataFrame(all_records)
    if not df.empty:
        df = df.sort_values(["episode_id", "step"], kind="mergesort").reset_index(drop=True)
    agg_stats["rows_saved"] = len(df)
    return df, agg_stats


_WORKER_AGENT_CACHE: dict[tuple[str, bool], SystemOneAgent] = {}


def _get_cached_agent(ckpt_path: str, allow_approach: bool) -> SystemOneAgent:
    """Reuse loaded SystemOneAgent instances inside persistent worker processes."""
    key = (ckpt_path, allow_approach)
    agent = _WORKER_AGENT_CACHE.get(key)
    if agent is None:
        agent = SystemOneAgent(
            checkpoint_path=ckpt_path, deterministic=True, allow_approach_turn=allow_approach
        )
        _WORKER_AGENT_CACHE[key] = agent
    return agent


def _dagger_episode_worker(task: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run current Stage 6 policy on one episode; look back and recover from stumbles/deaths."""
    world = str(task["world"])
    seed = int(task["seed"])
    max_steps = int(task["max_steps"])
    curr_dist = float(task["curriculum_dist"])
    lookback = int(task["lookback"])
    ckpt_path = str(task["checkpoint_path"])
    allow_approach = (world == "B")

    agent = _get_cached_agent(ckpt_path, allow_approach)
    env = make_sim_env(
        world=world,
        seed=seed,
        max_steps=max_steps,
        action_history_len=4,
        curriculum_max_start_dist=curr_dist,
        curriculum_deep_start_frac=(1.0 if curr_dist > 0.0 else 0.0),
        curriculum_dist_power=1.0,
    )

    obs, info = env.reset(seed=seed)
    agent.reset()
    action_trace: list[int] = []
    stumble_steps: set[int] = set()
    fail_step: int | None = None
    death_type: int | None = None

    prev_stumbles = int(info.get("raw_state", {}).get("stumble_count", 0))
    for step in range(max_steps):
        act = agent.predict(obs, info)
        action_trace.append(int(act))
        obs, _, term, trunc, info = env.step(act)
        cur_stumbles = int(info.get("raw_state", {}).get("stumble_count", prev_stumbles))
        if cur_stumbles > prev_stumbles:
            stumble_steps.add(step)
            prev_stumbles = cur_stumbles
        if term:
            fail_step = step
            death_type = info.get("death_type")
            break
        if trunc:
            break

    final_dist = float(info.get("raw_state", {}).get("distance", 0.0))
    target_steps: set[int] = set()
    if fail_step is not None:
        for s in range(max(0, fail_step - lookback), fail_step + 1):
            target_steps.add(s)
    for st in sorted(stumble_steps)[:4]:
        for s in range(max(0, st - 2), st + 1):
            target_steps.add(s)

    records: list[dict[str, Any]] = []
    stats = {"recovered_states": 0, "unrecoverable_states": 0, "failed": int(fail_step is not None), "distance": final_dist, "death_type": death_type}

    if not target_steps:
        return records, stats

    max_needed = max(target_steps)
    re_env = make_sim_env(
        world=world,
        seed=seed,
        max_steps=max_steps,
        action_history_len=4,
        curriculum_max_start_dist=curr_dist,
        curriculum_deep_start_frac=(1.0 if curr_dist > 0.0 else 0.0),
        curriculum_dist_power=1.0,
    )
    re_obs, re_info = re_env.reset(seed=seed)

    for step in range(max_needed + 1):
        policy_act = action_trace[step]
        if step in target_steps:
            res = probe_counterfactual_actions(
                re_env, re_obs, allow_approach_turn=allow_approach, horizon=18, force_full_probe=True
            )
            if res["all_actions_failed"]:
                stats["unrecoverable_states"] += 1
            else:
                stats["recovered_states"] += 1
                raw_st = re_info.get("raw_state", {})
                pos_acts = res["positive_actions"]
                hard_negs = list(res["hard_negatives"])
                if policy_act not in pos_acts and policy_act not in hard_negs and res["action_mask"][policy_act]:
                    # Agent made a suboptimal choice that led to death/stumble downstream
                    hard_negs.append(int(policy_act))
                records.append(
                    {
                        "episode_id": seed,
                        "step": step,
                        "world": world,
                        "scenario": res["scenario"],
                        "policy_type": f"dagger_recovery_world_{world.lower()}",
                        "action": int(pos_acts[0]),
                        "action_name": C.Action(pos_acts[0]).name,
                        "action_mask": res["action_mask"],
                        "positive_actions": pos_acts,
                        "hard_negatives": sorted(set(hard_negs) - set(pos_acts)),
                        "reward": 0.0,
                        "terminated": False,
                        "truncated": False,
                        "outcome": "dagger_recovered",
                        "obs": [float(x) for x in re_obs],
                        "raw_distance": float(raw_st.get("distance", 0.0)),
                        "raw_velocity": float(raw_st.get("velocity", 0.0)),
                    }
                )
        re_obs, _, term, trunc, re_info = re_env.step(policy_act)
        if term or trunc:
            break

    return records, stats


def collect_dagger_failures(
    checkpoint_path: Path | str,
    world: str,
    num_episodes: int = 100,
    max_steps: int = 1800,
    base_seed: int = 53000,
    lookback: int = 7,
    curriculum_dists: tuple[float, ...] = (0.0, 500.0, 1600.0, 3500.0, 5000.0),
    workers: int = 4,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run current checkpoint across seeds and collect counterfactual recovery states on failures."""
    tasks = [
        {
            "world": world,
            "seed": base_seed + idx * 17,
            "max_steps": max_steps,
            "curriculum_dist": float(curriculum_dists[idx % len(curriculum_dists)]),
            "lookback": lookback,
            "checkpoint_path": str(checkpoint_path),
        }
        for idx in range(num_episodes)
    ]

    all_records: list[dict[str, Any]] = []
    agg = {"episodes": num_episodes, "failed_episodes": 0, "recovered_states": 0, "unrecoverable_states": 0, "distances": []}

    if workers > 1 and num_episodes > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_dagger_episode_worker, t) for t in tasks]
            for fut in as_completed(futures):
                recs, st = fut.result()
                all_records.extend(recs)
                agg["failed_episodes"] += st["failed"]
                agg["recovered_states"] += st["recovered_states"]
                agg["unrecoverable_states"] += st["unrecoverable_states"]
                agg["distances"].append(st["distance"])
    else:
        for t in tasks:
            recs, st = _dagger_episode_worker(t)
            all_records.extend(recs)
            agg["failed_episodes"] += st["failed"]
            agg["recovered_states"] += st["recovered_states"]
            agg["unrecoverable_states"] += st["unrecoverable_states"]
            agg["distances"].append(st["distance"])

    agg["mean_distance"] = float(np.mean(agg["distances"])) if agg["distances"] else 0.0
    del agg["distances"]
    df = pd.DataFrame(all_records)
    if not df.empty:
        df = df.sort_values(["episode_id", "step"], kind="mergesort").reset_index(drop=True)
    return df, agg


def main():
    parser = argparse.ArgumentParser(description="Collect counterfactual 67-dim Stage 6 datasets.")
    parser.add_argument("--world", choices=["A", "B", "both"], default="both")
    parser.add_argument("--train-episodes", type=int, default=120)
    parser.add_argument("--val-episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="data/splits")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    worlds = ["A", "B"] if args.world == "both" else [args.world]

    for w in worlds:
        train_seed = 50000 if w == "A" else 55000
        val_seed = 70000 if w == "A" else 72000
        print(f"\n[World {w}] Collecting counterfactual training dataset ({args.train_episodes} eps)...")
        df_tr, st_tr = collect_counterfactual_dataset(
            world=w,
            num_episodes=args.train_episodes,
            max_steps=args.max_steps,
            base_seed=train_seed,
            workers=args.workers,
        )
        tr_path = out_dir / f"stage6_world_{w.lower()}_train.parquet"
        df_tr.to_parquet(tr_path, index=False, engine="pyarrow")
        print(f"  Saved {len(df_tr)} rows -> {tr_path} | stats={st_tr}")

        print(f"[World {w}] Collecting counterfactual validation dataset ({args.val_episodes} eps)...")
        df_va, st_va = collect_counterfactual_dataset(
            world=w,
            num_episodes=args.val_episodes,
            max_steps=args.max_steps,
            base_seed=val_seed,
            curriculum_dists=(0.0, 1000.0, 3000.0),
            workers=args.workers,
        )
        va_path = out_dir / f"stage6_world_{w.lower()}_val.parquet"
        df_va.to_parquet(va_path, index=False, engine="pyarrow")
        print(f"  Saved {len(df_va)} rows -> {va_path} | stats={st_va}")


if __name__ == "__main__":
    main()
