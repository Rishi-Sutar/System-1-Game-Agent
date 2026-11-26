"""Comprehensive diagnostic script for Section 2 of Stage 4 prompt.
Evaluates physically reachable simulator states across the 6 key scenarios
for Stage 3 (and Stage 2), recording all required telemetry."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"d:\project\System-1-model")
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SIM_SRC))

import numpy as np
import templerun_rl.constants as C
import templerun_rl.sim_env as sim
import torch

from data.generator import label_contrastive_actions
from game.action_controller import compute_action_mask
from models.contrastive_model import SystemOneContrastiveModel

CKPT_S3 = PROJECT_ROOT / "checkpoints" / "stage3_feedback.pt"
CKPT_S2 = PROJECT_ROOT / "checkpoints" / "stage2_hard_neg.pt"


def load_model(path: Path) -> SystemOneContrastiveModel:
    ckpt = torch.load(str(path), map_location="cpu")
    sd = ckpt["model_state_dict"]
    emb = sd["action_encoder.projection.3.weight"].shape[0]
    m = SystemOneContrastiveModel(state_dim=39, num_actions=7, embedding_dim=emb)
    m.load_state_dict(sd)
    m.eval()
    return m


def evaluate_state_on_model(
    model: SystemOneContrastiveModel,
    ckpt_name: str,
    obs: np.ndarray,
    action_mask: np.ndarray,
    raw_state: dict,
    env_snapshot: sim.TempleRunSimEnv,
    scenario_name: str,
    seed: int,
    step: int,
    reachability_notes: str,
) -> dict:
    """Evaluate a single physically-grounded state on model and record all telemetry."""
    action_names = [C.Action(i).name for i in range(C.N_ACTIONS)]
    pos_actions, hard_negs = label_contrastive_actions(obs, action_mask)

    state_t = torch.from_numpy(obs).float().unsqueeze(0)
    mask_t = torch.from_numpy(action_mask).bool().unsqueeze(0)

    with torch.no_grad():
        out = model(state_t, action_mask=mask_t)
        raw_logits = out["logits"][0].cpu().numpy()
        out["masked_logits"][0].cpu().numpy()
        probs = out["probabilities"][0].cpu().numpy()
        tau = float(model.temperature.item())

    chosen_act = int(np.argmax(probs))
    chosen_act_name = action_names[chosen_act]

    # Evaluate outcome in cloned simulator
    env_eval = copy.deepcopy(env_snapshot)
    start_dist = float(raw_state.get("distance", 0.0))
    _next_obs, _reward, term, _trunc, info = env_eval.step(chosen_act)
    end_dist = float(info.get("raw_state", {}).get("distance", start_dist))
    dist_gained = max(0.0, end_dist - start_dist)
    
    death_type = info.get("death_type") if term else None
    outcome = "survived_step" if not term else f"died(type={death_type})"

    # Multi-step counterfactual survival for chosen action and all valid actions
    cf_outcomes = {}
    for act_id in range(C.N_ACTIONS):
        if not action_mask[act_id]:
            continue
        env_cf = copy.deepcopy(env_snapshot)
        _, _, t_step, _, i_step = env_cf.step(act_id)
        survived_step1 = not t_step
        surv_steps = 1 if survived_step1 else 0
        if survived_step1:
            # step NOOP up to 10 more steps to see collision horizon
            for _ in range(10):
                _, _, t_sub, _, _i_sub = env_cf.step(int(C.Action.NOOP))
                if t_sub:
                    break
                surv_steps += 1
        d_end = float(i_step.get("raw_state", {}).get("distance", start_dist))
        cf_outcomes[action_names[act_id]] = {
            "survived_step1": survived_step1,
            "steps_survived": surv_steps,
            "dist_gained": round(d_end - start_dist, 2),
            "death_type": i_step.get("death_type") if not survived_step1 else None,
        }

    return {
        "scenario": scenario_name,
        "checkpoint": ckpt_name,
        "temperature": round(tau, 6),
        "seed": seed,
        "simulator_step": step,
        "physically_reachable": True,
        "reachability_notes": reachability_notes,
        "raw_state": {
            "distance": round(float(raw_state.get("distance", 0.0)), 2),
            "velocity": round(float(raw_state.get("velocity", 0.0)), 2),
            "lane": round(float(raw_state.get("lane", 0.0)), 3),
            "cell_progress": round(float(raw_state.get("cell_progress", 0.0)), 3),
            "path_type": int(raw_state.get("path_type", -1)),
            "path_level": int(raw_state.get("path_level", -1)),
            "is_sliding": bool(raw_state.get("is_sliding", False)),
            "is_jumping": bool(raw_state.get("is_jumping", False)),
            "is_on_ground": bool(raw_state.get("is_on_ground", False)),
            "narrow_target_lane": raw_state.get("narrow_target_lane"),
        },
        "obs_key_features": {
            "must_jump": float(obs[6]),
            "must_slide": float(obs[7]),
            "is_turn": float(obs[11]),
            "can_turn_left": float(obs[9]),
            "can_turn_right": float(obs[10]),
            "next_must_jump": float(obs[15]),
            "next_must_slide": float(obs[16]),
            "cell_progress": round(float(obs[27]), 3),
            "lane_norm": round(float(obs[28]), 3),
            "narrow_norm": round(float(obs[29]), 3),
            "predicted_landing": round(float(obs[30]), 3),
            "slide_landing_hazard": round(float(obs[37]), 3),
        },
        "action_mask": [bool(b) for b in action_mask],
        "positive_labels": [action_names[a] for a in pos_actions],
        "hard_negatives": [action_names[a] for a in hard_negs],
        "logits_raw": {action_names[i]: round(float(raw_logits[i]), 4) for i in range(C.N_ACTIONS)},
        "probabilities": {action_names[i]: round(float(probs[i]), 6) for i in range(C.N_ACTIONS)},
        "chosen_action": chosen_act_name,
        "chosen_outcome": outcome,
        "chosen_dist_gained": round(dist_gained, 2),
        "counterfactual_outcomes": cf_outcomes,
    }


def find_and_diagnose_states():
    """Locate authentic physically reachable states in TempleRunSimEnv and diagnose both models."""
    models = {
        "Stage 3 (stage3_feedback.pt)": load_model(CKPT_S3),
        "Stage 2 (stage2_hard_neg.pt)": load_model(CKPT_S2),
    }

    results = []

    # 1. State: Clear straight-track state (seed 42, step 10)
    env = sim.TempleRunSimEnv()
    obs, info = env.reset(seed=42)
    for s in range(10):
        obs, _, _, _, info = env.step(int(C.Action.NOOP))
    mask = compute_action_mask(obs)
    for name, m in models.items():
        results.append(evaluate_state_on_model(
            model=m, ckpt_name=name, obs=obs, action_mask=mask,
            raw_state=info.get("raw_state", {}), env_snapshot=env,
            scenario_name="6. Clear Straight Track",
            seed=42, step=10, reachability_notes="Directly reached via 10 NOOP steps from start."
        ))

    # 2. State: next_must_jump at takeoff cp (seed 42, advance to hurdle)
    env = sim.TempleRunSimEnv()
    obs, info = env.reset(seed=42)
    for s in range(200):
        if obs[15] > 0.5 and 0.40 <= obs[27] <= 0.70:
            mask = compute_action_mask(obs)
            for name, m in models.items():
                results.append(evaluate_state_on_model(
                    model=m, ckpt_name=name, obs=obs, action_mask=mask,
                    raw_state=info.get("raw_state", {}), env_snapshot=env,
                    scenario_name="3a. Lookahead Jump (next_must_jump)",
                    seed=42, step=s, reachability_notes="Reached in natural rollout approaching hurdle."
                ))
            break
        obs, _, term, _, info = env.step(int(C.Action.NOOP) if obs[15] <= 0.5 else int(C.Action.JUMP))
        if term:
            break

    # 3. State: must_jump=1 (grounded, hurdle in nearest cell)
    # Reachable: run right up to the hurdle without jumping early
    env = sim.TempleRunSimEnv()
    obs, info = env.reset(seed=42)
    for s in range(200):
        if obs[6] > 0.5 and obs[3] > 0.5:
            mask = compute_action_mask(obs)
            for name, m in models.items():
                results.append(evaluate_state_on_model(
                    model=m, ckpt_name=name, obs=obs, action_mask=mask,
                    raw_state=info.get("raw_state", {}), env_snapshot=env,
                    scenario_name="3b. Immediate Jump (must_jump=1)",
                    seed=42, step=s, reachability_notes="Reached by delaying jump until hurdle enters cell 0."
                ))
            break
        # Take NOOP even when next_must_jump is seen, so we enter with must_jump=1
        obs, _, term, _, info = env.step(int(C.Action.NOOP))
        if term:
            break

    # 4. State: next_must_slide at different cell progress values
    # Run with curriculum start where slides spawn (>350m)
    env_slide = sim.TempleRunSimEnv(config={"start_distance": 350.0})
    obs, info = env_slide.reset(seed=777)
    for s in range(300):
        if obs[16] > 0.5:
            mask = compute_action_mask(obs)
            cp_val = round(float(obs[27]), 2)
            for name, m in models.items():
                results.append(evaluate_state_on_model(
                    model=m, ckpt_name=name, obs=obs, action_mask=mask,
                    raw_state=info.get("raw_state", {}), env_snapshot=env_slide,
                    scenario_name=f"2. Lookahead Slide (next_must_slide, cp={cp_val})",
                    seed=777, step=s, reachability_notes=f"Natural approach to Tree/Flame slide hazard at cp={cp_val}."
                ))
            break
        # jump over jumps, otherwise NOOP
        act = int(C.Action.JUMP) if obs[6] > 0.5 or (obs[15] > 0.5 and obs[27] > 0.4) else int(C.Action.NOOP)
        obs, _, term, _, info = env_slide.step(act)
        if term:
            break

    # 5. State: Grounded, non-sliding state with must_slide=1 (Emergency delayed slide)
    # Physically reachable by entering the slide cell without pressing slide beforehand
    env_slide2 = sim.TempleRunSimEnv(config={"start_distance": 350.0})
    obs, info = env_slide2.reset(seed=777)
    found_delayed_slide = False
    for s in range(300):
        if obs[16] > 0.5:
            # Found slide approach! Advance with NOOP until must_slide=1
            for sub_s in range(10):
                obs, _, term, _, info = env_slide2.step(int(C.Action.NOOP))
                if term:
                    break
                if obs[7] > 0.5 and obs[3] > 0.5 and obs[2] <= 0.5:
                    found_delayed_slide = True
                    mask = compute_action_mask(obs)
                    for name, m in models.items():
                        results.append(evaluate_state_on_model(
                            model=m, ckpt_name=name, obs=obs, action_mask=mask,
                            raw_state=info.get("raw_state", {}), env_snapshot=env_slide2,
                            scenario_name="1. Grounded must_slide=1 (Non-sliding)",
                            seed=777, step=s + sub_s + 1,
                            reachability_notes="Reached by withholding slide during approach cell and entering obstacle cell grounded."
                        ))
                    break
            if found_delayed_slide:
                break
        act = int(C.Action.JUMP) if obs[6] > 0.5 or (obs[15] > 0.5 and obs[27] > 0.4) else int(C.Action.NOOP)
        obs, _, term, _, info = env_slide2.step(act)
        if term:
            break

    # 6. State: Junction Turns (left and right)
    for turn_target in ["left", "right"]:
        env_turn = sim.TempleRunSimEnv()
        for seed_candidate in range(50):
            obs, info = env_turn.reset(seed=seed_candidate * 7 + 11)
            turn_found = False
            for s in range(80):
                can_l = bool(obs[9] > 0.5)
                can_r = bool(obs[10] > 0.5)
                is_t = bool(obs[11] > 0.5)
                if is_t and 0.28 <= obs[27] <= 0.55 and ((turn_target == "left" and can_l and not can_r) or (turn_target == "right" and can_r and not can_l)):
                    mask = compute_action_mask(obs)
                    for name, m in models.items():
                        results.append(evaluate_state_on_model(
                            model=m, ckpt_name=name, obs=obs, action_mask=mask,
                            raw_state=info.get("raw_state", {}), env_snapshot=env_turn,
                            scenario_name=f"5. Junction Turn ({turn_target.upper()})",
                            seed=seed_candidate * 7 + 11, step=s,
                            reachability_notes=f"Natural single-branch {turn_target} turn reached in rollout."
                        ))
                    turn_found = True
                    break
                # default navigation
                act = int(C.Action.JUMP) if obs[6] > 0.5 or (obs[15] > 0.5 and obs[27] > 0.4) else int(C.Action.NOOP)
                if is_t and (can_l or can_r):
                    act = int(C.Action.TURN_LEFT) if can_l else int(C.Action.TURN_RIGHT)
                obs, _, term, _, info = env_turn.step(act)
                if term:
                    break
            if turn_found:
                break

    # 7. State: Narrow bridges requiring left or right movement (>1600m start)
    for narrow_side in ["left", "right"]:
        env_narrow = sim.TempleRunSimEnv(config={"start_distance": 1650.0})
        for s_cand in range(30):
            obs, info = env_narrow.reset(seed=5000 + s_cand * 23)
            narrow_found = False
            for s in range(120):
                ntl = obs[29]
                lane = obs[28]
                is_narrow = abs(ntl - 0.5) > 0.05
                target_match = (narrow_side == "left" and ntl < 0.35) or (narrow_side == "right" and ntl > 0.65)
                if is_narrow and target_match and abs(lane - 0.5) < 0.15:
                    mask = compute_action_mask(obs)
                    for name, m in models.items():
                        results.append(evaluate_state_on_model(
                            model=m, ckpt_name=name, obs=obs, action_mask=mask,
                            raw_state=info.get("raw_state", {}), env_snapshot=env_narrow,
                            scenario_name=f"4. Narrow Bridge ({narrow_side.upper()}, ntl={ntl:.3f})",
                            seed=5000 + s_cand * 23, step=s,
                            reachability_notes=f"Grounded runner approaching {narrow_side} narrow strip from center lane."
                        ))
                    narrow_found = True
                    break
                # default action
                act = int(C.Action.JUMP) if obs[6] > 0.5 or (obs[15] > 0.5 and obs[27] > 0.4) else int(C.Action.NOOP)
                if obs[11] > 0.5:
                    act = int(C.Action.TURN_LEFT) if obs[9] > 0.5 else int(C.Action.TURN_RIGHT)
                obs, _, term, _, info = env_narrow.step(act)
                if term:
                    break
            if narrow_found:
                break

    # Save diagnostic results to scratch JSON
    out_file = PROJECT_ROOT / "scratch" / "deep_diagnostic_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved {len(results)} detailed diagnostic records to: {out_file}")
    
    # Print formatted summary table
    print("\n" + "=" * 115)
    print(f"{'Scenario':<32} {'Model':<12} {'Chosen':<13} {'Prob':<8} {'Outcome':<18} {'CF Best Surv':<15} {'Pos Labels':<15}")
    print("=" * 115)
    for r in results:
        scen = r["scenario"]
        m_short = "Stage 3" if "Stage 3" in r["checkpoint"] else "Stage 2"
        chosen = r["chosen_action"]
        prob = f"{r['probabilities'][chosen]:.4f}"
        outcome = r["chosen_outcome"]
        cf_best = max((k for k, v in r["counterfactual_outcomes"].items() if v["survived_step1"]), default="NONE")
        pos = ",".join(r["positive_labels"])
        print(f"{scen:<32} {m_short:<12} {chosen:<13} {prob:<8} {outcome:<18} {cf_best:<15} {pos:<15}")
    print("=" * 115)


if __name__ == "__main__":
    find_and_diagnose_states()
