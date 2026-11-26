"""Investigate reachable must_slide=1 (grounded, non-sliding) and must_jump=1 states.
Also inspect why 3a chose NOOP."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"d:\project\System-1-model")
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SIM_SRC))

import templerun_rl.constants as C
import templerun_rl.sim_env as sim

from game.action_controller import compute_action_mask
from scratch.deep_diagnostic import CKPT_S2, CKPT_S3, evaluate_state_on_model, load_model

model_s3 = load_model(CKPT_S3)
model_s2 = load_model(CKPT_S2)

# Test 1: Injected TreeSlide obstacle track to test physical reachability of must_slide=1
# Track layout: Cell 0: Start, Cell 1: TreeSlide (type=1, level=2, obstacles=sim.OBST_TREE_SLIDE), Cell 2: Straight
track = [
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    sim._element(type=1, level=2, obstacles=sim.OBST_TREE_SLIDE),
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
]

env = sim.TempleRunSimEnv(track_source=track, seed=42)
obs, info = env.reset()

print("Stepping forward toward TreeSlide with NOOP...")
records = []
for step in range(25):
    # record state
    ms = obs[7]
    nms = obs[16]
    cp = obs[27]
    is_ground = obs[3]
    is_slide = obs[2]
    print(f"Step {step:2d} | cell_idx={getattr(env, '_cell_index', -1)} cp={cp:.3f} | next_slide={nms:.0f} must_slide={ms:.0f} is_ground={is_ground:.0f} is_slide={is_slide:.0f}")

    if ms > 0.5 and is_ground > 0.5 and is_slide <= 0.5:
        print(f"  >>> REACHED grounded non-sliding must_slide=1 state at step {step}! <<<")
        mask = compute_action_mask(obs)
        r_s3 = evaluate_state_on_model(
            model=model_s3, ckpt_name="Stage 3", obs=obs, action_mask=mask,
            raw_state=info.get("raw_state", {}), env_snapshot=env,
            scenario_name=f"1. Emergency Slide (must_slide=1, cp={cp:.2f})",
            seed=42, step=step, reachability_notes="Reached on injected TreeSlide track by stepping NOOP until obstacle cell entry."
        )
        r_s2 = evaluate_state_on_model(
            model=model_s2, ckpt_name="Stage 2", obs=obs, action_mask=mask,
            raw_state=info.get("raw_state", {}), env_snapshot=env,
            scenario_name=f"1. Emergency Slide (must_slide=1, cp={cp:.2f})",
            seed=42, step=step, reachability_notes="Reached on injected TreeSlide track by stepping NOOP until obstacle cell entry."
        )
        records.extend([r_s3, r_s2])
        
        # Test counterfactual outcomes of executing SLIDE vs NOOP vs JUMP right here!
        for test_act in [C.Action.SLIDE, C.Action.NOOP, C.Action.JUMP]:
            env_cf = copy.deepcopy(env)
            o_cf, r_cf, term_cf, trunc_cf, i_cf = env_cf.step(int(test_act))
            death = i_cf.get("death_type") if term_cf else "NONE"
            print(f"      CF Action {test_act.name:<12}: survived_step1={not term_cf} (death={death})")
            if not term_cf:
                # advance 5 more steps with NOOP
                surv_steps = 1
                for _ in range(5):
                    _, _, t5, _, i5 = env_cf.step(int(C.Action.NOOP))
                    if t5:
                        break
                    surv_steps += 1
                print(f"         survived {surv_steps} subsequent steps under obstacle!")

    obs, reward, term, trunc, info = env.step(int(C.Action.NOOP))
    if term:
        print(f"Died at step {step} with death_type={info.get('death_type')}")
        break

# Test 2: Injected Hole obstacle to test physical reachability of must_jump=1
track_hole = [
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    sim._element(type=1, level=2, obstacles=sim.OBST_HOLE),
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
]
env_h = sim.TempleRunSimEnv(track_source=track_hole, seed=42)
obs, info = env_h.reset()
print("\nStepping forward toward Hole with NOOP...")
for step in range(25):
    mj = obs[6]
    nmj = obs[15]
    cp = obs[27]
    is_ground = obs[3]
    is_jump = obs[1]
    print(f"Step {step:2d} | cp={cp:.3f} | next_jump={nmj:.0f} must_jump={mj:.0f} is_ground={is_ground:.0f} is_jump={is_jump:.0f}")

    if mj > 0.5 and is_ground > 0.5 and is_jump <= 0.5:
        print(f"  >>> REACHED grounded must_jump=1 state at step {step}! <<<")
        mask = compute_action_mask(obs)
        r_s3 = evaluate_state_on_model(
            model=model_s3, ckpt_name="Stage 3", obs=obs, action_mask=mask,
            raw_state=info.get("raw_state", {}), env_snapshot=env_h,
            scenario_name=f"3b. Immediate Jump (must_jump=1, cp={cp:.2f})",
            seed=42, step=step, reachability_notes="Reached on injected Hole track by advancing NOOP into hole cell."
        )
        records.append(r_s3)
        for test_act in [C.Action.JUMP, C.Action.NOOP, C.Action.SLIDE]:
            env_cf = copy.deepcopy(env_h)
            o_cf, r_cf, term_cf, trunc_cf, i_cf = env_cf.step(int(test_act))
            death = i_cf.get("death_type") if term_cf else "NONE"
            print(f"      CF Action {test_act.name:<12}: survived_step1={not term_cf} (death={death})")

    obs, reward, term, trunc, info = env_h.step(int(C.Action.NOOP))
    if term:
        print(f"Died at step {step} with death_type={info.get('death_type')}")
        break

# Save all records
with open(PROJECT_ROOT / "scratch" / "deep_diagnostic_emergency.json", "w") as f:
    json.dump(records, f, indent=2)

print("\n--- Summary of Emergency States ---")
for r in records:
    scen = r["scenario"]
    m_short = r["checkpoint"]
    chosen = r["chosen_action"]
    prob = r["probabilities"][chosen]
    out = r["chosen_outcome"]
    logits = r["logits_raw"]
    print(f"{scen} | {m_short}: Chosen={chosen} (P={prob:.4f}, logit={logits[chosen]:.2f}) | SLIDE logit={logits.get('SLIDE')} NOOP logit={logits.get('NOOP')} JUMP logit={logits.get('JUMP')}")
