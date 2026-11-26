"""Trace natural procedural approach to slide obstacle in TempleRunSimEnv."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(r"d:\project\System-1-model")
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SIM_SRC))

import templerun_rl.constants as C
import templerun_rl.sim_env as sim

env = sim.TempleRunSimEnv(config={"start_distance": 350.0})
obs, info = env.reset(seed=123)

approach_steps = []
in_slide_approach = False

for step in range(300):
    nms = obs[16]
    ms = obs[7]
    cp = obs[27]
    pred_cp = obs[30]
    is_ground = obs[3]
    is_slide = obs[2]
    
    if nms > 0.5 or ms > 0.5:
        in_slide_approach = True
        approach_steps.append({
            "step": step,
            "dist": round(info.get("raw_state", {}).get("distance", 0.0), 2),
            "next_must_slide": float(nms),
            "must_slide": float(ms),
            "cell_progress": round(float(cp), 3),
            "pred_landing_cp": round(float(pred_cp), 3),
            "is_on_ground": float(is_ground),
            "is_sliding": float(is_slide),
        })
        if ms > 0.5:
            # We entered the obstacle cell!
            break
            
    # Survival policy: slide when nms > 0.5 and cp > 0.45
    if nms > 0.5 and cp >= 0.45:
        act = int(C.Action.SLIDE)
    elif obs[15] > 0.5 and cp >= 0.40:
        act = int(C.Action.JUMP)
    elif obs[11] > 0.5:
        act = int(C.Action.TURN_LEFT) if obs[9] > 0.5 else int(C.Action.TURN_RIGHT)
    else:
        act = int(C.Action.NOOP)
        
    obs, r, term, trunc, info = env.step(act)
    if term:
        print(f"Terminated at step {step}: death_type={info.get('death_type')}")
        break

print(f"Total approach steps recorded: {len(approach_steps)}")
print(f"{'Step':<6} {'Dist':<8} {'nms':<6} {'ms':<6} {'cp':<8} {'pred_cp':<10} {'ground':<8} {'sliding':<8}")
print("-" * 65)
for s in approach_steps:
    print(f"{s['step']:<6} {s['dist']:<8.2f} {s['next_must_slide']:<6.0f} {s['must_slide']:<6.0f} {s['cell_progress']:<8.3f} {s['pred_landing_cp']:<10.3f} {s['is_on_ground']:<8.0f} {s['is_sliding']:<8.0f}")
