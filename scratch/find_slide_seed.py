"""Find exact slide encounter in procedural environment using RuleBasedAgent."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(r"d:\project\System-1-model")
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SIM_SRC))

import templerun_rl.sim_env as sim

from baselines.rule_based_agent import RuleBasedAgent

agent = RuleBasedAgent()
found_seed = None

for seed in range(50):
    env = sim.TempleRunSimEnv(config={"start_distance": 350.0})
    obs, info = env.reset(seed=seed)
    
    steps = []
    slide_seen = False
    
    for step in range(200):
        nms = obs[16]
        ms = obs[7]
        cp = obs[27]
        pred_cp = obs[30]
        is_ground = obs[3]
        is_slide = obs[2]
        
        if nms > 0.5 or ms > 0.5:
            slide_seen = True
            steps.append({
                "step": step,
                "dist": round(info.get("raw_state", {}).get("distance", 0.0), 2),
                "nms": float(nms),
                "ms": float(ms),
                "cp": round(float(cp), 3),
                "pred_cp": round(float(pred_cp), 3),
                "ground": float(is_ground),
                "sliding": float(is_slide),
            })
            if ms > 0.5 and len(steps) > 4:
                found_seed = seed
                break
                
        act = agent.predict(obs, info)
        obs, r, term, trunc, info = env.step(act)
        if term:
            break
            
    if found_seed is not None:
        print(f"Found slide encounter on seed {found_seed}!")
        print(f"{'Step':<6} {'Dist':<8} {'nms':<6} {'ms':<6} {'cp':<8} {'pred_cp':<10} {'ground':<8} {'sliding':<8}")
        print("-" * 65)
        for s in steps:
            print(f"{s['step']:<6} {s['dist']:<8.2f} {s['nms']:<6.0f} {s['ms']:<6.0f} {s['cp']:<8.3f} {s['pred_cp']:<10.3f} {s['ground']:<8.0f} {s['sliding']:<8.0f}")
        break
