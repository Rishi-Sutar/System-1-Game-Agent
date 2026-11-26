"""Verify whether grounded must_slide=1 with is_sliding=0 is ever physically reachable in TempleRunSimEnv."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(r"d:\project\System-1-model")
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SIM_SRC))

import templerun_rl.constants as C
import templerun_rl.sim_env as sim

# Search across 100 episodes for ANY transition where obs[7] == 1.0 (must_slide) AND obs[2] == 0.0 (is_sliding == 0) AND obs[0] == 0.0 (not dead)
env = sim.TempleRunSimEnv(config={"start_distance": 350.0})
found = 0
total_transitions = 0
must_slide_total = 0

for ep in range(100):
    obs, info = env.reset(seed=ep * 13 + 5)
    for step in range(500):
        total_transitions += 1
        is_dead = bool(obs[0] > 0.5)
        is_slide = bool(obs[2] > 0.5)
        must_slide = bool(obs[7] > 0.5)
        
        if must_slide:
            must_slide_total += 1
            if not is_slide and not is_dead:
                found += 1
                print(f"FOUND: ep={ep} step={step} cp={obs[27]:.3f} is_ground={obs[3]}")
                
        # Random policy with sliding
        if obs[16] > 0.5 and obs[27] > 0.4:
            act = int(C.Action.SLIDE)
        elif obs[15] > 0.5 and obs[27] > 0.4:
            act = int(C.Action.JUMP)
        elif obs[11] > 0.5:
            act = int(C.Action.TURN_LEFT) if obs[9] > 0.5 else int(C.Action.TURN_RIGHT)
        else:
            act = int(C.Action.NOOP)
            
        obs, reward, term, trunc, info = env.step(act)
        if term or trunc:
            break

print(f"\nResult across 100 episodes ({total_transitions} transitions):")
print(f"  Transitions with must_slide=1: {must_slide_total}")
print(f"  Transitions with must_slide=1 AND is_sliding=0 AND alive: {found}")
