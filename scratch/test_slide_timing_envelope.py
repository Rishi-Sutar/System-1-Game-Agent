"""Test the exact physical timing envelope of sliding on approach cell (next_must_slide=1).
Determine min and max cell_progress where SLIDE survives."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(r"d:\project\System-1-model")
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SIM_SRC))

import numpy as np
import templerun_rl.constants as C
import templerun_rl.sim_env as sim

track = [
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    sim._element(type=1, level=2, obstacles=sim.OBST_TREE_SLIDE),
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
]

# Run tests by pausing at different cell_progress on cell 0 (where next_must_slide=1) and executing SLIDE
results = []
for cp_target in np.linspace(0.05, 0.95, 19):
    env = sim.TempleRunSimEnv(track_source=track, seed=42)
    obs, info = env.reset()
    
    # step NOOP until cp >= cp_target
    stepped = 0
    actual_cp = obs[27]
    while obs[27] < cp_target and stepped < 30:
        actual_cp = obs[27]
        obs, reward, term, trunc, info = env.step(int(C.Action.NOOP))
        stepped += 1
        if term:
            break
            
    if term:
        results.append((cp_target, actual_cp, False, "died_before_slide", info.get("death_type")))
        continue
        
    # Now execute SLIDE!
    obs, reward, term, trunc, info = env.step(int(C.Action.SLIDE))
    if term:
        results.append((cp_target, actual_cp, False, "died_on_slide_step", info.get("death_type")))
        continue
        
    # Follow through with NOOP to see if runner survives the entire TreeSlide obstacle
    survived = True
    death = None
    for follow_step in range(15):
        obs, reward, term, trunc, info = env.step(int(C.Action.NOOP))
        if term:
            survived = False
            death = info.get("death_type")
            break
            
    results.append((cp_target, actual_cp, survived, "cleared" if survived else "died_later", death))

print(f"{'Target cp':<12} {'Actual cp':<12} {'Survived?':<12} {'Outcome':<20} {'DeathType':<10}")
print("-" * 70)
for r in results:
    print(f"{r[0]:<12.3f} {r[1]:<12.3f} {r[2]!s:<12} {r[3]:<20} {r[4]!s:<10}")
