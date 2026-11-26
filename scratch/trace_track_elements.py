"""Trace exact cell_progress and track elements on custom track."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(r"d:\project\System-1-model")
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SIM_SRC))

import templerun_rl.constants as C
import templerun_rl.sim_env as sim

track = [
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    sim._element(type=1, level=2, obstacles=sim.OBST_TREE_SLIDE),
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
]

env = sim.TempleRunSimEnv(track_source=track, seed=42)
obs, info = env.reset()
print(f"Initial: cell_idx={env._cell_index} dist_into_cell={env._dist_into_cell} cp={obs[27]:.3f} nms={obs[16]}")

for i in range(20):
    obs, r, term, trunc, info = env.step(int(C.Action.NOOP))
    raw = info.get("raw_state", {})
    print(f"Step {i+1:2d}: cell_idx={env._cell_index} dist_into_cell={env._dist_into_cell:.2f} cp={obs[27]:.3f} nms={obs[16]} ms={obs[7]} term={term} death={info.get('death_type')}")
    if term:
        break
