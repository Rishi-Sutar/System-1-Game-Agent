"""Test early slide survival limits using RuleBasedAgent navigation."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(r"d:\project\System-1-model")
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SIM_SRC))

import templerun_rl.constants as C
import templerun_rl.sim_env as sim

from baselines.rule_based_agent import RuleBasedAgent

agent = RuleBasedAgent()

for slide_step in [75, 76, 77, 78]:
    env = sim.TempleRunSimEnv(config={"start_distance": 350.0})
    obs, info = env.reset(seed=1)
    for s in range(slide_step):
        act = agent.predict(obs, info)
        obs, r, term, trunc, info = env.step(act)
        
    cp_at_slide = obs[27]
    nms_at_slide = obs[16]
    
    # Execute SLIDE
    obs, r, term, trunc, info = env.step(int(C.Action.SLIDE))
    surv_step1 = not term
    
    # Follow through 12 steps
    surv_all = surv_step1
    death = None
    for follow in range(12):
        if not surv_all:
            break
        obs, r, term, trunc, info = env.step(int(C.Action.NOOP))
        if term:
            surv_all = False
            death = info.get("death_type")
            break
            
    print(f"Slide at step {slide_step:2d} (cp={cp_at_slide:.3f}, nms={nms_at_slide:.0f}): Step1={surv_step1} AllSurv={surv_all} Death={death}")
