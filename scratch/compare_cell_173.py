import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import templerun_rl.constants as C
import templerun_rl.sim_env as sim

from agents.system1_agent import SystemOneAgent

s3 = SystemOneAgent("checkpoints/stage3_feedback.pt")
s4 = SystemOneAgent("checkpoints/stage4_recovery.pt")

for name, agent in [("Stage 3", s3), ("Stage 4", s4)]:
    print(f"\n--- {name} on Seed 10799 around cell 171-175 ---")
    env = sim.TempleRunSimEnv()
    obs, info = env.reset(seed=10799)
    for step in range(1000):
        act = agent.predict(obs, info)
        c_idx = getattr(env, "_cell_index", -1)
        raw = info["raw_state"]
        if c_idx in [171, 172, 173, 174, 175]:
            print(f"[{name}] step={step:4d} cell={c_idx} dist={raw['distance']:.1f}m lane={raw['lane']:+.3f} cp={raw['cell_progress']:.3f} act={C.Action(act).name:<12} is_turn={obs[11]:.1f} probs={agent.last_decision.probabilities}")
        obs, rew, term, trunc, info = env.step(act)
        if term:
            print(f"[{name}] TERMINATED at step {step}, cell {getattr(env, '_cell_index', -1)}, death_type={info.get('death_type')}")
            break
