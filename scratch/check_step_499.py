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

s5 = SystemOneAgent("checkpoints/stage5_candidate_c.pt")
s3 = SystemOneAgent("checkpoints/stage3_feedback.pt")

for name, ag in [("S3", s3), ("S5", s5)]:
    env = sim.TempleRunSimEnv()
    obs, info = env.reset(seed=10799)
    for s in range(510):
        act = ag.predict(obs, info)
        if s in range(492, 503):
            raw = info["raw_state"]
            c = getattr(env, "_cell_index", -1)
            d = raw["distance"]
            cp = raw["cell_progress"]
            aname = C.Action(act).name
            print(f"{name} s={s:3d} c={c:3d} dist={d:6.1f} cp={cp:.2f} act={aname:<10} jmp={obs[6]}/{obs[15]}")
        obs, rew, term, trunc, info = env.step(act)
        if term:
            print(f"{name} DIED at s={s} c={getattr(env, '_cell_index', -1)} death_type={info.get('death_type')}")
            break
