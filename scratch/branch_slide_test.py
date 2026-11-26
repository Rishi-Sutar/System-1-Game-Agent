"""Branch from step 77 and 78 to test delayed slide reachability and survival."""
from __future__ import annotations

import copy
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
env = sim.TempleRunSimEnv(config={"start_distance": 350.0})
obs, info = env.reset(seed=1)

# Advance to step 77 (cp=0.460)
for step in range(77):
    act = agent.predict(obs, info)
    obs, r, term, trunc, info = env.step(act)

print(f"At Step 77: cp={obs[27]:.3f}, nms={obs[16]}, ms={obs[7]}, is_slide={obs[2]}")

# Branch A: Slide at Step 77 (early slide)
env_a = copy.deepcopy(env)
o_a, r_a, t_a, tr_a, i_a = env_a.step(int(C.Action.SLIDE))
print(f"Branch A (slide at step 77, cp=0.46): next_obs cp={o_a[27]:.3f}, ms={o_a[7]}, is_slide={o_a[2]}, term={t_a}")
# Follow 10 NOOP steps
surv_a = True
for _ in range(10):
    o_a, _, t_a, _, i_a = env_a.step(int(C.Action.NOOP))
    if t_a:
        surv_a = False
        print(f"  Branch A died at step: death_type={i_a.get('death_type')}")
        break
print(f"  Branch A overall survived: {surv_a}")

# Advance original env to step 78 (cp=0.732) with NOOP
obs, r, term, trunc, info = env.step(int(C.Action.NOOP))
print(f"\nAt Step 78 (after NOOP at 77): cp={obs[27]:.3f}, nms={obs[16]}, ms={obs[7]}, is_slide={obs[2]}")

# Branch B: Slide at Step 78 (standard slide)
env_b = copy.deepcopy(env)
o_b, r_b, t_b, tr_b, i_b = env_b.step(int(C.Action.SLIDE))
print(f"Branch B (slide at step 78, cp=0.73): next_obs cp={o_b[27]:.3f}, ms={o_b[7]}, is_slide={o_b[2]}, term={t_b}")
surv_b = True
for _ in range(10):
    o_b, _, t_b, _, i_b = env_b.step(int(C.Action.NOOP))
    if t_b:
        surv_b = False
        print(f"  Branch B died at step: death_type={i_b.get('death_type')}")
        break
print(f"  Branch B overall survived: {surv_b}")

# Branch C: NOOP at Step 78 (delayed slide test)
env_c = copy.deepcopy(env)
o_c, r_c, t_c, tr_c, i_c = env_c.step(int(C.Action.NOOP))
print(f"\nBranch C (NOOP at step 78): next_obs cp={o_c[27]:.3f}, nms={o_c[16]}, ms={o_c[7]}, is_slide={o_c[2]}, term={t_c}, death={i_c.get('death_type')}")
if not t_c:
    # If alive on entry, test if sliding NOW survives!
    o_c2, r_c2, t_c2, tr_c2, i_c2 = env_c.step(int(C.Action.SLIDE))
    print(f"  Branch C: sliding at entry: term={t_c2}, death={i_c2.get('death_type')}")
