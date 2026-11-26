"""Test Stage 5 candidates on the exact divergence seeds 10799 and 21496."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import templerun_rl.sim_env as sim

from agents.system1_agent import SystemOneAgent

models = {
    "Stage 3": "checkpoints/stage3_feedback.pt",
    "Stage 4": "checkpoints/stage4_recovery.pt",
    "Stage 5B": "checkpoints/stage5_candidate_b.pt",
    "Stage 5C": "checkpoints/stage5_candidate_c.pt",
}

for seed, scen in [(10799, "standard"), (21496, "late_game")]:
    print("=" * 75)
    print(f"TESTING SEED {seed} ({scen.upper()})")
    print("=" * 75)
    cfg = None
    if scen == "late_game":
        cfg = {"start_distance": 350.0, "curriculum_max_start_dist": 2250.0, "curriculum_deep_start_frac": 1.0}
        
    for name, path in models.items():
        agent = SystemOneAgent(checkpoint_path=path)
        env = sim.TempleRunSimEnv(config=cfg, max_episode_steps=3000)
        obs, info = env.reset(seed=seed)
        start_dist = info["raw_state"]["distance"]
        
        for step in range(3000):
            act = agent.predict(obs, info)
            obs, rew, term, trunc, info = env.step(act)
            if term or trunc:
                end_dist = info["raw_state"]["distance"]
                gain = end_dist - start_dist
                status = "TRUNCATED" if trunc else f"DIED(type={info.get('death_type')})"
                print(f"  {name:<10}: DistGained={gain:7.1f}m ({step:4d} steps) | {status}")
                break
