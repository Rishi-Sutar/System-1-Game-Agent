"""Deep trace analysis of divergence episodes between Stage 3 and Stage 4."""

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
from game.action_controller import compute_action_mask


def trace_episode(seed: int, scenario_type: str = "standard"):
    s3_agent = SystemOneAgent(checkpoint_path="checkpoints/stage3_feedback.pt")
    s4_agent = SystemOneAgent(checkpoint_path="checkpoints/stage4_recovery.pt")
    
    cfg = None
    if scenario_type == "late_game":
        cfg = {
            "start_distance": 350.0,
            "curriculum_max_start_dist": 2250.0,
            "curriculum_deep_start_frac": 1.0,
        }
        
    print(f"\n{'='*80}\nTRACING SEED {seed} ({scenario_type.upper()})\n{'='*80}")
    
    def run_agent_trace(agent, name):
        env = sim.TempleRunSimEnv(config=cfg, max_episode_steps=3000)
        obs, info = env.reset(seed=seed)
        
        history = []
        terminated = False
        truncated = False
        step = 0
        
        while not (terminated or truncated) and step < 3000:
            mask = compute_action_mask(obs)
            raw = info.get("raw_state", {})
            cell_idx = getattr(env, "_cell_index", -1)
            
            # Predict
            act = agent.predict(obs, info)
            scores = agent.last_decision.scores if hasattr(agent, "last_decision") else None
            probs = agent.last_decision.probabilities if hasattr(agent, "last_decision") else None
            
            rec = {
                "step": step,
                "cell_idx": cell_idx,
                "distance": float(raw.get("distance", 0.0)),
                "lane": float(raw.get("lane", 0.0)),
                "velocity": float(raw.get("velocity", 0.0)),
                "cell_progress": float(raw.get("cell_progress", 0.0)),
                "is_turn": bool(obs[11] > 0.5),
                "can_turn_l": bool(obs[9] > 0.5),
                "can_turn_r": bool(obs[10] > 0.5),
                "must_jump": bool(obs[6] > 0.5),
                "must_slide": bool(obs[7] > 0.5),
                "next_must_jump": bool(obs[15] > 0.5),
                "next_must_slide": bool(obs[16] > 0.5),
                "narrow_norm": float(obs[29]),
                "action": int(act),
                "action_name": C.Action(int(act)).name,
                "mask": [bool(b) for b in mask],
                "scores": [round(float(x), 3) for x in scores] if scores is not None else [],
                "probs": [round(float(x), 3) for x in probs] if probs is not None else [],
            }
            history.append(rec)
            
            obs, _rew, terminated, truncated, info = env.step(act)
            step += 1
            
        final_raw = info.get("raw_state", {})
        return {
            "name": name,
            "final_distance": float(final_raw.get("distance", 0.0)),
            "death_type": info.get("death_type"),
            "terminated": terminated,
            "truncated": truncated,
            "steps": step,
            "history": history
        }

    res_s3 = run_agent_trace(s3_agent, "Stage 3")
    res_s4 = run_agent_trace(s4_agent, "Stage 4")
    
    print(f"Stage 3: {res_s3['final_distance']:.1f}m ({res_s3['steps']} steps, death={res_s3['death_type']})")
    print(f"Stage 4: {res_s4['final_distance']:.1f}m ({res_s4['steps']} steps, death={res_s4['death_type']})")
    
    # Analyze point of divergence
    min_steps = min(res_s3["steps"], res_s4["steps"])
    first_diff_step = None
    for i in range(min_steps):
        if res_s3["history"][i]["action"] != res_s4["history"][i]["action"]:
            first_diff_step = i
            break
            
    print(f"First action difference occurred at step {first_diff_step}:")
    if first_diff_step is not None:
        start_idx = max(0, first_diff_step - 2)
        end_idx = min(min_steps, first_diff_step + 5)
        for idx in range(start_idx, end_idx):
            h3 = res_s3["history"][idx]
            h4 = res_s4["history"][idx]
            marker = " *** DIFF ***" if h3["action"] != h4["action"] else ""
            print(f"  [Step {idx:04d} | Cell {h4['cell_idx']}] S3: {h3['action_name']:<12} (lane={h3['lane']:+.2f}) | S4: {h4['action_name']:<12} (lane={h4['lane']:+.2f}){marker}")
            if idx == first_diff_step:
                print(f"    S3 Probs: {h3['probs']}")
                print(f"    S4 Probs: {h4['probs']}")
                print(f"    Obs: is_turn={h4['is_turn']}, can_l={h4['can_turn_l']}, can_r={h4['can_turn_r']}, jump={h4['must_jump']}/{h4['next_must_jump']}, slide={h4['must_slide']}/{h4['next_must_slide']}, narrow={h4['narrow_norm']:.2f}")

    # Inspect the final 5 steps of the earlier dying agent
    earlier = res_s4 if res_s4["steps"] < res_s3["steps"] else res_s3
    other = res_s3 if earlier is res_s4 else res_s4
    print(f"\nFinal steps of {earlier['name']} before death (death_type={earlier['death_type']}):")
    f_start = max(0, earlier["steps"] - 8)
    for idx in range(f_start, earlier["steps"]):
        h_e = earlier["history"][idx]
        h_o = other["history"][idx] if idx < other["steps"] else None
        o_str = f"| {other['name']}: {h_o['action_name']:<12} (lane={h_o['lane']:+.2f})" if h_o else ""
        print(f"  Step {idx:04d} (Cell {h_e['cell_idx']}, dist={h_e['distance']:.1f}m): {earlier['name']}: {h_e['action_name']:<12} (lane={h_e['lane']:+.2f}, cp={h_e['cell_progress']:.2f}, turn={h_e['is_turn']}, jmp={h_e['must_jump']}/{h_e['next_must_jump']}) {o_str}")
        print(f"    {earlier['name']} Probs: {h_e['probs']} (Act={h_e['action_name']})")

if __name__ == "__main__":
    # Trace seeds
    trace_episode(10799, "standard")
    trace_episode(11479, "standard")
    trace_episode(21496, "late_game")
