"""Counterfactual rollout validator for TempleRun contrastive labels."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import templerun_rl.constants as C
import templerun_rl.sim_env as sim

from baselines.rule_based_agent import RuleBasedAgent
from data.generator import label_contrastive_actions
from game.action_controller import compute_action_mask


def classify_state_scenario(obs: np.ndarray) -> str:
    """Assign a human-readable scenario tag matching our controlled test categories."""
    is_on_ground = bool(obs[3] > 0.5)
    must_jump = bool(obs[6] > 0.5)
    must_slide = bool(obs[7] > 0.5)
    is_turn = bool(obs[11] > 0.5)
    next_jump = bool(obs[15] > 0.5)
    next_slide = bool(obs[16] > 0.5)
    cp = float(obs[27])
    lane_norm = float(obs[28])
    narrow_norm = float(obs[29])
    pred_cp = float(obs[30])

    if is_turn:
        return "junction_turn"
    if not is_on_ground or bool(obs[2] > 0.5):
        return "airborne_or_sliding"
    if must_slide or (next_slide and (cp >= 0.45 or pred_cp >= 0.95)):
        return "slide_window"
    if must_jump:
        return "immediate_jump"
    if next_jump:
        return "lookahead_jump"
    if (0.10 <= narrow_norm <= 0.90) and abs(narrow_norm - 0.5) > 0.05 and abs(lane_norm - narrow_norm) > 0.08:
        return "narrow_correction"
    if lane_norm < 0.25 or lane_norm > 0.75:
        return "wall_recovery"
    return "clear_straight"


def collect_diverse_scenario_snapshots(
    max_per_scenario: int = 8,
    seed: int = 777,
) -> list[dict[str, Any]]:
    """Run controlled rollouts across low- and high-speed simulator configs to snapshot scenarios."""
    target_scenarios = {
        "junction_turn",
        "immediate_jump",
        "lookahead_jump",
        "slide_window",
        "narrow_correction",
        "wall_recovery",
        "clear_straight",
        "airborne_or_sliding",
    }
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    configs = [
        None,
        {"curriculum_max_start_dist": 2600.0, "curriculum_deep_start_frac": 1.0},
    ]

    agent = RuleBasedAgent()
    rng = np.random.default_rng(seed)

    for cfg_idx, cfg in enumerate(configs):
        env = sim.TempleRunSimEnv(config=cfg, seed=seed + cfg_idx * 50)
        for ep in range(40):
            if all(len(buckets[s]) >= max_per_scenario for s in target_scenarios):
                break
            obs, info = env.reset(seed=seed + cfg_idx * 1000 + ep * 19)
            for step in range(400):
                scen = classify_state_scenario(obs)
                if scen in target_scenarios and len(buckets[scen]) < max_per_scenario:
                    buckets[scen].append(
                        {
                            "scenario": scen,
                            "obs": obs.copy(),
                            "env": copy.deepcopy(env),
                            "step": step,
                            "distance": float(info.get("distance", 0.0)),
                        }
                    )
                # Inject slight exploratory lane jitter on clear straights to sample wall_recovery too
                if scen == "clear_straight" and rng.random() < 0.15:
                    action = int(rng.choice([C.Action.STRAFE_LEFT, C.Action.STRAFE_RIGHT]))
                else:
                    action = agent.predict(obs, info)
                obs, _, term, trunc, info = env.step(action)
                if term or trunc:
                    break

    snapshots: list[dict[str, Any]] = []
    for scen in sorted(buckets):
        snapshots.extend(buckets[scen])
    return snapshots


def _continuation_policy(obs: np.ndarray) -> int:
    """Clean oracle-aligned continuation policy (mirrors fixed label_contrastive_actions)."""
    mask = compute_action_mask(obs)
    pos, _ = label_contrastive_actions(obs, mask)
    return int(pos[0])


def evaluate_counterfactual_action(
    base_env: sim.TempleRunSimEnv,
    candidate_action: int,
    horizon: int = 15,
) -> dict[str, Any]:
    """Clone base_env, execute candidate_action, then roll forward under clean continuation."""
    env = copy.deepcopy(base_env)
    start_dist = float(env.raw_state().get("distance", 0.0))
    start_stumbles = int(env.raw_state().get("stumble_count", 0))

    obs, reward_1, term, trunc, info = env.step(candidate_action)
    survived_step1 = not term
    cum_reward = float(reward_1)
    steps_survived = 1 if survived_step1 else 0

    if survived_step1 and not trunc:
        for _ in range(horizon - 1):
            next_act = _continuation_policy(obs)
            obs, r, term, trunc, info = env.step(next_act)
            cum_reward += float(r)
            if term:
                break
            steps_survived += 1
            if trunc:
                break

    end_state = info.get("raw_state", {})
    end_dist = float(end_state.get("distance", start_dist))
    end_stumbles = int(end_state.get("stumble_count", start_stumbles))

    return {
        "action": int(candidate_action),
        "action_name": C.Action(candidate_action).name,
        "survived_step1": bool(survived_step1),
        "survived_horizon": bool(not term),
        "steps_survived": int(steps_survived),
        "stumbled": bool(end_stumbles > start_stumbles),
        "distance_gained": float(end_dist - start_dist),
        "total_reward": float(cum_reward),
        "death_type": info.get("death_type"),
    }


def run_counterfactual_validation(
    max_per_scenario: int = 6,
    horizon: int = 15,
    report_path: str | Path = "docs/counterfactual_validation.md",
    json_path: str | Path = "data/processed/counterfactual_report.json",
) -> dict[str, Any]:
    """Evaluate label alignment via counterfactual cloned rollouts across scenarios."""
    snapshots = collect_diverse_scenario_snapshots(max_per_scenario=max_per_scenario)
    per_scenario: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "states": 0,
            "pos_step1_survival": [],
            "pos_horizon_survival": [],
            "hard_neg_step1_survival": [],
            "hard_neg_horizon_survival": [],
            "pos_distance_gain": [],
            "hard_neg_distance_gain": [],
            "discrepancies": [],
        }
    )

    sample_comparisons: list[dict[str, Any]] = []

    for idx, snap in enumerate(snapshots):
        obs = snap["obs"]
        scen = snap["scenario"]
        mask = compute_action_mask(obs)
        pos_actions, hard_negs = label_contrastive_actions(obs, mask)

        outcomes_by_act: dict[int, dict[str, Any]] = {}
        for act_id in range(C.N_ACTIONS):
            if not mask[act_id]:
                continue
            outcomes_by_act[act_id] = evaluate_counterfactual_action(snap["env"], act_id, horizon=horizon)

        bucket = per_scenario[scen]
        bucket["states"] += 1

        for a in pos_actions:
            if a in outcomes_by_act:
                o = outcomes_by_act[a]
                bucket["pos_step1_survival"].append(float(o["survived_step1"]))
                bucket["pos_horizon_survival"].append(float(o["survived_horizon"]))
                bucket["pos_distance_gain"].append(float(o["distance_gained"]))

        for h in hard_negs:
            if h in outcomes_by_act:
                o = outcomes_by_act[h]
                bucket["hard_neg_step1_survival"].append(float(o["survived_step1"]))
                bucket["hard_neg_horizon_survival"].append(float(o["survived_horizon"]))
                bucket["hard_neg_distance_gain"].append(float(o["distance_gained"]))

        # Check if any hard negative outperformed all positive actions
        if pos_actions and hard_negs:
            best_pos_surv = max(
                (outcomes_by_act[a]["steps_survived"], outcomes_by_act[a]["distance_gained"])
                for a in pos_actions
                if a in outcomes_by_act
            )
            for h in hard_negs:
                if h in outcomes_by_act:
                    h_perf = (outcomes_by_act[h]["steps_survived"], outcomes_by_act[h]["distance_gained"])
                    if h_perf[0] > best_pos_surv[0] + 2:
                        bucket["discrepancies"].append(
                            {
                                "state_idx": idx,
                                "scenario": scen,
                                "pos": [C.Action(a).name for a in pos_actions],
                                "better_hard_neg": C.Action(h).name,
                                "pos_steps": best_pos_surv[0],
                                "hard_neg_steps": h_perf[0],
                            }
                        )

        if len(sample_comparisons) < 12:
            sample_comparisons.append(
                {
                    "scenario": scen,
                    "distance": snap["distance"],
                    "positive_actions": [C.Action(a).name for a in pos_actions],
                    "hard_negatives": [C.Action(a).name for a in hard_negs],
                    "outcomes": {
                        C.Action(k).name: {
                            "step1": v["survived_step1"],
                            "horizon": v["survived_horizon"],
                            "steps": v["steps_survived"],
                            "dist": round(v["distance_gained"], 2),
                        }
                        for k, v in outcomes_by_act.items()
                    },
                }
            )

    summary_scenarios: dict[str, Any] = {}
    all_pos_s1: list[float] = []
    all_pos_hz: list[float] = []
    all_hn_hz: list[float] = []
    total_discrepancies = 0

    for scen, d in sorted(per_scenario.items()):
        pos_s1 = float(np.mean(d["pos_step1_survival"])) if d["pos_step1_survival"] else 0.0
        pos_hz = float(np.mean(d["pos_horizon_survival"])) if d["pos_horizon_survival"] else 0.0
        hn_hz = float(np.mean(d["hard_neg_horizon_survival"])) if d["hard_neg_horizon_survival"] else 0.0
        pos_dist = float(np.mean(d["pos_distance_gain"])) if d["pos_distance_gain"] else 0.0
        hn_dist = float(np.mean(d["hard_neg_distance_gain"])) if d["hard_neg_distance_gain"] else 0.0
        all_pos_s1.extend(d["pos_step1_survival"])
        all_pos_hz.extend(d["pos_horizon_survival"])
        all_hn_hz.extend(d["hard_neg_horizon_survival"])
        total_discrepancies += len(d["discrepancies"])

        summary_scenarios[scen] = {
            "states": d["states"],
            "pos_step1_survival_rate": pos_s1,
            "pos_horizon_survival_rate": pos_hz,
            "hard_neg_horizon_survival_rate": hn_hz,
            "pos_mean_distance_gained": pos_dist,
            "hard_neg_mean_distance_gained": hn_dist,
            "discrepancy_count": len(d["discrepancies"]),
            "discrepancies": d["discrepancies"],
        }

    report = {
        "total_states_evaluated": len(snapshots),
        "horizon_steps": horizon,
        "overall_pos_step1_survival": float(np.mean(all_pos_s1)) if all_pos_s1 else 0.0,
        "overall_pos_horizon_survival": float(np.mean(all_pos_hz)) if all_pos_hz else 0.0,
        "overall_hard_neg_horizon_survival": float(np.mean(all_hn_hz)) if all_hn_hz else 0.0,
        "total_discrepancies": total_discrepancies,
        "scenarios": summary_scenarios,
        "sample_comparisons": sample_comparisons,
    }

    jpath = Path(json_path)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_lines = [
        "# Counterfactual Label Validation Report",
        "",
        f"**States Evaluated:** {report['total_states_evaluated']} across {len(summary_scenarios)} scenario types  ",
        f"**Rollout Horizon:** {horizon} steps (via `copy.deepcopy(TempleRunSimEnv)` + `RuleBasedAgent` continuation)",
        "",
        "## 1. Aggregate Label Alignment",
        "",
        f"- **Positive Action Step-1 Survival:** `{report['overall_pos_step1_survival']*100:.1f}%`",
        f"- **Positive Action {horizon}-Step Horizon Survival:** `{report['overall_pos_horizon_survival']*100:.1f}%`",
        f"- **Hard-Negative {horizon}-Step Horizon Survival:** `{report['overall_hard_neg_horizon_survival']*100:.1f}%`",
        f"- **Discrepancy Count (Hard Neg Survived > Pos by >2 steps):** `{total_discrepancies}`",
        "",
        "## 2. Scenario Breakdown",
        "",
        "| Scenario | States | Pos Step-1 Surv | Pos Horizon Surv | Hard-Neg Horizon Surv | Pos Mean Dist (m) | Hard-Neg Mean Dist (m) | Discrepancies |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scen, info in summary_scenarios.items():
        md_lines.append(
            f"| `{scen}` | {info['states']} | {info['pos_step1_survival_rate']*100:.1f}% | "
            f"{info['pos_horizon_survival_rate']*100:.1f}% | "
            f"{info['hard_neg_horizon_survival_rate']*100:.1f}% | "
            f"{info['pos_mean_distance_gained']:.1f} | "
            f"{info['hard_neg_mean_distance_gained']:.1f} | "
            f"{info['discrepancy_count']} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Documented Methodology & Limitations",
            "",
            "1. **Continuation Policy Dependence:** Multi-step outcomes depend on both the candidate action $a_t$ and the continuation policy (`RuleBasedAgent`) over steps $t+1 \\dots t+H$.",
            "2. **Future Track Divergence Beyond Lookahead:** `copy.deepcopy(env)` clones exact physics state, the generated track window, and the internal RNG stream; however, once diverging actions alter speeds or take different turns past the lookahead buffer, newly generated procedural cells may differ unless evaluated on a frozen replay track.",
            "3. **Simulator Proxy Estimate:** Results reflect `TempleRunSimEnv` physics estimates rather than unquestionable real-device ground truth.",
        ]
    )

    rpath = Path(report_path)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    with open(rpath, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"Counterfactual report saved to {rpath} and {jpath}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run counterfactual validation of contrastive labels.")
    parser.add_argument("--max-per-scenario", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=15)
    args = parser.parse_args()
    rep = run_counterfactual_validation(max_per_scenario=args.max_per_scenario, horizon=args.horizon)
    print(
        f"Summary: {rep['total_states_evaluated']} states | "
        f"Pos Step1: {rep['overall_pos_step1_survival']*100:.1f}% | "
        f"Pos Horizon: {rep['overall_pos_horizon_survival']*100:.1f}% | "
        f"HardNeg Horizon: {rep['overall_hard_neg_horizon_survival']*100:.1f}% | "
        f"Discrepancies: {rep['total_discrepancies']}"
    )


if __name__ == "__main__":
    main()
