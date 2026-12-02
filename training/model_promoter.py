"""Multi-Iteration Model Promotion Gate.

Implements automated Champion-vs-Challenger benchmarking. Automatically replaces
the active champion checkpoint ONLY when the new challenger model demonstrates
sustained superior performance across multiple consecutive evaluation cycles (K=3).
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import templerun_rl.constants as C
import templerun_rl.sim_env as sim
import torch

from agents.system1_agent import SystemOneAgent, infer_checkpoint_spec
from data.long_run_generator import load_world_b_config
from game.action_controller import compute_action_mask
from models.inference import SystemOneInferenceEngine
from models.residual_rl import ModularResidualActorCritic


@dataclass
class EvaluationCycleResult:
    """Summary of a single paired evaluation cycle."""
    cycle_idx: int
    n_seeds: int
    champion_median_dist: float
    challenger_median_dist: float
    median_delta_dist: float
    challenger_win_rate: float
    champion_narrow_survival: float
    challenger_narrow_survival: float
    challenger_invalid_rate: float
    challenger_latency_ms: float
    passed_cycle: bool
    rejection_reasons: list[str]


class MultiIterationPromotionGate:
    """Tracks candidate performance across multiple iterations and promotes when sustained."""

    def __init__(
        self,
        champion_path: str | Path,
        archive_dir: str | Path | None = None,
        promotions_log_path: str | Path | None = None,
        required_streak: int = 3,
        eval_max_steps: int = 2500,
        allow_approach_turn: bool = True,
    ):
        self.champion_path = Path(champion_path)
        self.archive_dir = Path(archive_dir) if archive_dir else Path("checkpoints/archive")
        self.archive_dir.mkdir(parents=True, exist_ok=True)

        self.promotions_log_path = (
            Path(promotions_log_path) if promotions_log_path else Path("results/promotions/promotion_log.json")
        )
        self.promotions_log_path.parent.mkdir(parents=True, exist_ok=True)

        self.required_streak = required_streak
        self.eval_max_steps = eval_max_steps
        self.allow_approach_turn = allow_approach_turn

        self.consecutive_wins: int = 0
        self.current_generation: int = 1
        self.cycle_counter: int = 0
        self.history: list[dict[str, Any]] = []

    def run_paired_episode(
        self,
        env: sim.TempleRunSimEnv,
        agent: Any,
        seed: int,
    ) -> dict[str, Any]:
        """Execute one complete evaluation episode for an agent."""
        if hasattr(agent, "reset"):
            agent.reset()

        obs, info = env.reset(seed=seed)
        steps = 0
        latencies = []
        invalid_moves = 0
        narrow_encounters = 0
        narrow_deaths = 0

        terminated = False
        truncated = False

        while steps < self.eval_max_steps:
            valid_mask = compute_action_mask(obs[:39], allow_approach_turn=self.allow_approach_turn)

            t0 = time.perf_counter()
            if isinstance(agent, SystemOneInferenceEngine):
                decision = agent.predict(obs, action_mask=valid_mask, deterministic=True)
                act = int(decision.action)
            elif isinstance(agent, ModularResidualActorCritic):
                with torch.inference_mode():
                    s_t = torch.from_numpy(obs).unsqueeze(0).float()
                    m_t = torch.from_numpy(valid_mask).unsqueeze(0).bool()
                    out, _ = agent(s_t, action_mask=m_t)
                    act = int(torch.argmax(out["masked_logits"], dim=-1).item())
            elif hasattr(agent, "predict"):
                act = int(agent.predict(obs, info))
            else:
                act = int(agent(obs))
            latencies.append((time.perf_counter() - t0) * 1000.0)

            # Check validity
            if not valid_mask[act]:
                invalid_moves += 1

            # Track narrow ridge encounters
            narrow_norm = float(obs[29])
            is_ridge = (0.10 <= narrow_norm <= 0.90) and (abs(narrow_norm - 0.5) > 0.05)
            if is_ridge:
                narrow_encounters += 1

            next_obs, _rew, term, trunc, next_info = env.step(act)
            steps += 1

            if term and not trunc and is_ridge:
                narrow_deaths += 1

            obs = next_obs
            info = next_info
            if term or trunc:
                terminated = bool(term)
                truncated = bool(trunc)
                break

        raw_state = info.get("raw_state", {})
        final_dist = float(raw_state.get("distance", 0.0) or 0.0)

        narrow_survival = (
            1.0 - (narrow_deaths / max(1, narrow_encounters)) if narrow_encounters > 0 else 1.0
        )

        return {
            "distance": final_dist,
            "steps": steps,
            "invalid_rate": invalid_moves / max(1, steps),
            "median_latency_ms": float(np.median(latencies)) if latencies else 0.0,
            "narrow_survival": float(narrow_survival),
            "narrow_encounters": narrow_encounters,
            "terminated": terminated,
            "truncated": truncated,
        }

    def evaluate_cycle(
        self,
        challenger: ModularResidualActorCritic,
        eval_seeds: list[int],
        sim_config: dict[str, Any] | None = None,
    ) -> EvaluationCycleResult:
        """Run a paired benchmark across eval_seeds and evaluate single-cycle win criteria."""
        self.cycle_counter += 1
        try:
            torch.set_num_threads(1)
        except RuntimeError:
            pass

        champion_agent = SystemOneAgent(
            checkpoint_path=self.champion_path,
            allow_approach_turn=self.allow_approach_turn,
        )
        spec = dict(getattr(champion_agent, "spec", {}))
        state_dim = int(getattr(challenger, "state_dim", spec.get("state_dim", 67)))
        action_history_len = int(spec.get("action_history_len", 4 if state_dim >= 67 else 0))
        if action_history_len == 0 and state_dim > 39 and (state_dim - 39) % C.N_ACTIONS == 0:
            action_history_len = (state_dim - 39) // C.N_ACTIONS
        frame_stack = int(spec.get("frame_stack", 1))

        if sim_config is None and state_dim >= 67:
            sim_config = load_world_b_config()

        env = sim.TempleRunSimEnv(
            config=sim_config,
            max_episode_steps=self.eval_max_steps,
            action_history_len=action_history_len,
            frame_stack=frame_stack,
        )

        challenger.eval()
        challenger_engine = SystemOneInferenceEngine(challenger, cache_action_embeddings=True)

        champ_dists: list[float] = []
        chall_dists: list[float] = []
        champ_narrows: list[float] = []
        chall_narrows: list[float] = []
        chall_invalids: list[float] = []
        chall_latencies: list[float] = []

        for seed in eval_seeds:
            champ_res = self.run_paired_episode(env, champion_agent, seed)
            chall_res = self.run_paired_episode(env, challenger_engine, seed)

            champ_dists.append(champ_res["distance"])
            chall_dists.append(chall_res["distance"])
            champ_narrows.append(champ_res["narrow_survival"])
            chall_narrows.append(chall_res["narrow_survival"])
            chall_invalids.append(chall_res["invalid_rate"])
            chall_latencies.append(chall_res["median_latency_ms"])

        med_champ = float(np.median(champ_dists))
        med_chall = float(np.median(chall_dists))
        med_delta = med_chall - med_champ

        win_count = sum(1 for c, m in zip(chall_dists, champ_dists, strict=True) if c > m)
        win_rate = float(win_count / max(1, len(eval_seeds)))

        mean_champ_narrow = float(np.mean(champ_narrows))
        mean_chall_narrow = float(np.mean(chall_narrows))
        max_invalid_rate = float(np.max(chall_invalids))
        med_latency = float(np.median(chall_latencies))

        rejections = []
        if med_delta <= 0:
            rejections.append(f"Median distance gain <= 0 ({med_delta:+.1f} m)")
        if win_rate < 0.50:
            rejections.append(f"Win rate < 50% ({win_rate * 100:.1f}%)")
        if mean_chall_narrow < mean_champ_narrow - 0.05:
            rejections.append(f"Narrow survival regressed ({mean_chall_narrow:.2f} vs {mean_champ_narrow:.2f})")
        if max_invalid_rate > 0.00:
            rejections.append(f"Invalid moves detected ({max_invalid_rate * 100:.2f}%)")
        if med_latency > 0.45:
            rejections.append(f"Inference latency exceeded 0.45 ms ({med_latency:.2f} ms)")

        passed = len(rejections) == 0

        res = EvaluationCycleResult(
            cycle_idx=self.cycle_counter,
            n_seeds=len(eval_seeds),
            champion_median_dist=med_champ,
            challenger_median_dist=med_chall,
            median_delta_dist=med_delta,
            challenger_win_rate=win_rate,
            champion_narrow_survival=mean_champ_narrow,
            challenger_narrow_survival=mean_chall_narrow,
            challenger_invalid_rate=max_invalid_rate,
            challenger_latency_ms=med_latency,
            passed_cycle=passed,
            rejection_reasons=rejections,
        )
        return res

    def step_promotion_gate(
        self,
        challenger: ModularResidualActorCritic,
        eval_seeds: list[int],
        sim_config: dict[str, Any] | None = None,
        model_config: dict[str, Any] | None = None,
    ) -> tuple[bool, EvaluationCycleResult]:
        """Evaluate cycle and trigger automated model replacement if sustained streak is met."""
        res = self.evaluate_cycle(challenger, eval_seeds, sim_config)
        self.history.append(asdict(res))

        if res.passed_cycle:
            self.consecutive_wins += 1
            print(
                f"\n[Promotion Gate] Challenger WON Cycle #{res.cycle_idx}! "
                f"Streak: {self.consecutive_wins}/{self.required_streak} "
                f"(ΔMed: {res.median_delta_dist:+.1f} m, WinRate: {res.challenger_win_rate * 100:.1f}%)"
            )
        else:
            if self.consecutive_wins > 0:
                print(f"\n[Promotion Gate] Challenger lost cycle #{res.cycle_idx}. Streak reset to 0. Reasons: {res.rejection_reasons}")
            self.consecutive_wins = 0

        # Check if sustained multi-iteration requirement is met
        if self.consecutive_wins >= self.required_streak:
            self._execute_replacement(challenger, model_config or {})
            self.consecutive_wins = 0
            self.current_generation += 1
            return True, res

        return False, res

    def _execute_replacement(
        self,
        challenger: ModularResidualActorCritic,
        model_config: dict[str, Any],
    ) -> None:
        """Archive old champion and promote challenger to active checkpoint."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_name = f"champion_gen{self.current_generation}_{timestamp}.pt"
        archive_dest = self.archive_dir / archive_name

        # 1. Archive current champion
        if self.champion_path.exists():
            shutil.copy2(self.champion_path, archive_dest)
            print(f"\n[Archive] Existing Champion archived to: {archive_dest}")

        # 2. Overwrite champion checkpoint with promoted model
        cfg = dict(model_config)
        if not cfg and self.champion_path.exists():
            try:
                old_ckpt = torch.load(str(self.champion_path), map_location="cpu", weights_only=False)
                cfg = infer_checkpoint_spec(old_ckpt)
            except (OSError, RuntimeError, ValueError, KeyError):
                cfg = {}
        cfg.setdefault("allow_approach_turn", self.allow_approach_turn)
        cfg["generation"] = self.current_generation + 1
        cfg["promoted_at"] = timestamp
        challenger.save_inference_checkpoint(self.champion_path, model_config=cfg)

        print(
            f"=================================================================\n"
            f"★ ★ ★ MODEL PROMOTION CELEBRATION — GENERATION {self.current_generation + 1} ★ ★ ★\n"
            f"The challenger has sustained {self.required_streak} consecutive winning cycles!\n"
            f"Promoted to active checkpoint: {self.champion_path}\n"
            f"=================================================================\n"
        )

        # 3. Append to persistent promotion log
        log_entry = {
            "timestamp": timestamp,
            "new_generation": self.current_generation + 1,
            "archived_model": str(archive_dest),
            "promoted_checkpoint": str(self.champion_path),
            "cycles_to_promote": self.cycle_counter,
            "required_streak": self.required_streak,
        }
        existing_logs = []
        if self.promotions_log_path.exists():
            try:
                existing_logs = json.loads(self.promotions_log_path.read_text())
            except (OSError, json.JSONDecodeError):
                existing_logs = []
        existing_logs.append(log_entry)
        self.promotions_log_path.write_text(json.dumps(existing_logs, indent=2))
