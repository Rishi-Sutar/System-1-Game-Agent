"""Real-Time Device Bridge for System 1 Closed-Loop Gameplay.

Interfaces SystemOneAgent with physical Android phone running Temple Run via
Frida TCP socket stream. Handles 67-dim observation ingestion, physical action
masking, low-latency forward inference (<0.5ms), automatic death watchdog,
and structured telemetry recording.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import templerun_rl.constants as C
import torch

from agents.system1_agent import SystemOneAgent
from game.action_controller import compute_action_mask
from models.inference import SystemOneInferenceEngine
from models.residual_rl import ModularResidualActorCritic
from training.model_promoter import MultiIterationPromotionGate
from training.online_rl import SelectiveOnlineRLTrainer


def detect_foreground_ad_activity(serial: str | None = None, timeout_s: float = 2.0) -> str | None:
    """Read-only ADB check to detect if an AdActivity or external overlay owns the foreground."""
    cmd = ["adb"]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(["shell", "dumpsys", "window"])
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            return None
        for line in proc.stdout.splitlines():
            if ("mCurrentFocus" in line or "mFocusedApp" in line) and (
                "AdActivity" in line
                or ("com.imangi.templerun" not in line and "Window{" in line and "NotificationShade" not in line)
            ):
                return line.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return None


class DeviceSystemOneBridge:
    """Closed-loop real-time execution controller for Temple Run on Android."""

    def __init__(
        self,
        agent: SystemOneAgent,
        env: Any,
        log_dir: str | Path | None = None,
        max_steps_per_episode: int = 15000,
        allow_approach_turn: bool = True,
        trainer: SelectiveOnlineRLTrainer | None = None,
        promoter: MultiIterationPromotionGate | None = None,
        eval_interval: int = 25,
        eval_seeds: list[int] | None = None,
        auto_restart: bool = True,
        max_recovery_wait_s: float = 120.0,
        recovery_poll_s: float = 0.5,
        enable_adb_ad_check: bool = False,
        adb_serial: str | None = None,
    ):
        self.agent = agent
        self.env = env
        self.max_steps_per_episode = max_steps_per_episode
        self.allow_approach_turn = allow_approach_turn
        self.trainer = trainer
        self.promoter = promoter
        self.eval_interval = eval_interval
        self.eval_seeds = eval_seeds or list(range(85000, 85030))
        self.auto_restart = bool(auto_restart)
        self.max_recovery_wait_s = float(max_recovery_wait_s)
        self.recovery_poll_s = float(recovery_poll_s)
        self.enable_adb_ad_check = bool(enable_adb_ad_check)
        self.adb_serial = adb_serial

        self.log_dir = Path(log_dir) if log_dir else Path("results/device_runs")
        self.log_dir.mkdir(parents=True, exist_ok=True)

        try:
            torch.set_num_threads(1)
        except RuntimeError:
            pass

        self._challenger_engine: SystemOneInferenceEngine | None = None
        if self.trainer is not None:
            self.trainer.model.eval()
            self._challenger_engine = SystemOneInferenceEngine(
                self.trainer.model, cache_action_embeddings=True
            )

    def _ensure_challenger_engine(self) -> SystemOneInferenceEngine:
        assert self.trainer is not None
        self.trainer.model.eval()
        if self._challenger_engine is None or self._challenger_engine.model is not self.trainer.model:
            self._challenger_engine = SystemOneInferenceEngine(
                self.trainer.model, cache_action_embeddings=True
            )
        return self._challenger_engine

    def _wait_for_recovery(
        self, initial_info: dict[str, Any]
    ) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        """Wait cleanly without stepping when reset() returns degraded=True (ads / Save-Me / popups)."""
        if self.trainer is not None:
            self.trainer.reset_buffer()

        raw0 = initial_info.get("raw_state", {})
        print(
            "[DeviceBridge] Waiting on ad / Save-Me / menu popup recovery... "
            f"(at_main_menu={raw0.get('at_main_menu')}, at_game_over={raw0.get('at_game_over')}, "
            f"update_ticks={raw0.get('update_ticks')})"
        )

        deadline = time.monotonic() + self.max_recovery_wait_s
        last_log = time.monotonic()
        cur_info = initial_info

        while time.monotonic() < deadline:
            if hasattr(self.env, "probe_recovery"):
                recovered, rec_obs, rec_info = self.env.probe_recovery(
                    send_reset=self.auto_restart,
                    wait_slice=self.recovery_poll_s,
                )
                if recovered and rec_obs is not None:
                    print("[DeviceBridge] Phone recovered cleanly; starting episode.")
                    return True, rec_obs, rec_info
                cur_info = rec_info
            else:
                sleep_s = min(self.recovery_poll_s, max(0.01, deadline - time.monotonic()))
                time.sleep(sleep_s)
                rec_obs, rec_info = self.env.reset()
                if not rec_info.get("degraded", False):
                    print("[DeviceBridge] Phone recovered cleanly; starting episode.")
                    return True, rec_obs, rec_info
                cur_info = rec_info

            now = time.monotonic()
            if now - last_log >= 10.0:
                last_log = now
                ad_info = (
                    detect_foreground_ad_activity(self.adb_serial)
                    if self.enable_adb_ad_check
                    else None
                )
                extra = f" | foreground={ad_info}" if ad_info else ""
                print(
                    f"[DeviceBridge] Still waiting on ad / Save-Me / menu popup recovery... "
                    f"({max(0.0, deadline - now):.0f}s left){extra}"
                )

        print("[DeviceBridge] Recovery timed out; skipping degraded episode without polluting RL buffer.")
        return False, None, cur_info

    def play_episode(self, episode_idx: int = 0) -> dict[str, Any]:
        """Execute a complete single closed-loop real-time episode on phone."""
        self.agent.reset()
        obs, info = self.env.reset()

        if info.get("degraded", False):
            recovered, rec_obs, rec_info = self._wait_for_recovery(info)
            if not recovered or rec_obs is None:
                if self.trainer is not None:
                    self.trainer.reset_buffer()
                return {
                    "episode_idx": episode_idx,
                    "start_distance": 0.0,
                    "final_distance": 0.0,
                    "distance_gained": 0.0,
                    "start_score": 0,
                    "final_score": 0,
                    "score_gained": 0,
                    "steps": 0,
                    "duration_s": 0.0,
                    "terminated": False,
                    "truncated": False,
                    "death_type": 0,
                    "degraded": True,
                    "degraded_skipped": True,
                    "latency_mean_ms": 0.0,
                    "latency_median_ms": 0.0,
                    "latency_p95_ms": 0.0,
                    "total_reward": 0.0,
                    "action_counts": {C.Action(i).name: 0 for i in range(C.N_ACTIONS)},
                }
            obs, info = rec_obs, rec_info
            self.agent.reset()

        raw_init = info.get("raw_state", {})
        start_dist = float(raw_init.get("distance", 0.0) or 0.0)
        start_score = int(raw_init.get("score", 0) or 0)

        step_records: list[dict[str, Any]] = []
        action_counts = {C.Action(i).name: 0 for i in range(C.N_ACTIONS)}
        latencies_ms: list[float] = []

        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False
        mid_degraded = False
        t_ep_start = time.perf_counter()

        while steps < self.max_steps_per_episode:
            # 1. Physical action validity mask (prefix 39 features)
            valid_mask = compute_action_mask(obs[:39], allow_approach_turn=self.allow_approach_turn)

            # 2. Sub-millisecond neural forward pass
            if self.trainer is not None:
                engine = self._ensure_challenger_engine()
                needs_history = obs.shape[0] != self.trainer.model.state_dim
                if not needs_history:
                    model_obs = np.asarray(obs, dtype=np.float32)
                else:
                    _, model_obs = self.agent._prepare_obs(obs, copy=True)

                t0 = time.perf_counter()
                decision = engine.predict(model_obs, action_mask=valid_mask, deterministic=False)
                t1 = time.perf_counter()

                act_int = int(decision.action)
                if needs_history and self.agent.action_history_len > 0:
                    self.agent._action_history.append(act_int)
                    if len(self.agent._action_history) > self.agent.action_history_len:
                        self.agent._action_history = self.agent._action_history[-self.agent.action_history_len :]
                logp_step = float(np.log(max(float(decision.probabilities[act_int]), 1e-12)))
                with torch.inference_mode():
                    s_t = torch.from_numpy(model_obs).unsqueeze(0).float().to(self.trainer.device)
                    val_step = float(self.trainer.model.get_value(s_t).item())
            else:
                t0 = time.perf_counter()
                action = self.agent.predict(obs, info)
                t1 = time.perf_counter()
                act_int = int(action)

            lat_ms = (t1 - t0) * 1000.0
            latencies_ms.append(lat_ms)
            action_counts[C.Action(act_int).name] += 1

            # 3. Step real environment (dispatches action byte to phone)
            next_obs, reward, term, trunc, next_info = self.env.step(act_int)
            if next_info.get("degraded", False):
                mid_degraded = True
                terminated = bool(term)
                truncated = bool(trunc)
                if self.trainer is not None:
                    self.trainer.reset_buffer()
                break

            total_reward += float(reward)
            steps += 1

            if self.trainer is not None:
                self.trainer.add_step(
                    obs=model_obs,
                    action=act_int,
                    raw_reward=float(reward),
                    terminated=bool(term),
                    truncated=bool(trunc),
                    action_mask=valid_mask,
                    value=val_step,
                    log_prob=logp_step,
                    info=next_info,
                )

            raw = next_info.get("raw_state", {})
            step_record = {
                "step": steps,
                "action": act_int,
                "action_name": C.Action(act_int).name,
                "valid_mask": valid_mask.tolist(),
                "reward": float(reward),
                "distance": float(raw.get("distance", 0.0) or 0.0),
                "velocity": float(raw.get("velocity", 0.0) or 0.0),
                "score": int(raw.get("score", 0) or 0),
                "is_dead": bool(raw.get("is_dead", False)),
                "is_game_over": bool(raw.get("is_game_over", False)),
                "latency_ms": lat_ms,
            }
            step_records.append(step_record)

            obs = next_obs
            info = next_info

            if term or trunc:
                terminated = bool(term)
                truncated = bool(trunc)
                break

        ep_duration = time.perf_counter() - t_ep_start
        raw_final = info.get("raw_state", {})
        final_dist = float(raw_final.get("distance", start_dist) or start_dist)
        dist_gained = max(0.0, final_dist - start_dist)
        final_score = int(raw_final.get("score", start_score) or start_score)
        raw_death_type = info.get("death_type") or raw_final.get("death_type") or 0

        ep_summary: dict[str, Any] = {
            "episode_idx": episode_idx,
            "start_distance": start_dist,
            "final_distance": final_dist,
            "distance_gained": dist_gained,
            "start_score": start_score,
            "final_score": final_score,
            "score_gained": max(0, final_score - start_score),
            "steps": steps,
            "duration_s": ep_duration,
            "terminated": terminated,
            "truncated": truncated,
            "degraded": mid_degraded,
            "death_type": int(raw_death_type) if terminated else 0,
            "latency_mean_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
            "latency_median_ms": float(np.median(latencies_ms)) if latencies_ms else 0.0,
            "latency_p95_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
            "total_reward": total_reward,
            "action_counts": action_counts,
        }

        # Post-episode online RL updates during respawn delay
        if self.trainer is not None:
            if mid_degraded:
                self.trainer.reset_buffer()
                ep_summary["rl_update"] = {
                    "status": "skipped",
                    "reason": "degraded_mid_episode",
                    "samples": 0,
                }
            else:
                t_up0 = time.perf_counter()
                update_res = self.trainer.update()
                t_up1 = time.perf_counter()
                ep_summary["rl_update"] = update_res
                ep_summary["rl_update_time_s"] = t_up1 - t_up0
                if update_res.get("status") == "updated":
                    allowed = [k for k, v in update_res.get("allowed_updates", {}).items() if v and k != "critic"]
                    tag = " [Warmup]" if update_res.get("critic_warmup") else ""
                    print(f"[Online RL]{tag} Updated branches: {allowed} (Loss: {update_res.get('mean_loss', 0):.4f})")

        # Multi-Iteration Promotion Check
        if (
            self.promoter is not None
            and self.trainer is not None
            and episode_idx > 0
            and episode_idx % self.eval_interval == 0
        ):
            print(f"\n[Online RL] Running Promotion Gate Evaluation (Episode {episode_idx})...")
            promoted, gate_res = self.promoter.step_promotion_gate(
                challenger=self.trainer.model,
                eval_seeds=self.eval_seeds,
                model_config=getattr(self.agent, "spec", {}),
            )
            ep_summary["promotion_eval"] = {
                "promoted": promoted,
                "consecutive_wins": self.promoter.consecutive_wins,
                "median_delta_dist": gate_res.median_delta_dist,
                "win_rate": gate_res.challenger_win_rate,
            }
            if promoted:
                print("[Online RL] New Champion Promoted! Reloading Agent & Challenger...")
                self.agent = SystemOneAgent(
                    checkpoint_path=self.promoter.champion_path,
                    allow_approach_turn=self.allow_approach_turn,
                )
                new_challenger, _ = ModularResidualActorCritic.from_champion_checkpoint(
                    champion_path=self.promoter.champion_path,
                    device=self.trainer.device,
                    freeze_base=True,
                )
                self.trainer.reset_model(new_challenger)
                self._challenger_engine = SystemOneInferenceEngine(
                    self.trainer.model, cache_action_embeddings=True
                )

        # Write episode log AFTER RL update & promotion evaluation so telemetry is complete
        ts = int(time.time())
        ep_file = self.log_dir / f"device_ep_{episode_idx:04d}_{ts}.json"
        with open(ep_file, "w", encoding="utf-8") as f:
            json.dump({"summary": ep_summary, "steps": step_records}, f, indent=2)

        return ep_summary
