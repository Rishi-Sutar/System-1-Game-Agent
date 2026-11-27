"""Real-Time Device Bridge for System 1 Closed-Loop Gameplay.

Interfaces SystemOneAgent with physical Android phone running Temple Run via
Frida TCP socket stream. Handles 67-dim observation ingestion, physical action
masking, low-latency forward inference (<0.5ms), automatic death watchdog,
and structured telemetry recording.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import templerun_rl.constants as C
import torch

from agents.system1_agent import SystemOneAgent
from game.action_controller import compute_action_mask


class DeviceSystemOneBridge:
    """Closed-loop real-time execution controller for Temple Run on Android."""

    def __init__(
        self,
        agent: SystemOneAgent,
        env: Any,
        log_dir: str | Path | None = None,
        max_steps_per_episode: int = 15000,
        allow_approach_turn: bool = True,
    ):
        self.agent = agent
        self.env = env
        self.max_steps_per_episode = max_steps_per_episode
        self.allow_approach_turn = allow_approach_turn

        self.log_dir = Path(log_dir) if log_dir else Path("results/device_runs")
        self.log_dir.mkdir(parents=True, exist_ok=True)

        torch.set_num_threads(1)

    def play_episode(self, episode_idx: int = 0) -> dict[str, Any]:
        """Execute a complete single closed-loop real-time episode on phone."""
        self.agent.reset()
        obs, info = self.env.reset()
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
        t_ep_start = time.perf_counter()

        while steps < self.max_steps_per_episode:
            # 1. Physical action validity mask (prefix 39 features)
            valid_mask = compute_action_mask(obs[:39], allow_approach_turn=self.allow_approach_turn)

            # 2. Sub-millisecond neural forward pass
            t0 = time.perf_counter()
            action = self.agent.predict(obs, info)
            t1 = time.perf_counter()

            lat_ms = (t1 - t0) * 1000.0
            latencies_ms.append(lat_ms)

            act_int = int(action)
            action_counts[C.Action(act_int).name] += 1

            # 3. Step real environment (dispatches action byte to phone)
            next_obs, reward, term, trunc, next_info = self.env.step(act_int)
            total_reward += float(reward)
            steps += 1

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

            if term or trunc or next_info.get("degraded", False):
                terminated = bool(term)
                truncated = bool(trunc)
                break

        ep_duration = time.perf_counter() - t_ep_start
        raw_final = info.get("raw_state", {})
        final_dist = float(raw_final.get("distance", start_dist) or start_dist)
        dist_gained = max(0.0, final_dist - start_dist)
        final_score = int(raw_final.get("score", start_score) or start_score)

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
            "death_type": int(info.get("death_type") or 0) if terminated else 0,
            "latency_mean_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
            "latency_median_ms": float(np.median(latencies_ms)) if latencies_ms else 0.0,
            "latency_p95_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
            "total_reward": total_reward,
            "action_counts": action_counts,
        }

        # Write episode log
        ts = int(time.time())
        ep_file = self.log_dir / f"device_ep_{episode_idx:04d}_{ts}.json"
        with open(ep_file, "w", encoding="utf-8") as f:
            json.dump({"summary": ep_summary, "steps": step_records}, f, indent=2)

        return ep_summary
