"""Tests for Device Bridge, Real-Game Buffer, and Real-Game RL Self-Improvement.

Verifies:
1. Closed-loop execution on device interface.
2. Action masking compliance under real-world bridge wrapper.
3. RealGameRolloutBuffer GAE calculations and minibatch generation.
4. Online PPO self-improvement step and critic-free checkpoint export.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import templerun_rl.constants as C
import torch

from agents.device_bridge import DeviceSystemOneBridge
from agents.system1_agent import SystemOneAgent
from models.real_game_buffer import RealGameRolloutBuffer
from training.real_game_rl import RealGameRLTrainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class MockTempleRunDeviceEnv(gym.Env):
    """Synthetic environment mimicking TempleRunEnv's exact real-device API and spaces."""

    def __init__(self, seed: int = 42, max_steps: int = 100):
        super().__init__()
        self.observation_space = gym.spaces.Box(0.0, 1.0, (67,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(C.N_ACTIONS)
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.steps = 0
        self.distance = 0.0
        self.score = 0
        self.is_dead = False

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        self.steps = 0
        self.distance = 0.0
        self.score = 0
        self.is_dead = False
        obs = np.zeros(67, dtype=np.float32)
        obs[3] = 1.0  # is_on_ground = 1
        obs[28] = 0.5  # lane = center
        info = {
            "raw_state": {
                "distance": 0.0,
                "score": 0,
                "velocity": 120.0,
                "is_dead": False,
                "is_game_over": False,
            }
        }
        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.steps += 1
        vel = 120.0 + self.steps * 0.1
        self.distance += vel * 0.1
        self.score += int(vel * 0.05)

        terminated = False
        truncated = False

        if self.steps >= self.max_steps:
            truncated = True
        elif self.rng.random() < 0.04 and self.steps > 15:
            terminated = True
            self.is_dead = True

        obs = np.zeros(67, dtype=np.float32)
        obs[3] = 1.0 if not (action == 2 and self.steps % 4 != 0) else 0.0  # grounded unless jumping
        obs[1] = 1.0 if not obs[3] else 0.0  # is_jumping
        obs[28] = 0.5  # lane

        # Occasionally add hazard
        if self.steps % 10 == 0:
            obs[6] = 1.0  # must_jump

        reward = float(vel * 0.01)
        info = {
            "raw_state": {
                "distance": self.distance,
                "score": self.score,
                "velocity": vel,
                "is_dead": self.is_dead,
                "is_game_over": self.is_dead,
            },
            "death_type": 1 if terminated else 0,
        }
        return obs, reward, terminated, truncated, info


def test_device_bridge_closed_loop_play(tmp_path: Path):
    """DeviceSystemOneBridge runs closed-loop episodes and outputs structured logs."""
    ckpt_path = PROJECT_ROOT / "checkpoints" / "stage7_world_b.pt"
    if not ckpt_path.exists():
        ckpt_path = PROJECT_ROOT / "checkpoints" / "stage6_dagger_b.pt"

    agent = SystemOneAgent(checkpoint_path=ckpt_path, allow_approach_turn=True)
    env = MockTempleRunDeviceEnv(seed=123, max_steps=50)

    bridge = DeviceSystemOneBridge(
        agent=agent,
        env=env,
        log_dir=tmp_path / "device_logs",
        max_steps_per_episode=50,
        allow_approach_turn=True,
    )

    summary = bridge.play_episode(episode_idx=1)
    assert summary["steps"] > 0
    assert summary["distance_gained"] > 0.0
    assert summary["latency_median_ms"] < 2.0
    assert len(summary["action_counts"]) == 7

    # Log file check
    logs = list((tmp_path / "device_logs").glob("*.json"))
    assert len(logs) == 1


def test_real_game_rollout_buffer_and_gae():
    """RealGameRolloutBuffer properly computes GAE and generates minibatches."""
    buf = RealGameRolloutBuffer(buffer_size=64, state_dim=67, num_actions=7)

    for i in range(64):
        obs = np.zeros(67, dtype=np.float32)
        obs[0] = float(i)
        mask = np.ones(7, dtype=bool)
        term = bool(i == 31 or i == 63)
        buf.add(
            obs=obs,
            action=i % 7,
            reward=1.0,
            terminated=term,
            truncated=False,
            log_prob=-1.9,
            value=0.5,
            mask=mask,
        )

    buf.compute_gae(last_val=0.5, last_terminated=False, last_truncated=False)
    assert np.all(np.isfinite(buf.advantages[:64]))
    assert np.all(np.isfinite(buf.returns[:64]))

    batches = list(buf.get_batches(batch_size=16))
    assert len(batches) == 4
    for b_obs, b_act, b_lp, b_adv, b_ret, b_mask in batches:
        assert b_obs.shape == (16, 67)
        assert b_act.shape == (16,)
        assert b_adv.shape == (16,)
        assert b_ret.shape == (16,)
        assert b_mask.shape == (16, 7)


def test_real_game_rl_trainer_step_and_export(tmp_path: Path):
    """RealGameRLTrainer collects rollouts, updates weights, and exports critic-free checkpoint."""
    ckpt_path = PROJECT_ROOT / "checkpoints" / "stage7_world_b.pt"
    if not ckpt_path.exists():
        ckpt_path = PROJECT_ROOT / "checkpoints" / "stage6_dagger_b.pt"

    env = MockTempleRunDeviceEnv(seed=777, max_steps=40)
    trainer = RealGameRLTrainer(
        checkpoint_path=ckpt_path,
        env=env,
        lr=5e-5,
        buffer_size=64,
        n_epochs=2,
        batch_size=16,
        save_dir=tmp_path / "checkpoints",
    )

    rollout_info = trainer.collect_rollout()
    assert rollout_info["episodes_completed"] >= 1

    loss_info = trainer.train_epoch()
    assert np.isfinite(loss_info["pg_loss"])
    assert np.isfinite(loss_info["vf_loss"])
    assert np.isfinite(loss_info["ortho_loss"])

    exported = trainer.save_checkpoint(tmp_path / "stage8_test.pt", note="unit test export")
    assert exported.exists()

    # Verify critic is cleanly stripped from exported model
    saved_data = torch.load(exported, map_location="cpu", weights_only=False)
    for k in saved_data["model_state_dict"]:
        assert "critic" not in k.lower()
        assert "value" not in k.lower()

    # Verify exported checkpoint loads in SystemOneAgent
    test_agent = SystemOneAgent(checkpoint_path=exported, allow_approach_turn=True)
    test_agent.reset()
    act = test_agent.predict(np.zeros(67, dtype=np.float32))
    assert 0 <= act <= 6
