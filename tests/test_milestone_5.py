"""Unit tests for Milestone 5: Closed-Loop Agent, Benchmarks, and Failure Mining."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import pytest
import templerun_rl.sim_env as sim

from agents.system1_agent import SystemOneAgent
from data.failure_miner import FailureMiner
from scripts.benchmark_agents import run_agent_episode


@pytest.fixture
def agent() -> SystemOneAgent:
    """Fixture providing loaded SystemOneAgent."""
    ckpt = Path("checkpoints/stage2_hard_neg.pt")
    if not ckpt.exists():
        ckpt = Path("checkpoints/stage1_best.pt")
    return SystemOneAgent(checkpoint_path=ckpt)


def test_system1_agent_initialization(agent: SystemOneAgent):
    """Verify that agent initializes model, engine, and telemetry."""
    assert agent.model is not None
    assert agent.engine is not None
    assert agent.deterministic is True
    agent.reset()
    assert agent.step_count == 0
    assert len(agent.episode_latencies_ms) == 0


def test_system1_agent_predict_and_telemetry(agent: SystemOneAgent):
    """Test single step prediction and telemetry formatting."""
    agent.reset()
    sample_obs = np.random.randn(39).astype(np.float32)
    sample_obs[3] = 1.0  # Grounded
    sample_obs[28] = 0.5  # Mid-lane

    action = agent.predict(sample_obs)
    assert isinstance(action, int)
    assert 0 <= action <= 6

    telemetry = agent.get_telemetry()
    assert "action" in telemetry
    assert "action_name" in telemetry
    assert "probabilities" in telemetry
    assert "latency_ms" in telemetry
    assert len(telemetry["probabilities"]) == 7
    assert abs(sum(telemetry["probabilities"]) - 1.0) < 1e-4
    assert telemetry["latency_ms"] > 0.0


def test_system1_agent_closed_loop_rollout(agent: SystemOneAgent):
    """Verify closed-loop step execution inside TempleRunSimEnv."""
    env = sim.TempleRunSimEnv()
    obs, info = env.reset(seed=42)
    agent.reset()

    n_steps = 30
    for _ in range(n_steps):
        act = agent.predict(obs, info)
        next_obs, _reward, term, trunc, next_info = env.step(act)
        obs = next_obs
        info = next_info
        if term or trunc:
            break

    tel = agent.get_telemetry()
    assert tel["step"] > 0
    assert tel["mean_latency_ms"] > 0.0
    raw_st = info.get("raw_state", {})
    assert float(raw_st.get("distance", 0.0)) > 0.0


def test_benchmark_single_episode(agent: SystemOneAgent):
    """Verify benchmark episode runner produces correct metrics schema."""
    env = sim.TempleRunSimEnv()
    res = run_agent_episode(env=env, agent=agent, seed=123, max_steps=50)

    assert "steps" in res
    assert "distance" in res
    assert "reward" in res
    assert "stumbles" in res
    assert "mean_latency_ms" in res
    assert res["steps"] > 0
    assert res["distance"] > 0.0


def test_failure_miner_structure(agent: SystemOneAgent):
    """Verify failure miner executes rollouts and handles failure recording."""
    miner = FailureMiner(agent=agent, window_size=3)
    df = miner.mine_episodes(num_episodes=2, base_seed=999, max_steps_per_episode=20)
    # df can be empty if agent survives all 20 steps without falling, or contains failure records
    assert hasattr(df, "columns")
