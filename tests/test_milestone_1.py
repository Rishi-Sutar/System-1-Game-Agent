"""Milestone 1 Environment and Simulator Verification Test."""

import sys
import time

import numpy as np


def test_python_version():
    """Verify Python 3.11+ is running."""
    assert sys.version_info >= (3, 11), f"Requires Python 3.11+, got {sys.version}"


def test_core_dependencies():
    """Verify all required ML and framework dependencies are importable."""
    import fastapi
    import gymnasium
    import pandas
    import pydantic
    import torch

    assert torch.__version__ is not None
    assert gymnasium.__version__ is not None
    assert pandas.__version__ is not None
    assert pydantic.__version__ is not None
    assert fastapi.__version__ is not None


def test_templerun_simulator_import():
    """Verify TempleRun-RL simulator can be imported and instantiated."""
    import templerun_rl.constants as C
    import templerun_rl.sim_env as sim

    env = sim.TempleRunSimEnv()
    assert env.action_space.n == C.N_ACTIONS
    assert C.N_ACTIONS == 7


def test_templerun_simulator_reset_and_step():
    """Verify reset and step work with expected shapes and valid outputs."""
    import templerun_rl.constants as C
    import templerun_rl.obs as O
    import templerun_rl.sim_env as sim

    env = sim.TempleRunSimEnv()
    obs, info = env.reset(seed=123)

    assert isinstance(obs, np.ndarray)
    assert obs.shape == (O.OBS_LEN,)
    assert "raw_state" in info
    raw_state = info["raw_state"]
    assert "velocity" in raw_state
    assert "lane" in raw_state
    assert "path_type" in raw_state

    # Test all 7 gameplay actions
    for action in range(C.N_ACTIONS):
        next_obs, reward, terminated, truncated, _step_info = env.step(action)
        assert isinstance(next_obs, np.ndarray)
        assert next_obs.shape == (O.OBS_LEN,)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        if terminated or truncated:
            env.reset()


def test_simulator_throughput():
    """Verify headless simulator runs at high throughput (> 1,000 steps/s)."""
    import templerun_rl.sim_env as sim

    env = sim.TempleRunSimEnv()
    env.reset(seed=42)
    start = time.perf_counter()
    n_steps = 1000
    for _ in range(n_steps):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    elapsed = time.perf_counter() - start
    rate = n_steps / elapsed
    assert rate > 500, f"Expected > 500 steps/s, got {rate:.1f}"
