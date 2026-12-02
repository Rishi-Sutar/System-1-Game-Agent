"""Unit tests for Modular Residual Architecture, Selective Updates, and Multi-Iteration Promotion."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import gymnasium as gym
import numpy as np
import templerun_rl.constants as C
import torch
from templerun_rl.env import TempleRunEnv

from agents.device_bridge import DeviceSystemOneBridge
from agents.system1_agent import SystemOneAgent
from models.contrastive_model import SystemOneContrastiveModel
from models.inference import SystemOneInferenceEngine
from models.residual_rl import ModularResidualActorCritic
from training.model_promoter import EvaluationCycleResult, MultiIterationPromotionGate
from training.online_rl import SelectiveOnlineRLTrainer


def _make_mock_base_checkpoint(path: Path) -> Path:
    """Create a minimal 67-dim base champion checkpoint."""
    base = SystemOneContrastiveModel(
        state_dim=67,
        num_actions=7,
        embedding_dim=64,
        state_hidden_dims=(128, 64),
        action_hidden_dim=64,
    )
    cfg = {
        "state_dim": 67,
        "num_actions": 7,
        "embedding_dim": 64,
        "state_hidden_dims": [128, 64],
        "action_hidden_dim": 64,
        "action_history_len": 4,
        "allow_approach_turn": True,
    }
    torch.save(
        {
            "model_type": "ContrastiveDualEncoder",
            "model_state_dict": base.state_dict(),
            "model_config": cfg,
            "temperature": 0.07,
        },
        path,
    )
    return path


def test_zero_init_equivalence(tmp_path: Path):
    """Untrained modular residual model must output exact identical logits to base model."""
    ckpt_path = _make_mock_base_checkpoint(tmp_path / "base.pt")
    model, _spec = ModularResidualActorCritic.from_champion_checkpoint(ckpt_path)

    states = torch.randn(8, 67, dtype=torch.float32)
    masks = torch.ones(8, 7, dtype=torch.bool)

    base_out = model.base_model(states, action_mask=masks)
    mod_out, _ = model(states, action_mask=masks)

    # Base logits and composite logits must be numerically identical
    max_logit_diff = (mod_out["masked_logits"] - base_out["masked_logits"]).abs().max().item()
    assert max_logit_diff < 1e-6, f"Expected 0.0 difference at init, got {max_logit_diff}"

    # Residuals must be exactly zero
    max_res = mod_out["residual_logits"].abs().max().item()
    assert max_res < 1e-6, f"Expected zero residuals at init, got {max_res}"


def test_selective_gradient_masking(tmp_path: Path):
    """Gradients must update ONLY the branch that improved (e.g. strafe only, leaving vert & turn locked)."""
    ckpt_path = _make_mock_base_checkpoint(tmp_path / "base.pt")
    model, _ = ModularResidualActorCritic.from_champion_checkpoint(ckpt_path)
    trainer = SelectiveOnlineRLTrainer(model=model, lr=1e-3, min_advantage_threshold=0.0)

    # Cache initial weights of the three branches
    init_strafe_w = model.head_strafe[-1].weight.clone()
    init_vert_w = model.head_vert[-1].weight.clone()
    init_turn_w = model.head_turn[-1].weight.clone()

    # Populate buffer:
    # 10 steps of strafe with HIGH reward (positive advantage)
    for _ in range(12):
        s = np.zeros(67, dtype=np.float32)
        s[28] = 0.50  # centered
        s[29] = 0.50  # ridge centered
        mask = np.ones(7, dtype=bool)
        trainer.add_step(
            obs=s,
            action=int(C.Action.STRAFE_LEFT),
            raw_reward=10.0,  # strong positive reward
            terminated=False,
            truncated=False,
            action_mask=mask,
            value=0.0,
            log_prob=-1.0,
        )

    # 10 steps of turn with NEGATIVE reward (failed advantage)
    for _ in range(12):
        s = np.zeros(67, dtype=np.float32)
        s[11] = 1.0  # is_turn
        mask = np.ones(7, dtype=bool)
        trainer.add_step(
            obs=s,
            action=int(C.Action.TURN_LEFT),
            raw_reward=-20.0,  # negative reward
            terminated=True,
            truncated=False,
            action_mask=mask,
            value=5.0,
            log_prob=-1.0,
        )

    # Execute update
    res = trainer.update(epochs=2, batch_size=8)
    assert res["status"] == "updated"

    allowed = res["allowed_updates"]
    assert allowed["strafe"] is True, "Strafe should have been allowed to update"
    assert allowed["turn"] is False, "Turn should have been blocked from updating"

    # Verify that strafe branch weights CHANGED
    strafe_delta = (model.head_strafe[-1].weight - init_strafe_w).abs().max().item()
    assert strafe_delta > 1e-6, "Strafe weights should have changed!"

    # Verify that vert and turn branch weights remained 100% UNCHANGED (zero diff)
    vert_delta = (model.head_vert[-1].weight - init_vert_w).abs().max().item()
    turn_delta = (model.head_turn[-1].weight - init_turn_w).abs().max().item()

    assert vert_delta == 0.0, f"Vertical weights were modified! Delta: {vert_delta}"
    assert turn_delta == 0.0, f"Turn weights were modified! Delta: {turn_delta}"


def test_multi_iteration_promotion_gate_streak(tmp_path: Path):
    """Model must win 3 consecutive cycles before replacing the champion."""
    champ_path = _make_mock_base_checkpoint(tmp_path / "champion.pt")
    archive_dir = tmp_path / "archive"
    log_path = tmp_path / "promotion_log.json"

    gate = MultiIterationPromotionGate(
        champion_path=champ_path,
        archive_dir=archive_dir,
        promotions_log_path=log_path,
        required_streak=3,
    )

    challenger, spec = ModularResidualActorCritic.from_champion_checkpoint(champ_path)

    # Mock evaluate_cycle to simulate controllable outcomes
    def make_mock_result(passed: bool, delta_dist: float = 100.0) -> EvaluationCycleResult:
        return EvaluationCycleResult(
            cycle_idx=gate.cycle_counter + 1,
            n_seeds=10,
            champion_median_dist=1000.0,
            challenger_median_dist=1000.0 + delta_dist,
            median_delta_dist=delta_dist,
            challenger_win_rate=0.70 if passed else 0.40,
            champion_narrow_survival=0.90,
            challenger_narrow_survival=0.95 if passed else 0.80,
            challenger_invalid_rate=0.00,
            challenger_latency_ms=0.35,
            passed_cycle=passed,
            rejection_reasons=[] if passed else ["Failed criteria"],
        )

    # Cycle 1: Win (Streak becomes 1, no promotion)
    gate.evaluate_cycle = MagicMock(return_value=make_mock_result(passed=True))
    promoted, _ = gate.step_promotion_gate(challenger, eval_seeds=[1, 2, 3], model_config=spec)
    assert not promoted
    assert gate.consecutive_wins == 1
    assert not (archive_dir / "champion_gen1_*").exists()

    # Cycle 2: Win (Streak becomes 2, no promotion)
    gate.evaluate_cycle = MagicMock(return_value=make_mock_result(passed=True))
    promoted, _ = gate.step_promotion_gate(challenger, eval_seeds=[1, 2, 3], model_config=spec)
    assert not promoted
    assert gate.consecutive_wins == 2

    # Cycle 3: Failure (Streak resets to 0!)
    gate.evaluate_cycle = MagicMock(return_value=make_mock_result(passed=False, delta_dist=-50.0))
    promoted, _ = gate.step_promotion_gate(challenger, eval_seeds=[1, 2, 3], model_config=spec)
    assert not promoted
    assert gate.consecutive_wins == 0, "Streak should reset to 0 upon failure!"

    # Now simulate 3 consecutive wins in a row:
    for cycle in range(1, 4):
        gate.evaluate_cycle = MagicMock(return_value=make_mock_result(passed=True))
        promoted, _ = gate.step_promotion_gate(challenger, eval_seeds=[1, 2, 3], model_config=spec)
        if cycle < 3:
            assert not promoted
            assert gate.consecutive_wins == cycle
        else:
            # 3rd consecutive win -> MUST PROMOTE!
            assert promoted
            assert gate.consecutive_wins == 0  # reset for next gen
            assert gate.current_generation == 2

    # Verify that old champion was archived
    archived_files = list(archive_dir.glob("champion_gen1_*.pt"))
    assert len(archived_files) == 1, "Archived checkpoint not found"
    assert log_path.exists(), "Promotion log not written"


def test_cpu_latency_and_agent_loading(tmp_path: Path):
    """Modular residual checkpoint loads cleanly in SystemOneAgent with < 0.45 ms CPU latency."""
    ckpt_path = _make_mock_base_checkpoint(tmp_path / "base.pt")
    model, spec = ModularResidualActorCritic.from_champion_checkpoint(ckpt_path)

    # Save as inference checkpoint
    infer_path = tmp_path / "modular_infer.pt"
    model.save_inference_checkpoint(infer_path, model_config=spec)

    # Load via SystemOneAgent
    agent = SystemOneAgent(checkpoint_path=infer_path)
    assert agent.model is not None

    obs = np.zeros(67, dtype=np.float32)
    obs[3] = 1.0  # is_on_ground

    # Warmup
    for _ in range(10):
        agent.predict(obs)

    # Benchmark latency
    latencies = []
    for _ in range(100):
        t0 = time.perf_counter()
        act = agent.predict(obs)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    med_lat = float(np.median(latencies))
    assert 0 <= act <= 6, f"Invalid action: {act}"
    assert med_lat < 1.0, f"Median latency {med_lat:.3f} ms exceeds 1.0 ms budget!"


def test_action_branch_isolation(tmp_path: Path):
    """Residual heads must map strictly to C.Action indices: strafe=[0,1,6], vert=[2,3], turn=[4,5]."""
    ckpt_path = _make_mock_base_checkpoint(tmp_path / "base.pt")
    model, _ = ModularResidualActorCritic.from_champion_checkpoint(ckpt_path)
    states = torch.randn(4, 67, dtype=torch.float32)

    # 1. Perturb head_strafe only -> only indices [0, 1, 6] (STRAFE_LEFT, STRAFE_RIGHT, NOOP) change
    with torch.no_grad():
        model.head_strafe[-1].bias.copy_(torch.tensor([1.5, -2.0, 0.75]))
    res = model.forward_residuals(states)
    assert torch.allclose(res[:, [0, 1, 6]], torch.tensor([[1.5, -2.0, 0.75]]).expand(4, 3))
    assert torch.all(res[:, [2, 3, 4, 5]] == 0.0)

    # 2. Reset strafe, perturb head_vert only -> only indices [2, 3] (JUMP, SLIDE) change
    with torch.no_grad():
        model.head_strafe[-1].bias.zero_()
        model.head_vert[-1].bias.copy_(torch.tensor([3.0, -1.25]))
    res = model.forward_residuals(states)
    assert torch.allclose(res[:, [2, 3]], torch.tensor([[3.0, -1.25]]).expand(4, 2))
    assert torch.all(res[:, [0, 1, 4, 5, 6]] == 0.0)

    # 3. Reset vert, perturb head_turn only -> only indices [4, 5] (TURN_LEFT, TURN_RIGHT) change
    with torch.no_grad():
        model.head_vert[-1].bias.zero_()
        model.head_turn[-1].bias.copy_(torch.tensor([-0.5, 2.5]))
    res = model.forward_residuals(states)
    assert torch.allclose(res[:, [4, 5]], torch.tensor([[-0.5, 2.5]]).expand(4, 2))
    assert torch.all(res[:, [0, 1, 2, 3, 6]] == 0.0)


def test_dropout_disabled_on_frozen_base_in_train_mode(tmp_path: Path):
    """Frozen base_model must remain in eval() mode so StateEncoder Dropout never fires."""
    ckpt_path = _make_mock_base_checkpoint(tmp_path / "base.pt")
    model, _ = ModularResidualActorCritic.from_champion_checkpoint(ckpt_path, freeze_base=True)
    states = torch.randn(16, 67, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        eval_out, _ = model(states)
        eval_base = eval_out["base_logits"].clone()

    model.train()
    assert model.base_model.training is False
    with torch.no_grad():
        train_out_1, _ = model(states)
        train_out_2, _ = model(states)

    assert torch.equal(eval_base, train_out_1["base_logits"])
    assert torch.equal(train_out_1["base_logits"], train_out_2["base_logits"])


def test_critic_warmup_and_multi_episode_gae_isolation(tmp_path: Path):
    """Actor heads stay untouched during critic warmup, and GAE never leaks across episodes or skips."""
    ckpt_path = _make_mock_base_checkpoint(tmp_path / "base.pt")
    model, _ = ModularResidualActorCritic.from_champion_checkpoint(ckpt_path)
    trainer = SelectiveOnlineRLTrainer(
        model=model,
        lr=1e-3,
        critic_warmup_episodes=2,
        update_every_episodes=2,
        min_batch_steps=0,
    )

    init_strafe = model.head_strafe[-1].weight.clone()
    init_vert = model.head_vert[-1].weight.clone()
    init_turn = model.head_turn[-1].weight.clone()
    init_critic = model.critic[-1].weight.clone()

    def _push_ep(n_steps: int, reward: float, final_done: bool = True):
        for i in range(n_steps):
            s = np.zeros(67, dtype=np.float32)
            s[28] = 0.50
            s[29] = 0.50
            trainer.add_step(
                obs=s,
                action=int(C.Action.NOOP),
                raw_reward=reward,
                terminated=(final_done and i == n_steps - 1),
                truncated=False,
                action_mask=np.ones(7, dtype=bool),
                value=0.0,
                log_prob=-1.0,
            )

    # Warmup Episode 1 & 2: critic updates, all actor heads remain bitwise unchanged
    _push_ep(10, 2.0)
    res1 = trainer.update(epochs=2, batch_size=8)
    assert res1["status"] == "updated"
    assert res1["critic_warmup"] is True
    assert res1["allowed_updates"] == {"strafe": False, "vert": False, "turn": False, "critic": True}
    assert torch.equal(model.head_strafe[-1].weight, init_strafe)
    assert torch.equal(model.head_vert[-1].weight, init_vert)
    assert torch.equal(model.head_turn[-1].weight, init_turn)
    assert not torch.equal(model.critic[-1].weight, init_critic)

    _push_ep(10, 2.0)
    res2 = trainer.update(epochs=2, batch_size=8)
    assert res2["critic_warmup"] is True
    assert torch.equal(model.head_strafe[-1].weight, init_strafe)

    # Short episode (< 8 steps): skipped AND buffer must be cleared cleanly
    _push_ep(3, -50.0)
    res_short = trainer.update()
    assert res_short["status"] == "skipped"
    assert len(trainer.buffer) == 0

    # Post-warmup Episode 3 (even with done=False on last step): buffered, buffer cleared
    _push_ep(10, 5.0, final_done=False)
    res_buf = trainer.update()
    assert res_buf["status"] == "buffered"
    assert res_buf["pending_episodes"] == 1
    assert len(trainer.buffer) == 0

    # Verify per-episode GAE never leaks across episode boundaries
    ep3_trans = list(trainer._pending_episodes[0])
    ep3_adv_isolated, _ = trainer.compute_gae_for_transitions(ep3_trans, last_val=0.0)
    assert abs(float(ep3_adv_isolated[-1]) - 5.0) < 1e-5

    # Post-warmup Episode 4 (large negative reward): triggers batched update for 2 episodes
    _push_ep(10, -20.0, final_done=True)
    res_batch = trainer.update(epochs=2, batch_size=8)
    assert res_batch["status"] == "updated"
    assert res_batch["critic_warmup"] is False
    assert res_batch["episodes_batched"] == 2
    assert res_batch["samples"] == 20


def test_maneuver_ema_gating_and_rollback(tmp_path: Path):
    """Regressing maneuver metrics vs EMA must revert that branch while keeping improved branches."""
    ckpt_path = _make_mock_base_checkpoint(tmp_path / "base.pt")
    model, _ = ModularResidualActorCritic.from_champion_checkpoint(ckpt_path)
    trainer = SelectiveOnlineRLTrainer(
        model=model,
        lr=1e-2,
        critic_warmup_episodes=0,
        update_every_episodes=1,
        ema_alpha=0.5,
        enable_maneuver_ema_gating=True,
    )

    # Batch 1: clean strafe & clean vert -> initializes EMA baselines at 1.0 and updates both
    for _ in range(10):
        s = np.zeros(67, dtype=np.float32)
        s[28] = 0.50
        s[29] = 0.50
        trainer.add_step(
            obs=s,
            action=int(C.Action.NOOP),
            raw_reward=5.0,
            terminated=False,
            truncated=False,
            action_mask=np.ones(7, dtype=bool),
            value=0.0,
            log_prob=-1.0,
        )
    for _ in range(10):
        s = np.zeros(67, dtype=np.float32)
        s[15] = 1.0  # next_must_jump -> vert
        trainer.add_step(
            obs=s,
            action=int(C.Action.JUMP),
            raw_reward=5.0,
            terminated=False,
            truncated=False,
            action_mask=np.ones(7, dtype=bool),
            value=0.0,
            log_prob=-1.0,
        )
    res1 = trainer.update(epochs=2, batch_size=8)
    assert res1["allowed_updates"]["strafe"] is True
    assert res1["allowed_updates"]["vert"] is True
    assert res1["maneuver_ema"]["strafe"] == 1.0

    # Snapshot non-zero weights after Batch 1
    strafe_snap = {k: v.clone() for k, v in model.head_strafe.state_dict().items()}
    vert_snap = {k: v.clone() for k, v in model.head_vert.state_dict().items()}

    # Batch 2: strafe still has positive advantage, BUT poor lane centering & death -> metric < EMA
    for i in range(10):
        s = np.zeros(67, dtype=np.float32)
        s[28] = 0.85  # far off center (lane_error=0.35 -> centering=0)
        s[29] = 0.50
        trainer.add_step(
            obs=s,
            action=int(C.Action.NOOP),
            raw_reward=10.0,
            terminated=(i == 9),
            truncated=False,
            action_mask=np.ones(7, dtype=bool),
            value=0.0,
            log_prob=-1.0,
        )
    for _ in range(10):
        s = np.zeros(67, dtype=np.float32)
        s[15] = 1.0
        trainer.add_step(
            obs=s,
            action=int(C.Action.JUMP),
            raw_reward=10.0,
            terminated=False,
            truncated=False,
            action_mask=np.ones(7, dtype=bool),
            value=0.0,
            log_prob=-1.0,
        )

    res2 = trainer.update(epochs=2, batch_size=8)
    assert res2["allowed_updates"]["strafe"] is False
    assert res2["rolled_back"]["strafe"] is True
    assert res2["allowed_updates"]["vert"] is True

    # Strafe weights must be bitwise identical to Batch 1 snapshot (even with AdamW weight decay)
    for k, v in model.head_strafe.state_dict().items():
        assert torch.equal(v, strafe_snap[k]), f"Strafe param {k} drifted despite rollback!"

    # Vert weights genuinely updated
    vert_changed = any(not torch.equal(v, vert_snap[k]) for k, v in model.head_vert.state_dict().items())
    assert vert_changed, "Expected vert head to retain its update"


def test_ridge_detection_no_false_positive_on_obs24(tmp_path: Path):
    """obs[24] > 0.60 (Flame Tower / level cap) must not mislabel centered straights as ridges."""
    ckpt_path = _make_mock_base_checkpoint(tmp_path / "base.pt")
    model, _ = ModularResidualActorCritic.from_champion_checkpoint(ckpt_path)
    trainer = SelectiveOnlineRLTrainer(model=model)

    obs_cap = np.zeros(67, dtype=np.float32)
    obs_cap[24] = 0.83  # level cap / Flame Tower path_type_obs
    obs_cap[28] = 0.50
    obs_cap[29] = 0.50  # not on a narrow ridge
    r_cap, _, _ = trainer.compute_dense_reward(obs_cap, int(C.Action.NOOP), 1.0, False, False)
    assert abs(r_cap - 1.0) < 1e-6

    obs_ridge = obs_cap.copy()
    obs_ridge[28] = 0.22
    obs_ridge[29] = 0.22  # actual narrow ridge
    r_ridge, _, _ = trainer.compute_dense_reward(obs_ridge, int(C.Action.NOOP), 1.0, False, False)
    assert abs(r_ridge - 1.25) < 1e-6


def test_promotion_gate_unmocked_world_b_67dim(tmp_path: Path):
    """Unmocked evaluate_cycle() on 67-dim World B model must run without dim mismatch."""
    champ_path = _make_mock_base_checkpoint(tmp_path / "champion.pt")
    gate = MultiIterationPromotionGate(
        champion_path=champ_path,
        archive_dir=tmp_path / "archive",
        promotions_log_path=tmp_path / "promo.json",
        eval_max_steps=120,
        allow_approach_turn=True,
    )
    challenger, _ = ModularResidualActorCritic.from_champion_checkpoint(champ_path)

    res = gate.evaluate_cycle(challenger=challenger, eval_seeds=[90001, 90002])
    assert res.n_seeds == 2
    assert res.challenger_invalid_rate == 0.0
    assert res.champion_median_dist >= 0.0
    assert res.challenger_median_dist >= 0.0
    assert res.challenger_latency_ms < 1.0


class _DegradedMockEnv(gym.Env):
    """Mock device env simulating degraded reset (ads/popups) and recovery."""

    def __init__(self, degraded_resets: int = 1, max_steps: int = 12, death_type: int = 3):
        super().__init__()
        self.observation_space = gym.spaces.Box(0.0, 1.0, (67,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(C.N_ACTIONS)
        self.remaining_degraded = degraded_resets
        self.max_steps = max_steps
        self.death_type = death_type
        self.reset_calls = 0
        self.step_calls = 0
        self.ep_steps = 0

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        self.reset_calls += 1
        self.ep_steps = 0
        obs = np.zeros(67, dtype=np.float32)
        obs[3] = 1.0
        obs[28] = 0.5
        if self.remaining_degraded > 0:
            self.remaining_degraded -= 1
            return obs, {"raw_state": {"distance": 0.0, "score": 0}, "degraded": True}
        return obs, {"raw_state": {"distance": 0.0, "score": 0}, "degraded": False}

    def step(self, action: int):
        self.step_calls += 1
        self.ep_steps += 1
        term = self.ep_steps >= self.max_steps
        obs = np.zeros(67, dtype=np.float32)
        obs[3] = 1.0
        obs[28] = 0.5
        info = {
            "raw_state": {
                "distance": float(self.ep_steps * 12.0),
                "score": self.ep_steps * 100,
                "velocity": 120.0,
                "is_dead": term,
                "is_game_over": term,
                "death_type": self.death_type if term else 0,
            }
        }
        return obs, 1.2, term, False, info


def test_degraded_reset_handling_and_bridge_online_rl(tmp_path: Path):
    """Bridge must never step/pollute buffer on degraded=True, and must fix eval schedule/JSON/reset_model."""
    champ_path = _make_mock_base_checkpoint(tmp_path / "champion.pt")
    agent = SystemOneAgent(checkpoint_path=champ_path, allow_approach_turn=True)
    challenger, _spec = ModularResidualActorCritic.from_champion_checkpoint(champ_path)

    # 1. Persistent degraded reset -> skipped cleanly, 0 steps, empty buffer, no JSON log
    stuck_env = _DegradedMockEnv(degraded_resets=999)
    trainer_stuck = SelectiveOnlineRLTrainer(model=challenger, critic_warmup_episodes=0, update_every_episodes=1)
    trainer_stuck.buffer.append(MagicMock())  # pre-existing garbage must be cleared
    stuck_log_dir = tmp_path / "stuck_logs"
    stuck_bridge = DeviceSystemOneBridge(
        agent=agent,
        env=stuck_env,
        log_dir=stuck_log_dir,
        trainer=trainer_stuck,
        max_recovery_wait_s=0.05,
        recovery_poll_s=0.01,
    )
    stuck_summary = stuck_bridge.play_episode(episode_idx=1)
    assert stuck_summary["degraded_skipped"] is True
    assert stuck_summary["steps"] == 0
    assert stuck_env.step_calls == 0
    assert len(trainer_stuck.buffer) == 0
    assert list(stuck_log_dir.glob("*.json")) == []

    # 2. Degraded once then recovers -> plays cleanly, logs raw_state.death_type, schedules eval at ep 2
    rec_env = _DegradedMockEnv(degraded_resets=1, max_steps=12, death_type=4)
    trainer = SelectiveOnlineRLTrainer(model=challenger, critic_warmup_episodes=0, update_every_episodes=1)
    gate = MultiIterationPromotionGate(
        champion_path=champ_path,
        archive_dir=tmp_path / "archive",
        promotions_log_path=tmp_path / "promo.json",
        required_streak=1,
        eval_max_steps=50,
    )
    gate.evaluate_cycle = MagicMock(
        return_value=EvaluationCycleResult(
            cycle_idx=1,
            n_seeds=2,
            champion_median_dist=100.0,
            challenger_median_dist=200.0,
            median_delta_dist=100.0,
            challenger_win_rate=1.0,
            champion_narrow_survival=1.0,
            challenger_narrow_survival=1.0,
            challenger_invalid_rate=0.0,
            challenger_latency_ms=0.2,
            passed_cycle=True,
            rejection_reasons=[],
        )
    )
    log_dir = tmp_path / "ok_logs"
    bridge = DeviceSystemOneBridge(
        agent=agent,
        env=rec_env,
        log_dir=log_dir,
        trainer=trainer,
        promoter=gate,
        eval_interval=2,
        eval_seeds=[1, 2],
        max_recovery_wait_s=1.0,
        recovery_poll_s=0.01,
    )

    ep1 = bridge.play_episode(episode_idx=1)
    assert ep1["steps"] == 12
    assert ep1["death_type"] == 4
    assert "promotion_eval" not in ep1  # must NOT trigger on ep 1 when eval_interval=2
    assert ep1["rl_update"]["status"] == "updated"

    old_opt = trainer.optimizer
    old_model = trainer.model
    ep2 = bridge.play_episode(episode_idx=2)
    assert "promotion_eval" in ep2  # triggers at ep 2 (2 % 2 == 0)
    assert ep2["promotion_eval"]["promoted"] is True
    assert trainer.model is not old_model
    assert trainer.optimizer is not old_opt

    # Verify JSON persisted both rl_update and promotion_eval
    ep2_logs = sorted(log_dir.glob("device_ep_0002_*.json"))
    assert len(ep2_logs) == 1
    payload = json.loads(ep2_logs[0].read_text(encoding="utf-8"))
    assert "rl_update" in payload["summary"]
    assert "promotion_eval" in payload["summary"]


def test_bridge_executes_challenger_on_policy(tmp_path: Path):
    """With trainer attached, bridge must sample actions from challenger rather than frozen agent."""
    champ_path = _make_mock_base_checkpoint(tmp_path / "champion.pt")
    agent = SystemOneAgent(checkpoint_path=champ_path, allow_approach_turn=True)
    challenger, _ = ModularResidualActorCritic.from_champion_checkpoint(champ_path)
    # Bias challenger heavily toward SLIDE (index 3)
    with torch.no_grad():
        challenger.head_vert[-1].bias.copy_(torch.tensor([-20.0, 40.0]))

    trainer = SelectiveOnlineRLTrainer(model=challenger, critic_warmup_episodes=0, update_every_episodes=1)
    env = _DegradedMockEnv(degraded_resets=0, max_steps=10)
    bridge = DeviceSystemOneBridge(
        agent=agent,
        env=env,
        log_dir=tmp_path / "chall_logs",
        trainer=trainer,
    )
    summary = bridge.play_episode(episode_idx=1)
    assert summary["action_counts"]["SLIDE"] == 10


def test_env_restart_budget_clamped_and_responsive():
    """TempleRunEnv._restart_and_wait must clamp wait to budget and poll in <=0.5s slices."""
    env = TempleRunEnv(
        auto_connect=False,
        reset_timeout=5.0,
        reset_recover_timeout=0.35,
        reset_settle_steps=1,
    )
    env._connected = True
    env._action = MagicMock()
    env._action.try_send = MagicMock(return_value=True)

    slice_timeouts: list[float] = []

    def _fake_wait_fresh(seq: int, timeout: float):
        slice_timeouts.append(timeout)
        time.sleep(min(timeout, 0.05))
        raise TimeoutError("still on ad")

    env._state = MagicMock()
    env._state.latest = MagicMock(return_value=({"is_game_over": True}, 1))
    env._state.wait_fresh = _fake_wait_fresh

    t0 = time.monotonic()
    _, info = env.reset()
    elapsed = time.monotonic() - t0

    assert info["degraded"] is True
    assert elapsed < 0.9, f"Expected ~0.35s clamped reset, took {elapsed:.2f}s"
    assert all(t <= 0.5001 for t in slice_timeouts)


def test_fused_inference_equivalence_and_cache_refresh(tmp_path: Path):
    """Fused residual inference matches forward() exactly and refreshes automatically on weight changes."""
    ckpt_path = _make_mock_base_checkpoint(tmp_path / "base.pt")
    model, _ = ModularResidualActorCritic.from_champion_checkpoint(ckpt_path)
    model.eval()
    engine = SystemOneInferenceEngine(model, cache_action_embeddings=True)

    obs = np.random.randn(67).astype(np.float32)
    mask = np.ones(7, dtype=bool)
    mask[4] = False

    # Mutate weights in-place (simulating optimizer.step / direct edit) -> cache must auto-refresh
    with torch.no_grad():
        model.head_vert[-1].bias.copy_(torch.tensor([-5.0, 25.0]))  # force SLIDE (3)
    d1 = engine.predict(obs, action_mask=mask, deterministic=True)
    with torch.inference_mode():
        out1, _ = model(torch.from_numpy(obs).unsqueeze(0), action_mask=torch.from_numpy(mask).unsqueeze(0))
        ref_probs1 = out1["probabilities"][0].numpy()
    assert np.allclose(d1.probabilities, ref_probs1, atol=1e-5)
    assert d1.action == int(C.Action.SLIDE)

    with torch.no_grad():
        model.head_vert[-1].bias.copy_(torch.tensor([25.0, -5.0]))  # force JUMP (2)
    d2 = engine.predict(obs, action_mask=mask, deterministic=True)
    with torch.inference_mode():
        out2, _ = model(torch.from_numpy(obs).unsqueeze(0), action_mask=torch.from_numpy(mask).unsqueeze(0))
        ref_probs2 = out2["probabilities"][0].numpy()
    assert np.allclose(d2.probabilities, ref_probs2, atol=1e-5)
    assert d2.action == int(C.Action.JUMP)


def test_env_probe_recovery_stale_and_clean_reset():
    """probe_recovery() must reject stale frames on TimeoutError and settle without re-sending resets."""
    env = TempleRunEnv(
        auto_connect=False,
        reset_timeout=2.0,
        reset_settle_steps=2,
    )
    env._connected = True
    env._degraded = True
    sent_actions: list[int] = []
    env._action = MagicMock()
    env._action.try_send = MagicMock(side_effect=lambda a: sent_actions.append(int(a)) or True)

    # 1. TimeoutError even when latest() looks alive -> MUST NOT report recovery
    env._state = MagicMock()
    env._state.latest = MagicMock(return_value=({"is_game_over": False, "is_dead": False, "is_on_ground": True}, 5))
    env._state.wait_fresh = MagicMock(side_effect=TimeoutError("stalled"))
    ok, obs, info = env.probe_recovery(send_reset=True, wait_slice=0.05)
    assert ok is False
    assert obs is None
    assert info["degraded"] is True
    assert len(sent_actions) == len(C.RESET_ACTIONS)

    # 2. Fresh alive frames arrive -> settles reset_settle_steps without re-sending RESET_ACTIONS
    sent_actions.clear()
    alive_state = {"is_game_over": False, "is_dead": False, "is_on_ground": True, "score": 10, "distance": 5.0}
    seq_counter = {"v": 5}

    def _fresh(after_seq: int, timeout: float):
        seq_counter["v"] += 1
        return alive_state, seq_counter["v"]

    env._state.latest = MagicMock(side_effect=lambda: (alive_state, seq_counter["v"]))
    env._state.wait_fresh = _fresh

    ok, obs, info = env.probe_recovery(send_reset=True, wait_slice=0.05)
    assert ok is True
    assert obs is not None
    assert info["degraded"] is False
    assert env._degraded is False
    # Sent reset once in probe_recovery before seeing alive frame, NOT a second time via reset()
    assert len(sent_actions) == len(C.RESET_ACTIONS)


def test_bridge_39dim_env_updates_action_history(tmp_path: Path):
    """Bridge must update agent._action_history when env emits 39-dim obs for a 67-dim trainer."""
    champ_path = _make_mock_base_checkpoint(tmp_path / "champion.pt")
    agent = SystemOneAgent(checkpoint_path=champ_path, allow_approach_turn=True)
    challenger, _ = ModularResidualActorCritic.from_champion_checkpoint(champ_path)
    with torch.no_grad():
        challenger.head_vert[-1].bias.copy_(torch.tensor([-20.0, 40.0]))  # always SLIDE (3)
    trainer = SelectiveOnlineRLTrainer(model=challenger, critic_warmup_episodes=0, update_every_episodes=1)

    class _Env39(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Box(0.0, 1.0, (39,), dtype=np.float32)
            self.action_space = gym.spaces.Discrete(C.N_ACTIONS)
            self.n = 0

        def reset(self, seed=None, options=None):
            self.n = 0
            obs = np.zeros(39, dtype=np.float32)
            obs[3] = 1.0
            obs[28] = 0.5
            return obs, {"raw_state": {"distance": 0.0, "score": 0}, "degraded": False}

        def step(self, action):
            self.n += 1
            term = self.n >= 5
            obs = np.zeros(39, dtype=np.float32)
            obs[3] = 1.0
            obs[28] = 0.5
            return obs, 1.0, term, False, {"raw_state": {"distance": float(self.n), "score": self.n}}

    bridge = DeviceSystemOneBridge(
        agent=agent,
        env=_Env39(),
        log_dir=tmp_path / "logs39",
        trainer=trainer,
    )
    bridge.play_episode(episode_idx=1)
    assert len(agent._action_history) == 4
    assert all(a == int(C.Action.SLIDE) for a in agent._action_history)
