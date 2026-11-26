"""Controlled scenario tests verifying label_contrastive_actions against simulator behavior."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import templerun_rl.constants as C
import templerun_rl.obs as O
import templerun_rl.sim_env as sim

from data.generator import label_contrastive_actions
from game.action_controller import compute_action_mask


def _base_obs(cp: float = 0.5, lane_norm: float = 0.5, on_ground: bool = True) -> np.ndarray:
    """Create a normalized base observation vector on straight centered ground."""
    obs = np.zeros(O.OBS_LEN, dtype=np.float32)
    obs[3] = 1.0 if on_ground else 0.0
    obs[23] = 0.3  # mid speed (~136 u/s)
    obs[24] = 0.16  # straight
    obs[25] = 0.5  # level 2
    obs[27] = cp
    obs[28] = lane_norm
    obs[29] = 0.5  # centered narrow default
    obs[30] = min(1.0, cp + 0.22)  # predicted next cp
    obs[31] = 1.0  # no step-up crevasse
    obs[38] = 1.0  # clear landing margin
    return obs


def _assert_label_invariants(obs: np.ndarray, pos: list[int], hard_neg: list[int], mask: np.ndarray):
    """Assert disjointness and physical validity invariants on all scenarios."""
    assert len(pos) >= 1, "Positive set cannot be empty"
    for a in pos:
        assert bool(mask[a]) is True, f"Invalid/masked action {C.Action(a).name} labeled positive!"
    assert set(pos).isdisjoint(set(hard_neg)), f"Overlap between pos={pos} and hard_neg={hard_neg}"


def _step_until_end(env: sim.TempleRunSimEnv, first_action: int, follow_actions: list[int]) -> tuple[bool, int | None]:
    """Run first_action followed by follow_actions in cloned sim; return (survived, death_type)."""
    _, _, term, _, info = env.step(first_action)
    if term:
        return False, info.get("death_type")
    for a in follow_actions:
        _, _, term, _, info = env.step(a)
        if term:
            return False, info.get("death_type")
    return True, None


def test_scenario_1_immediate_jump():
    """Immediate grounded must_jump mandates JUMP and survives obstacle entry."""
    obs = _base_obs(cp=0.1, lane_norm=0.5)
    obs[6] = 1.0  # must_jump
    mask = compute_action_mask(obs)
    pos, hard_neg = label_contrastive_actions(obs, mask)
    _assert_label_invariants(obs, pos, hard_neg, mask)
    assert pos == [int(C.Action.JUMP)]
    assert int(C.Action.NOOP) in hard_neg
    assert int(C.Action.SLIDE) in hard_neg

    # Simulator verification on injected hole track right after cell 0
    track = [
        sim._element(type=1, level=2, obstacles=sim.OBST_HOLE),
        sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    ]
    env = sim.TempleRunSimEnv(track_source=track, seed=1)
    obs_cur, _ = env.reset()
    # Advance until right before cell 1 hole entry (next_must_jump=1, cp >= 0.5)
    for _ in range(10):
        if obs_cur[15] > 0.5 and obs_cur[27] >= 0.5:
            break
        obs_cur, _, term, _, _ = env.step(int(C.Action.NOOP))
        assert not term
    e_jump = copy.deepcopy(env)
    e_noop = copy.deepcopy(env)
    assert _step_until_end(e_jump, int(C.Action.JUMP), [int(C.Action.NOOP)] * 8)[0] is True
    assert _step_until_end(e_noop, int(C.Action.NOOP), [int(C.Action.NOOP)] * 8)[0] is False


def test_scenario_2_lookahead_jump_and_wide_gap_timing():
    """Lookahead next_must_jump triggers JUMP in window, defers on early wide-gap."""
    # Standard 1-cell hurdle in jump window
    obs_ready = _base_obs(cp=0.55)
    obs_ready[15] = 1.0  # next_must_jump
    obs_ready[30] = 0.78
    mask = compute_action_mask(obs_ready)
    pos, hard_neg = label_contrastive_actions(obs_ready, mask)
    _assert_label_invariants(obs_ready, pos, hard_neg, mask)
    assert pos == [int(C.Action.JUMP)]
    assert int(C.Action.SLIDE) in hard_neg

    # Wide gap very early (cp=0.20, next_cp=0.40) -> wait for gap edge
    obs_wide_early = _base_obs(cp=0.20)
    obs_wide_early[15] = 1.0
    obs_wide_early[17] = 1.0  # next_wide_gap
    obs_wide_early[30] = 0.42
    mask_we = compute_action_mask(obs_wide_early)
    pos_we, hn_we = label_contrastive_actions(obs_wide_early, mask_we)
    _assert_label_invariants(obs_wide_early, pos_we, hn_we, mask_we)
    assert pos_we == [int(C.Action.NOOP)]

    # Wide gap at lip (cp=0.70) -> JUMP
    obs_wide_late = _base_obs(cp=0.70)
    obs_wide_late[15] = 1.0
    obs_wide_late[17] = 1.0
    obs_wide_late[30] = 0.92
    mask_wl = compute_action_mask(obs_wide_late)
    pos_wl, hn_wl = label_contrastive_actions(obs_wide_late, mask_wl)
    _assert_label_invariants(obs_wide_late, pos_wl, hn_wl, mask_wl)
    assert pos_wl == [int(C.Action.JUMP)]
    assert int(C.Action.NOOP) in hn_wl


def test_scenario_3_immediate_slide():
    """Immediate grounded must_slide mandates SLIDE, never JUMP or NOOP."""
    obs = _base_obs(cp=0.1)
    obs[7] = 1.0  # must_slide
    mask = compute_action_mask(obs)
    pos, hard_neg = label_contrastive_actions(obs, mask)
    _assert_label_invariants(obs, pos, hard_neg, mask)
    assert pos == [int(C.Action.SLIDE)]
    assert int(C.Action.JUMP) in hard_neg
    assert int(C.Action.NOOP) in hard_neg


def test_scenario_4_lookahead_slide():
    """Lookahead next_must_slide labels SLIDE in timing window and survives FlameTower in sim."""
    obs_early = _base_obs(cp=0.20)
    obs_early[16] = 1.0  # next_must_slide
    obs_early[30] = 0.42
    mask_e = compute_action_mask(obs_early)
    pos_e, hn_e = label_contrastive_actions(obs_early, mask_e)
    _assert_label_invariants(obs_early, pos_e, hn_e, mask_e)
    assert pos_e == [int(C.Action.NOOP)]

    obs_ready = _base_obs(cp=0.60)
    obs_ready[16] = 1.0  # next_must_slide
    obs_ready[30] = 0.82
    mask_r = compute_action_mask(obs_ready)
    pos_r, hn_r = label_contrastive_actions(obs_ready, mask_r)
    _assert_label_invariants(obs_ready, pos_r, hn_r, mask_r)
    assert pos_r == [int(C.Action.SLIDE)]
    assert int(C.Action.JUMP) in hn_r
    assert int(C.Action.NOOP) in hn_r

    # Simulator verification on injected TreeSlide track right after cell 0
    track = [
        sim._element(type=1, level=2, obstacles=sim.OBST_TREE_SLIDE),
        sim._element(type=1, level=2, obstacles=sim.OBST_NONE),
    ]
    env = sim.TempleRunSimEnv(track_source=track, seed=2)
    obs_cur, _ = env.reset()
    for _ in range(10):
        if obs_cur[16] > 0.5 and obs_cur[27] >= 0.5:
            break
        obs_cur, _, term, _, _ = env.step(int(C.Action.NOOP))
        assert not term
    e_slide = copy.deepcopy(env)
    e_jump = copy.deepcopy(env)
    e_noop = copy.deepcopy(env)
    assert _step_until_end(e_slide, int(C.Action.SLIDE), [int(C.Action.NOOP)] * 8)[0] is True
    assert _step_until_end(e_jump, int(C.Action.JUMP), [int(C.Action.NOOP)] * 8)[0] is False
    assert _step_until_end(e_noop, int(C.Action.NOOP), [int(C.Action.NOOP)] * 8)[0] is False


def test_scenario_5_junction_turns_and_approach():
    """Junction turns allow valid branches only; approach does not prematurely turn."""
    # Early junction frame (cp=0.18, pred_cp=0.40) -> NOOP waits for safe turn center
    obs_early_turn = _base_obs(cp=0.18)
    obs_early_turn[11] = 1.0
    obs_early_turn[9] = 1.0
    obs_early_turn[30] = 0.40
    mask_et = compute_action_mask(obs_early_turn)
    pos_et, hn_et = label_contrastive_actions(obs_early_turn, mask_et)
    _assert_label_invariants(obs_early_turn, pos_et, hn_et, mask_et)
    assert pos_et == [int(C.Action.NOOP)]
    assert int(C.Action.TURN_LEFT) in hn_et

    # Left-only junction at safe center (cp=0.40) -> TURN_LEFT
    obs_l = _base_obs(cp=0.40)
    obs_l[11] = 1.0
    obs_l[9] = 1.0
    mask_l = compute_action_mask(obs_l)
    pos_l, hn_l = label_contrastive_actions(obs_l, mask_l)
    _assert_label_invariants(obs_l, pos_l, hn_l, mask_l)
    assert pos_l == [int(C.Action.TURN_LEFT)]
    assert int(C.Action.NOOP) in hn_l

    # T-junction (both turns valid)
    obs_t = _base_obs(cp=0.40)
    obs_t[11] = 1.0
    obs_t[9] = 1.0
    obs_t[10] = 1.0
    mask_t = compute_action_mask(obs_t)
    pos_t, hn_t = label_contrastive_actions(obs_t, mask_t)
    _assert_label_invariants(obs_t, pos_t, hn_t, mask_t)
    assert pos_t == [int(C.Action.TURN_LEFT), int(C.Action.TURN_RIGHT)]

    # Off-junction approach centered -> NOOP (turn masked out)
    obs_app = _base_obs(cp=0.50, lane_norm=0.50)
    obs_app[12] = 1.0  # next_is_turn
    mask_app = compute_action_mask(obs_app)
    pos_app, hn_app = label_contrastive_actions(obs_app, mask_app)
    _assert_label_invariants(obs_app, pos_app, hn_app, mask_app)
    assert pos_app == [int(C.Action.NOOP)]
    assert int(C.Action.TURN_LEFT) in hn_app

    # Simulator verification on injected left turn cell right after cell 0 (with 60-unit cell length)
    track = [
        sim._element(type=3, level=2, is_turn=True, can_turn_left=True, can_turn_right=False),
        sim._element(type=1, level=2),
        sim._element(type=1, level=2),
    ]
    env = sim.TempleRunSimEnv(track_source=track, config={"cell_length_real": 60.0}, seed=3)
    obs_cur, _ = env.reset()
    for _ in range(15):
        if obs_cur[11] > 0.5 and 0.28 <= obs_cur[27] <= 0.58:
            break
        obs_cur, _, term, _, _ = env.step(int(C.Action.NOOP))
        assert not term
    assert obs_cur[11] > 0.5
    e_turn = copy.deepcopy(env)
    e_noop = copy.deepcopy(env)
    assert _step_until_end(e_turn, int(C.Action.TURN_LEFT), [int(C.Action.NOOP)] * 8)[0] is True
    assert _step_until_end(e_noop, int(C.Action.NOOP), [int(C.Action.NOOP)] * 8)[0] is False


def test_scenario_6_narrow_bridge_correction():
    """Narrow target lane emits corrective strafe only and marks opposite strafe hard negative."""
    # Narrow on right (~0.78), runner at center (0.50) -> STRAFE_RIGHT
    obs_r = _base_obs(lane_norm=0.50)
    obs_r[29] = 0.78
    mask_r = compute_action_mask(obs_r)
    pos_r, hn_r = label_contrastive_actions(obs_r, mask_r)
    _assert_label_invariants(obs_r, pos_r, hn_r, mask_r)
    assert pos_r == [int(C.Action.STRAFE_RIGHT)]
    assert int(C.Action.STRAFE_LEFT) in hn_r

    # Narrow on left (~0.22), runner at center (0.50) -> STRAFE_LEFT
    obs_l = _base_obs(lane_norm=0.50)
    obs_l[29] = 0.22
    mask_l = compute_action_mask(obs_l)
    pos_l, hn_l = label_contrastive_actions(obs_l, mask_l)
    _assert_label_invariants(obs_l, pos_l, hn_l, mask_l)
    assert pos_l == [int(C.Action.STRAFE_LEFT)]
    assert int(C.Action.STRAFE_RIGHT) in hn_l

    # Simulator verification on injected right narrow strip (attach narrow_lane after reset)
    e_right_strip = [
        sim._element(type=22, level=2),
        sim._element(type=22, level=2),
        sim._element(type=1, level=2),
    ]
    env = sim.TempleRunSimEnv(track_source=e_right_strip, seed=4)
    env.reset()
    env._track[1]["narrow_lane"] = 1
    env._track[2]["narrow_lane"] = 1
    e_good = copy.deepcopy(env)
    e_bad = copy.deepcopy(env)
    assert _step_until_end(e_good, int(C.Action.STRAFE_RIGHT), [int(C.Action.STRAFE_RIGHT)] * 8)[0] is True
    assert _step_until_end(e_bad, int(C.Action.STRAFE_LEFT), [int(C.Action.STRAFE_LEFT)] * 8)[0] is False


def test_scenario_7_wall_recovery():
    """Extreme lateral positions mandate inward recovery and mark outward strafe hard negative."""
    obs_left_wall = _base_obs(lane_norm=0.12)
    mask_lw = compute_action_mask(obs_left_wall)
    pos_lw, hn_lw = label_contrastive_actions(obs_left_wall, mask_lw)
    _assert_label_invariants(obs_left_wall, pos_lw, hn_lw, mask_lw)
    assert pos_lw == [int(C.Action.STRAFE_RIGHT)]
    assert int(C.Action.STRAFE_LEFT) in hn_lw

    obs_right_wall = _base_obs(lane_norm=0.88)
    mask_rw = compute_action_mask(obs_right_wall)
    pos_rw, hn_rw = label_contrastive_actions(obs_right_wall, mask_rw)
    _assert_label_invariants(obs_right_wall, pos_rw, hn_rw, mask_rw)
    assert pos_rw == [int(C.Action.STRAFE_LEFT)]
    assert int(C.Action.STRAFE_RIGHT) in hn_rw


def test_scenario_8_clear_straight_centered():
    """Centered clear straight track labels ONLY NOOP positive (no STRAFE jitter)."""
    for lane_val in (0.30, 0.50, 0.70):
        obs = _base_obs(lane_norm=lane_val)
        mask = compute_action_mask(obs)
        pos, hn = label_contrastive_actions(obs, mask)
        _assert_label_invariants(obs, pos, hn, mask)
        assert pos == [int(C.Action.NOOP)], f"Expected [NOOP] at lane={lane_val}, got {pos}"
        assert int(C.Action.TURN_LEFT) in hn
        assert int(C.Action.TURN_RIGHT) in hn


def test_scenario_9_chained_obstacle_trap():
    """Chained lookahead jump with slide_landing_hazard=1.0 defers premature jump."""
    obs = _base_obs(cp=0.45)
    obs[15] = 1.0  # next_must_jump
    obs[30] = 0.67  # still room before entering cell+1
    obs[37] = 1.0  # slide_landing_hazard -> jumping now lands airborne on slide
    mask = compute_action_mask(obs)
    pos, hn = label_contrastive_actions(obs, mask)
    _assert_label_invariants(obs, pos, hn, mask)
    assert pos == [int(C.Action.NOOP)]
    assert int(C.Action.JUMP) in hn


def test_scenario_10_airborne_and_sliding_states():
    """Airborne and sliding states mask JUMP/SLIDE False and never emit them as positive."""
    obs_air = _base_obs(cp=0.2, on_ground=False)
    obs_air[1] = 1.0  # is_jumping
    obs_air[6] = 1.0  # over must_jump hole
    mask_air = compute_action_mask(obs_air)
    pos_air, hn_air = label_contrastive_actions(obs_air, mask_air)
    _assert_label_invariants(obs_air, pos_air, hn_air, mask_air)
    assert int(C.Action.JUMP) not in pos_air
    assert int(C.Action.SLIDE) not in pos_air

    obs_sl = _base_obs(cp=0.2, on_ground=True)
    obs_sl[2] = 1.0  # is_sliding
    obs_sl[7] = 1.0  # under must_slide beam
    mask_sl = compute_action_mask(obs_sl)
    pos_sl, hn_sl = label_contrastive_actions(obs_sl, mask_sl)
    _assert_label_invariants(obs_sl, pos_sl, hn_sl, mask_sl)
    assert int(C.Action.SLIDE) not in pos_sl
    assert int(C.Action.JUMP) not in pos_sl
