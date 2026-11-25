# Observation Space Specification: 39-Dimensional Feature Vector

**Document Version:** 1.0  
**Target Environment:** `templerun_rl.sim_env.TempleRunSimEnv` (`Box(0.0, 1.0, (39,), float32)`)  
**Verified Source Code:** `TempleRun-RL/src/templerun_rl/obs.py` and `constants.py`  

---

## 1. Overview and Design Philosophy

The observation space is a continuous 39-dimensional vector $\mathbf{x} \in [0.0, 1.0]^{39}$ encoded via `templerun_rl.obs.state_to_obs(state)`.

It is engineered to provide the decision agent with:
1. **Immediate Kinematic State:** Ground contact, airborne jump state, slide state, and lateral velocity.
2. **Immediate Hazard Triggers:** Whether an obstacle at the current cell mandates a jump or slide.
3. **Multi-Cell Lookahead (Anticipation):** Lookahead up to 3 cells ahead for jumps and slides, plus junction flags, enabling the agent to anticipate hazards before entering the obstacle cell.
4. **Predictive Geometry Cues:** Dimensionless indicators that collapse velocity-dependent physics into normalized scalar cues (`predicted_landing`, `predicted_jump`, `landing_hazard`, `slide_landing_hazard`, `landing_margin`).
5. **Lateral & Lane Steering Cues:** Continuous lateral position and narrow strip guidance.

Raw game score is intentionally **excluded** from the observation vector because score accumulates monotonically and varies with challenge multipliers, which would destabilize neural network inputs.

---

## 2. Complete 39-Feature Breakdown

| Index | Feature Name | Dtype | Min | Max | Normalization Method | Dynamics | Semantics & Effect on Decision Making |
|:---:|---|:---:|:---:|:---:|---|:---:|---|
| **0** | `is_dead` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | `1.0` if runner has died this tick; episode terminal state. When 1.0, actions have no effect. |
| **1** | `is_jumping` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | `1.0` if runner is airborne in a jump arc. When active, subsequent JUMP or SLIDE commands are dropped by the physics engine. |
| **2** | `is_sliding` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | `1.0` if runner is currently crouching/sliding. While active, JUMP commands are blocked. |
| **3** | `is_on_ground` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | `1.0` if runner feet are in contact with the track surface. Required precondition for valid JUMP takeoff. |
| **4** | `is_stumbling` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | `1.0` if runner recently clipped a wall or obstacle. A second stumble within `stumble_kill_window` (2.0s) triggers instant death. Requires conservative play. |
| **5** | `is_strafing` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | `1.0` if lateral position is actively gliding toward a commanded lane. Note: jumping during active strafing has a high refusal rate (56%). |
| **6** | `must_jump` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | Immediate low barrier, crevasse, or hole in the current cell. Mandates `JUMP` unless already airborne over the hazard. |
| **7** | `must_slide` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | Immediate high obstacle (fire trap, high tree limb) in current cell. Mandates `SLIDE`; jumping into a slide hazard causes fatal collision. |
| **8** | `is_game_over` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | `1.0` if game over screen has registered. Terminal indicator. |
| **9** | `can_turn_left` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | True junction turn affordance to the left. Critical precondition for `TURN_LEFT`; turning left when 0 causes fatal fall off the track. |
| **10** | `can_turn_right` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | True junction turn affordance to the right. Critical precondition for `TURN_RIGHT`; turning right when 0 causes fatal fall off the track. |
| **11** | `is_turn` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Dynamic | Current cell is an active junction. Flash trigger for executing turns. |
| **12** | `next_is_turn` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Quasi-static | Lookahead +1 cell: next cell is a junction. Alerts agent to center itself laterally and prepare turn timing. |
| **13** | `next_can_turn_left` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Quasi-static | Lookahead +1 cell: left turn will be available at next junction. |
| **14** | `next_can_turn_right` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Quasi-static | Lookahead +1 cell: right turn will be available at next junction. |
| **15** | `next_must_jump` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Quasi-static | Lookahead +1 cell: obstacle requires jump. Primary trigger to time takeoff before entering the cell. |
| **16** | `next_must_slide` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Quasi-static | Lookahead +1 cell: obstacle requires slide. Essential for pre-sliding before flame towers or high arches. |
| **17** | `next_wide_gap` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Quasi-static | Lookahead +1 cell is a 2-cell wide crevasse. Requires taking off late on the approach cell to clear the full void span. |
| **18** | `next_ground_change_higher` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Quasi-static | Next cell steps up in altitude (step-up crevasse). Triggers the `predicted_jump` calculation to time apex over the raised ledge. |
| **19** | `next2_must_jump` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Quasi-static | Lookahead +2 cells: obstacle requires jump. Used to prevent jumping into chained hazards. |
| **20** | `next2_must_slide` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Quasi-static | Lookahead +2 cells: obstacle requires slide. Prevents fatal compound traps where a jump lands airborne directly into a slide hazard. |
| **21** | `next3_must_jump` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Quasi-static | Lookahead +3 cells: obstacle requires jump. Extends horizon beyond single jump span (~2.8 cells at top speed). |
| **22** | `next3_must_slide` | `float32` | 0.0 | 1.0 | Boolean $\{0, 1\}$ | Quasi-static | Lookahead +3 cells: obstacle requires slide. |
| **23** | `velocity` | `float32` | 0.0 | 1.0 | $\text{clip}\left(\frac{v - 100.0}{220.0 - 100.0}, 0, 1\right)$ | Dynamic | Runner forward speed. Scales jump arc length, turn deadlines, and reaction windows. |
| **24** | `path_type` | `float32` | 0.0 | 0.83 | Coarse category: straight: 0.16, junction: 0.33, hole/tree: 0.50, narrow: 0.66, crevasse: 0.83 | Quasi-static | Structural track cell classification; provides coarse context without device enum drift. |
| **25** | `path_level` | `float32` | 0.0 | 1.0 | $\frac{\text{level}}{4.0}$ | Quasi-static | Current track altitude tier (1: low, 2: mid, 3: high). |
| **26** | `facing` | `float32` | 0.0 | 1.0 | $\frac{\text{direction}}{4.0}$ | Dynamic | Cardinal facing direction (1: North, 2: East, 3: South, 4: West). Rotates upon executing 90° turns. |
| **27** | `cell_progress` | `float32` | 0.0 | 1.0 | $\text{clip}(cp, 0.0, 1.0)$ | Dynamic | Longitudinal progress along current cell ($0.0 \to 1.0$). Critical for fine timing of jumps and turns. |
| **28** | `lane` | `float32` | 0.0 | 1.0 | $\text{clip}\left(\frac{\text{lane} - (-8.0)}{8.0 - (-8.0)}, 0, 1\right)$ | Dynamic | Continuous lateral position ($[-7.0, +7.0]$). Center $= 0.50$, Left wall $\approx 0.06$, Right wall $\approx 0.94$. |
| **29** | `narrow_target_lane` | `float32` | 0.0 | 1.0 | Safe lane ($-1, 0, 1$) mapped to lateral units ($-4.5, 0, +4.5$) and normalized | Quasi-static | Target lane for upcoming narrow bridge. Comparison with `lane` dictates whether `STRAFE_LEFT` or `STRAFE_RIGHT` is mandatory. |
| **30** | `predicted_landing` | `float32` | 0.0 | 1.0 | $\text{clip}(cp + \frac{0.1}{60} \cdot v, 0, 1)$ | Dynamic | Projected longitudinal landing position if a turn is commanded now (accounts for 100ms execution latency). Target $\approx 0.44$. |
| **31** | `predicted_jump` | `float32` | 0.0 | 1.0 | $\text{clip}\left(\frac{(2.0 - cp) - 0.5 \cdot \text{span} + 0.5}{2.0}, 0, 1\right)$ | Dynamic | Distance to ideal takeoff for step-up crevasse. Sentinel $= 1.0$ when no crevasse ahead; decreases toward $0.25$ ("JUMP NOW"). |
| **32** | `next_path_level` | `float32` | 0.0 | 1.0 | $\frac{\text{level}_{+1}}{4.0}$ | Quasi-static | Lookahead altitude for cell +1. Difference indicates elevation change. |
| **33** | `next2_path_level` | `float32` | 0.0 | 1.0 | $\frac{\text{level}_{+2}}{4.0}$ | Quasi-static | Lookahead altitude for cell +2. Sign of $(\text{level}_{+2} - \text{level})$ determines step-up vs step-down crevasse. |
| **34** | `next2_narrow_lane` | `float32` | 0.0 | 1.0 | 2-cell ahead narrow target mapped via `narrow_lane_to_obs` | Quasi-static | Enables mid-air lateral tilting before landing onto a narrow strip. |
| **35** | `predicted_turn` | `float32` | 0.0 | 1.0 | Normalized margin to turn consume deadline | Dynamic | $1.0$ on approach cell (safe buffered swipe); decays across junction cell toward $0.0$ at the deadline. $0.0$ if no junction. |
| **36** | `landing_hazard` | `float32` | 0.0 | 1.0 | Ternary: $0.0$ (clear), $1.0$ (hazard), $0.5$ (horizon limit) | Dynamic | Evaluates where current jump arc lands: $1.0$ indicates landing on a must-jump obstacle. |
| **37** | `slide_landing_hazard` | `float32` | 0.0 | 1.0 | Ternary: $0.0$ (clear), $1.0$ (slide trap), $0.5$ (horizon limit) | Dynamic | Evaluates whether jump arc lands on a must-slide obstacle (unrecoverable mid-air death). Flags JUMP as fatal. |
| **38** | `landing_margin` | `float32` | 0.0 | 1.0 | $\text{clip}\left(\frac{\text{landing} - \text{nearest\_hazard} + 1.0}{4.0}, 0, 1\right)$ | Dynamic | Signed distance from landing point to nearest must-jump hazard. $1.0$ indicates completely clear path. |

---

## 3. Structural Dynamics & Sensor Categorization

- **Dynamic Features (19 features):** Change every simulation step as the player moves, accelerates, or enters airborne/slide states (e.g., `cell_progress`, `lane`, `velocity`, `predicted_landing`, `predicted_turn`).
- **Quasi-Static Features (20 features):** Retain constant values across the length of a track cell ($60.0$ units) and step discontinuously when crossing into a new cell (e.g., `path_type`, `path_level`, `next_must_jump`, `next_wide_gap`, `narrow_target_lane`).

This combination allows our System 1 model to combine global topological context with fine-grained millisecond timing.
