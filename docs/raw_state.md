# Raw State Analysis: Internal Environment Attributes & Debug Contract

**Document Version:** 1.0  
**Target Environment:** `templerun_rl.sim_env.TempleRunSimEnv` (`info["raw_state"]`)  
**Verified Source Code:** `TempleRun-RL/src/templerun_rl/sim_env.py` and `constants.py`  

---

## 1. Overview

While the neural policy receives only the normalized 39-dimensional observation vector, the simulator exposes the ground-truth internal game state through `info["raw_state"]`.

This internal state contains **46 attributes** representing continuous physics coordinates, track generation metadata, health timers, and reward signals.

Understanding the difference between the **raw state** (accessible during training and offline data generation) and the **observation vector** (accessible to the deployed policy during inference) is critical to avoiding **data leakage**.

---

## 2. Complete Inventory of Raw State Attributes

| Attribute Name | Python Dtype | Physical Units / Range | Exposed in 39-d Obs? | Role & Relationship to Other State Variables |
|---|:---:|---|:---:|---|
| `distance` | `float` | meters ($0.0 \to \infty$) | **No** (Leakage Risk) | True linear distance traveled. Ground truth objective for reward calculation (`reward = Δdist * 0.1`). Excluded from model to prevent non-stationary drift. |
| `score` | `int` | points ($0 \to \infty$) | **No** (Leakage Risk) | Raw game score; includes non-linear multiplier ramps. Excluded from model to avoid distribution shifts. |
| `velocity` | `float` | units/sec ($100.0 \to 210.0$) | **Yes** (Index 23) | Current forward speed. Governs jump arc distance ($\text{span} = \frac{v \cdot 0.8}{60.0}$ cells) and turn timing margins. |
| `lane` | `float` | lateral units ($-7.0 \to +7.0$) | **Yes** (Index 28) | Continuous lateral offset from track centerline. $-7.0$ (left wall), $0.0$ (center), $+7.0$ (right wall). |
| `cell_progress` | `float` | fraction of cell ($0.0 \to 1.0$) | **Yes** (Index 27) | Longitudinal position inside current 60-unit cell. Advances by $\frac{v \cdot \Delta t}{60.0}$ per step. |
| `path_type` | `int` | discrete enum ($0 \to 37$) | **Yes** (Index 24, Coarse) | Structural cell type (straights, turns, holes, narrows, crevasses). Mapped into 5 stable coarse bins in observation. |
| `path_level` | `int` | discrete tier ($1 \to 4$) | **Yes** (Index 25) | Altitude tier (1: low, 2: mid, 3: high). |
| `facing` | `int` | discrete enum ($1 \to 4$) | **Yes** (Index 26) | Cardinal orientation: 1: North, 2: East, 3: South, 4: West. Rotates by $\pm 1 \pmod 4$ on executed turns. |
| `is_dead` | `bool` | $\{0, 1\}$ | **Yes** (Index 0) | True if runner died during the current tick. Signals episode termination. |
| `is_game_over` | `bool` | $\{0, 1\}$ | **Yes** (Index 8) | True if terminal game-over screen is reached. |
| `is_jumping` | `bool` | $\{0, 1\}$ | **Yes** (Index 1) | Active during the 0.8s parabolic jump trajectory. |
| `is_sliding` | `bool` | $\{0, 1\}$ | **Yes** (Index 2) | Active during the slide crouch animation. |
| `is_on_ground` | `bool` | $\{0, 1\}$ | **Yes** (Index 3) | $\neg \text{is\_jumping}$. Required for taking off a jump. |
| `is_strafing` | `bool` | $\{0, 1\}$ | **Yes** (Index 5) | True if lateral position is gliding toward $\text{lat\_target}$. |
| `is_stumbling` | `bool` | $\{0, 1\}$ | **Yes** (Index 4) | Active if player clipped a wall or barrier. Velocity drops by $15\%$. |
| `stumble_count` | `int` | count ($0 \to \infty$) | **No** (Debug Only) | Cumulative stumbles in current episode. |
| `stumble_kill_timer`| `float` | seconds ($0.0 \to 2.0$) | **No** (Internal Timer) | Two-strike rule timer: a 2nd stumble before timer decays to 0 causes instant death. |
| `must_jump` | `bool` | $\{0, 1\}$ | **Yes** (Index 6) | Active if current cell has a low barrier or gap. |
| `must_slide` | `bool` | $\{0, 1\}$ | **Yes** (Index 7) | Active if current cell has a high flame tower or obstacle. |
| `can_turn_left` | `bool` | $\{0, 1\}$ | **Yes** (Index 9) | True junction affordance to turn 90° left. |
| `can_turn_right` | `bool` | $\{0, 1\}$ | **Yes** (Index 10) | True junction affordance to turn 90° right. |
| `is_turn` | `bool` | $\{0, 1\}$ | **Yes** (Index 11) | Current cell is a junction turn cell. |
| `next_is_turn` | `bool` | $\{0, 1\}$ | **Yes** (Index 12) | Lookahead: cell $+1$ is a junction turn cell. |
| `next_can_turn_left`| `bool` | $\{0, 1\}$ | **Yes** (Index 13) | Lookahead: cell $+1$ permits left turn. |
| `next_can_turn_right`| `bool`| $\{0, 1\}$ | **Yes** (Index 14) | Lookahead: cell $+1$ permits right turn. |
| `next_must_jump` | `bool` | $\{0, 1\}$ | **Yes** (Index 15) | Lookahead: cell $+1$ obstacle requires jump. |
| `next_must_slide` | `bool` | $\{0, 1\}$ | **Yes** (Index 16) | Lookahead: cell $+1$ obstacle requires slide. |
| `next_wide_gap` | `bool` | $\{0, 1\}$ | **Yes** (Index 17) | Lookahead: cell $+1$ is a double-length gap. |
| `next_ground_change_higher`| `bool` | $\{0, 1\}$ | **Yes** (Index 18) | Lookahead: cell $+1$ elevates to higher tier (step-up crevasse). |
| `next2_must_jump` | `bool` | $\{0, 1\}$ | **Yes** (Index 19) | Lookahead: cell $+2$ obstacle requires jump. |
| `next2_must_slide` | `bool` | $\{0, 1\}$ | **Yes** (Index 20) | Lookahead: cell $+2$ obstacle requires slide. |
| `next3_must_jump` | `bool` | $\{0, 1\}$ | **Yes** (Index 21) | Lookahead: cell $+3$ obstacle requires jump. |
| `next3_must_slide` | `bool` | $\{0, 1\}$ | **Yes** (Index 22) | Lookahead: cell $+3$ obstacle requires slide. |
| `next_path_level` | `int` | discrete tier ($1 \to 4$) | **Yes** (Index 32) | Lookahead altitude for cell $+1$. |
| `next2_path_level`| `int` | discrete tier ($1 \to 4$) | **Yes** (Index 33) | Lookahead altitude for cell $+2$. |
| `narrow_target_lane`| `None` / `int` | $\{-1, 0, 1\}$ | **Yes** (Index 29) | Target lane for coming narrow strip ($-1$: left, $0$: center, $+1$: right). |
| `next2_narrow_lane`| `None` / `int` | $\{-1, 0, 1\}$ | **Yes** (Index 34) | Target lane for 2-ahead narrow strip. |
| `dist_next_must_jump`| `float` | cells ($0.0 \to 6.0$) | **No** (Unused Horizon) | Unnormalized continuous distance to nearest jump obstacle. |
| `dist_next_must_slide`| `float`| cells ($0.0 \to 6.0$) | **No** (Unused Horizon) | Unnormalized continuous distance to nearest slide obstacle. |
| `soft_stepdown` | `bool` | $\{0, 1\}$ | **No** (Internal Geometry) | Drop in ground height without an intervening void. |
| `next_soft_stepdown`| `bool`| $\{0, 1\}$ | **No** (Internal Geometry) | Upcoming drop in ground height without crevasse. |
| `has_invincibility`| `bool` | $\{0, 1\}$ | **No** (Dead Powerup) | Powerup flag; rate is 0 on physical device and simulator. |
| `has_angel_wings`| `bool` | $\{0, 1\}$ | **No** (Dead Powerup) | Powerup flag; unused in competitive play. |
| `has_vacuum` | `bool` | $\{0, 1\}$ | **No** (Dead Powerup) | Powerup flag; unused in competitive play. |
| `has_boost` | `bool` | $\{0, 1\}$ | **No** (Dead Powerup) | Powerup flag; unused in competitive play. |
| `is_mega_boost` | `bool` | $\{0, 1\}$ | **No** (Dead Powerup) | Powerup flag; unused in competitive play. |

---

## 3. Data Leakage Prevention Guidelines

To maintain rigorous scientific standards and ensure sim-to-real transferability:

1. **Strict Feature Separation:** The System 1 neural model ($f_\theta(s)$) MUST ONLY receive the 39 features in `obs`. It must never receive `info["raw_state"]` as input.
2. **Ground-Truth Evaluation:** `info["raw_state"]` attributes (especially `distance`, `stumble_count`, `velocity`, `death_type`) are stored in dataset logs solely for:
   - Calculating ground truth reward and survival metrics.
   - Diagnosing collision failure modes.
   - Constructing contrastive positive/negative labels in offline dataset generation.
3. **Dataset Schema Isolation:** In serialized Parquet datasets, columns are cleanly separated into:
   - `obs_0` through `obs_38` (model input features).
   - `raw_*` (metadata and diagnostic ground-truth labels).
   - `action_mask` (boolean array of physically valid actions).
   - `executed_action` and `reward`.
