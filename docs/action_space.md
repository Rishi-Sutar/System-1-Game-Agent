# Action Space Analysis & Control Mechanics

**Document Version:** 1.0  
**Target Environment:** `templerun_rl.sim_env.TempleRunSimEnv` (`Discrete(7)`)  
**Verified Source Code:** `TempleRun-RL/src/templerun_rl/constants.py` and `sim_env.py`  

---

## 1. Overview

The action space consists of 7 discrete actions, indexed $0$ through $6$.

In Temple Run, actions represent physical tilt commands, jump launches, crouch slides, and junction turns. Each action triggers a specific kinematic state transition and possesses strict physical preconditions.

Actions outside this range ($7, 8, 9$) are reserved exclusively for UI lifecycle management (`RESTART`, `RUN_AGAIN`, `PLAY_FROM_MENU`) and must never be emitted by the policy.

---

## 2. Comprehensive Action Analysis

### Action 0: `STRAFE_LEFT`
- **Action ID:** `0`
- **Name:** `STRAFE_LEFT` (Tilt Steer Left)
- **Preconditions:** Runner is not already hard-pinned against the left wall (`lane > -lane_edge`).
- **Physical Effect:** Commands a lateral target $\text{lat\_cmd} = -7.0$ (left edge). The runner's lateral position glides toward the left with first-order exponential lag:
  $$\Delta \text{lane} = (\text{lat\_cmd} - \text{lane}) \cdot (1 - e^{-\Delta t / \tau_{\text{lat}}})$$
  where $\tau_{\text{lat}} \approx 0.169\text{ s}$.
- **Expected State Transition:** `lane` decreases; `is_strafing` becomes `True`.
- **Invalid-Action Behavior:** If executed while already at or beyond the left boundary ($|\text{lane}| > 7.0$), causes a wall collision $\to$ `_stumble()`. Velocity decreases by $15\%$, and `stumble_count` increments.
- **Potential Risks:** Over-tilting causes stumbles. A second stumble within $2.0\text{ s}$ is immediately fatal. Furthermore, attempting a jump during active lateral movement has a $56\%$ refusal rate.

---

### Action 1: `STRAFE_RIGHT`
- **Action ID:** `1`
- **Name:** `STRAFE_RIGHT` (Tilt Steer Right)
- **Preconditions:** Runner is not already hard-pinned against the right wall (`lane < +lane_edge`).
- **Physical Effect:** Commands a lateral target $\text{lat\_cmd} = +7.0$ (right edge). Lateral position glides toward the right with the same first-order lag constant.
- **Expected State Transition:** `lane` increases; `is_strafing` becomes `True`.
- **Invalid-Action Behavior:** If executed while already at or beyond the right wall boundary ($|\text{lane}| > 7.0$), causes a wall collision $\to$ `_stumble()`.
- **Potential Risks:** Symmetric to `STRAFE_LEFT`.

---

### Action 2: `JUMP`
- **Action ID:** `2`
- **Name:** `JUMP` (Vertical Leap)
- **Preconditions:**
  - Runner is grounded: `is_on_ground == True` (`_jump_t <= 0.0`).
  - Runner is not sliding: `is_sliding == False` (`_slide_t <= 0.0`).
  - Runner is not actively gliding into a wall ($|\text{target} - \text{lane}| \le 1.8$).
  - Runner has not crossed past the solid lip of a crevasse ($cp \le 0.20$ if on a gap).
- **Physical Effect:** Launches the runner into a parabolic aerial trajectory with fixed airtime $\text{duration} = 0.8\text{ s}$. Spans a forward distance of:
  $$\text{span} = \frac{v \cdot 0.8}{60.0} \quad \text{cells}$$
- **Expected State Transition:** `is_jumping` becomes `True`; `is_on_ground` becomes `False`; aerial timer counts down from $0.8\text{ s}$.
- **Invalid-Action Behavior:** If commanded while already airborne or sliding, the input is safely ignored by the simulator (a held press is bookkept for touchdown).
- **Potential Risks:**
  - **Compound Hazard Trap:** If cell $+1$ requires a jump and cell $+2$ contains a flame tower (slide hazard), jumping too early lands the runner airborne inside the flame cell, resulting in an unpreventable mid-air death.
  - **Early Crevasse Leap:** Jumping prematurely before a step-up crevasse causes the trajectory apex to fall short, clipping the raised stone ledge (DeathType 4: Ledge).

---

### Action 3: `SLIDE`
- **Action ID:** `3`
- **Name:** `SLIDE` (Crouch / Low Duck)
- **Preconditions:**
  - Runner is grounded: `is_on_ground == True`.
  - Runner is not jumping: `is_jumping == False`.
  - Runner is not already in an active slide: `is_sliding == False`.
- **Physical Effect:** Lowers the runner's collision bounding box for `slide_duration` (typically $0.8\text{ s}$ or until manual recovery). Clears high barriers, tree arches, and fire jet traps.
- **Expected State Transition:** `is_sliding` becomes `True`; `is_jumping` remains `False`.
- **Invalid-Action Behavior:** If commanded while airborne, the action is discarded. You cannot initiate a slide while in mid-air.
- **Potential Risks:** Executing a slide before a low hurdle or crevasse prevents jumping, guaranteeing a fatal collision.

---

### Action 4: `TURN_LEFT`
- **Action ID:** `4`
- **Name:** `TURN_LEFT` (90° Left Turn)
- **Preconditions:**
  - Runner is currently positioned on an active junction cell: `is_turn == True`.
  - The junction permits a left exit: `can_turn_left == True`.
  - Lateral position is sufficiently centered ($|\text{lane}| \le 4.0$).
  - Not in post-turn linger (`_post_turn_linger <= 0.0`).
- **Physical Effect:** Rotates cardinal orientation 90° counter-clockwise:
  $$\text{facing} = (\text{facing} - 1) \pmod 4$$
  Rotates runner lateral carry and aligns track coordinate frame to the new branch.
- **Expected State Transition:** `facing` updates; `is_turn` clears as player exits junction; `cell_progress` resets to entry of the new segment.
- **Invalid-Action Behavior:**
  - Turning when `can_turn_left == False` on a junction causes the runner to run off the track edge into the abyss (DeathType 2: Fall).
  - Turning on a straight path (`is_turn == False`) results in a severe stumble into the side wall.
  - Turning while severely off-center ($|\text{lane}| > 4.0$) throws the runner off the new path edge.
- **Potential Risks:** Spamming turns at a junction causes double-turn over-rotation and instant death.

---

### Action 5: `TURN_RIGHT`
- **Action ID:** `5`
- **Name:** `TURN_RIGHT` (90° Right Turn)
- **Preconditions:**
  - `is_turn == True`.
  - `can_turn_right == True`.
  - Lateral position centered ($|\text{lane}| \le 4.0$).
- **Physical Effect:** Rotates cardinal orientation 90° clockwise:
  $$\text{facing} = (\text{facing} + 1) \pmod 4$$
- **Expected State Transition:** `facing` updates clockwise; track aligns to right branch.
- **Invalid-Action Behavior:** Symmetric to `TURN_LEFT`.
- **Potential Risks:** Symmetric to `TURN_LEFT`.

---

### Action 6: `NOOP`
- **Action ID:** `6`
- **Name:** `NOOP` (Neutral / Level Phone)
- **Preconditions:** Always valid. None.
- **Physical Effect:** Levels the phone ($\text{lat\_cmd} = 0.0$). Allows continuous lateral position to gently recenter toward track centerline ($0.0$).
- **Expected State Transition:** Lateral offset decays toward zero; ongoing jump or slide timers continue countdown.
- **Invalid-Action Behavior:** None.
- **Potential Risks:** Maintaining NOOP when an obstacle or junction requires action leads to guaranteed collision or fall.

---

## 3. Action Masking Specification

To prevent our System 1 model from emitting physically impossible actions, an explicit binary mask $\mathbf{m}(s) \in \{0, 1\}^7$ is derived from the observation state:

```python
def compute_action_mask(obs: np.ndarray) -> np.ndarray:
    mask = np.ones(7, dtype=bool)
    
    # Extract kinematic flags
    is_jumping = bool(obs[1] > 0.5)
    is_sliding = bool(obs[2] > 0.5)
    is_on_ground = bool(obs[3] > 0.5)
    can_turn_left = bool(obs[9] > 0.5)
    can_turn_right = bool(obs[10] > 0.5)
    is_turn = bool(obs[11] > 0.5)
    lane_norm = obs[28]  # 0.5 is center, 0.06 is left wall, 0.94 is right wall
    
    # 1. JUMP precondition: must be grounded and not sliding
    if is_jumping or is_sliding or not is_on_ground:
        mask[2] = False  # JUMP invalid
        
    # 2. SLIDE precondition: must be grounded and not jumping
    if is_jumping or is_sliding:
        mask[3] = False  # SLIDE invalid
        
    # 3. TURN preconditions: must be at junction with valid branch
    if not is_turn or not can_turn_left:
        mask[4] = False  # TURN_LEFT invalid
        
    if not is_turn or not can_turn_right:
        mask[5] = False  # TURN_RIGHT invalid
        
    # 4. STRAFE bounds: avoid strafing into walls
    if lane_norm <= 0.08:
        mask[0] = False  # STRAFE_LEFT invalid (pinned against left wall)
    if lane_norm >= 0.92:
        mask[1] = False  # STRAFE_RIGHT invalid (pinned against right wall)
        
    # 5. NOOP is always physically valid
    mask[6] = True
    
    return mask
```
