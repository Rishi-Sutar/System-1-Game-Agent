# Contrastive Dataset Design & Action Labeling Strategy

**Document Version:** 1.0  
**Target Architecture:** System 1 Dual-Encoder Decision Model  
**Formulation:** InfoNCE / Contrastive Language Model (CLM) Framework  

---

## 1. Overview and Core Research Challenge

Our System 1 neural model evaluates the compatibility between a given game state $s$ and candidate actions $a \in \mathcal{A} = \{0, 1, \dots, 6\}$ via dual encoders:
$$\text{score}(s, a) = \frac{\mathbf{z}_s \cdot \mathbf{z}_a}{\tau}, \quad \mathbf{z}_s = \frac{\text{StateHead}(s)}{\|\text{StateHead}(s)\|_2}, \quad \mathbf{z}_a = \frac{\text{ActionHead}(a)}{\|\text{ActionHead}(a)\|_2}$$

A naive imitation learning formulation assumes that in each state, **only the single action executed by an expert policy is positive, and all other candidate actions are negative**.

In dynamic game simulation, this assumption is fundamentally flawed:
1. **Multi-Positive Situations:** On a clear track, `NOOP`, mild `STRAFE_LEFT`, and mild `STRAFE_RIGHT` are all completely safe and valid. Penalizing lateral strafing on an open track forces artificial over-rigidity.
2. **Action Ambiguity & Timing Windows:** When an obstacle is 1–2 cells away, jumping on frame $t$ or frame $t+1$ may both yield safe clearance.
3. **Hard Negatives:** Certain actions are catastrophically fatal (e.g. jumping on a fire trap, sliding into a crevasse, or turning the wrong direction at a junction). Distinguishing near-miss errors from obvious mistakes is crucial for robust policy learning.

To address this, our dataset design introduces a **Multi-Tiered Contrastive Action Taxonomy** backed by simulator counterfactual verification.

---

## 2. Multi-Tiered Action Taxonomy

For any observed state $s$, candidate actions are partitioned into four distinct tiers:

```mermaid
flowchart TD
    A["All Actions a in {0, ..., 6}"] --> V{"Physically Valid?"}
    V -- No --> T4["Tier 4: Invalid Actions (Masked Out)"]
    V -- Yes --> S{"Simulation Outcome"}
    S -- "Immediate Death or Stumble" --> T3["Tier 3: Hard Negatives (Fatal Mistakes)"]
    S -- "Safe, Non-Optimal" --> T2["Tier 2: Soft / Tolerated Alternatives"]
    S -- "Optimal Hazard Clearance / Progress" --> T1["Tier 1: Positive Actions (Expert Targets)"]
```

### Tier 1: Optimal Positive Actions ($\mathcal{A}^+$)
State-action pairs that actively resolve imminent hazards, navigate mandatory junctions, or maintain optimal centerline progress:
- **Mandatory Turns:** At an active junction (`is_turn == 1`), the permitted turn direction (`TURN_LEFT` if `can_turn_left`, `TURN_RIGHT` if `can_turn_right`).
- **Immediate Obstacle Clearance:** `JUMP` when `must_jump == 1` and grounded; `SLIDE` when `must_slide == 1` and grounded.
- **Narrow Bridge Trajectory:** `STRAFE_LEFT` / `STRAFE_RIGHT` aligning the runner toward `narrow_target_lane`.
- **Nominal Forward Progress:** `NOOP` during obstacle-free straight sections.

### Tier 2: Safe / Neutral Alternatives ($\mathcal{A}^{\text{safe}}$)
Actions that differ from the primary expert choice but do not compromise survival:
- During a clear straight, minor strafing within lane bounds $[-4.0, +4.0]$ is completely safe.
- Initiating a jump early during a clear straight without upcoming low-hanging trees.
- **Rule:** Tier 2 actions are **never penalized as negative examples**. In multi-positive contrastive loss, they receive neutral or positive weights.

### Tier 3: Hard Negatives ($\mathcal{A}^{\text{hard-}}$)
Plausible-looking candidate actions that trigger catastrophic failure or severe penalties:
- **Slide vs Jump Inversion:** Commanding `SLIDE` when a hole/crevasse (`must_jump`) is present $\to$ fatal fall.
- **Jump vs Slide Inversion:** Commanding `JUMP` when a flame jet (`must_slide`) is present $\to$ fatal mid-air burn.
- **Wrong Turn Direction:** Commanding `TURN_LEFT` at a junction where only `can_turn_right` is valid $\to$ fatal fall off the path edge.
- **Turn on Straight Path:** Commanding `TURN_LEFT` or `TURN_RIGHT` when `is_turn == 0` $\to$ violent stumble into wall or fatal off-path trajectory.
- **Inactivity Trap:** Maintaining `NOOP` when an immediate hazard requires active avoidance $\to$ fatal collision.
- **Chained Trap Jump:** Commanding `JUMP` over obstacle 1 when `slide_landing_hazard == 1.0` (landing arc lands directly into a flame trap).

### Tier 4: Physically Invalid Actions ($\mathcal{A}^{\text{invalid}}$)
Actions that violate the physical rules of the simulation:
- Commanding `JUMP` while already airborne (`is_jumping == 1`) or crouched (`is_sliding == 1`).
- Commanding `SLIDE` while airborne.
- Commanding `STRAFE_LEFT` when hard-pinned against the left wall boundary.
- **Handling:** Filtered out via the boolean action mask $M(s, a)$. The model is trained to assign zero probability to masked actions.

---

## 3. Mathematical Formulation: Multi-Positive InfoNCE

Let $s_i$ be a training state observation, $\mathcal{A}^+(s_i)$ be the set of verified positive actions, and $\mathcal{A}^-(s_i)$ be the set of valid negative actions.

The multi-positive contrastive loss is defined as:
$$\mathcal{L}_{\text{InfoNCE}}(s_i) = - \frac{1}{|\mathcal{A}^+(s_i)|} \sum_{a^+ \in \mathcal{A}^+(s_i)} \log \frac{\exp\left(\frac{\mathbf{z}_{s_i} \cdot \mathbf{z}_{a^+}}{\tau}\right)}{\sum_{a \in \mathcal{A}^+(s_i) \cup \mathcal{A}^-(s_i)} \exp\left(\frac{\mathbf{z}_{s_i} \cdot \mathbf{z}_a}{\tau}\right)}$$

To emphasize hard negatives, a weighted margin term is incorporated for critical mistakes $a^- \in \mathcal{A}^{\text{hard-}}$:
$$\mathcal{L}_{\text{HardNeg}}(s_i) = \sum_{a^+ \in \mathcal{A}^+} \sum_{a^- \in \mathcal{A}^{\text{hard-}}} \max\left(0, \gamma - \left(\frac{\mathbf{z}_{s_i} \cdot \mathbf{z}_{a^+}}{\tau} - \frac{\mathbf{z}_{s_i} \cdot \mathbf{z}_{a^-}}{\tau}\right)\right)$$
where $\gamma > 0$ enforces a minimum separation margin between optimal actions and fatal mistakes.

---

## 4. Counterfactual Verification Protocol

To generate high-fidelity contrastive datasets:
1. At each visited state $s_t$, the simulator snapshot is frozen or cloned.
2. For each candidate action $a \in \{0, \dots, 6\}$:
   - Check physical validity via `compute_action_mask(s_t)`. If invalid, assign to Tier 4.
   - Execute a 1-step test branch in the simulator.
   - If `terminated == True` or `is_stumbling == True`, assign to Tier 3 (Hard Negative).
   - If `next_must_jump` or `next_must_slide` are cleared with positive reward, assign to Tier 1 (Positive).
   - If the state remains safe and uncompromised, assign to Tier 2 (Safe Alternative).
3. The resulting labels $(\mathcal{A}^+, \mathcal{A}^{\text{hard-}}, \mathcal{A}^{\text{mask}})$ are serialized alongside the observation.

---

## 5. Dataset Schema (Parquet Format)

```text
sample_dataset.parquet
├── episode_id         : int64
├── step               : int64
├── policy_type        : string
├── action             : int32 (executed action)
├── action_name        : string
├── action_mask        : list<boolean> (length 7)
├── positive_actions   : list<int32> (Tier 1 actions)
├── hard_negatives     : list<int32> (Tier 3 actions)
├── reward             : float64
├── terminated         : boolean
├── truncated          : boolean
├── outcome            : string
├── obs                : list<float32> (length 39)
├── next_obs           : list<float32> (length 39)
├── raw_distance       : float64
├── raw_velocity       : float64
├── raw_lane           : float64
├── raw_cell_progress  : float64
├── raw_path_type      : int64
└── raw_stumble_count  : int64
```
