# Dataset Analysis & Quality Audit Report

**Dataset Path:** `data\processed\sample_dataset.parquet`  
**Total Transitions:** 1,204  
**Total Episodes:** 15  
**Mean Episode Length:** 80.3 steps (Median: 62.0, Max: 192)  
**Mean Survival Distance:** 117.9m (Median: 90.9m, Max: 294.6m)  

---

## 1. Data Integrity and Health Check

- **Missing / Null Values:** `0` (Zero missing data across all feature vectors).
- **Unique Observation States:** `751` / `1,204` (62.4% unique states).
- **Duplicate Observations:** `453` (37.6% state repetition, expected during stationary NOOP sequences).
- **Action Mask Adherence:** `99.00%` of actions satisfied physical validity constraints at execution time.

---

## 2. Action Distribution & Policy Behavior

| Action ID | Action Name | Step Count | Proportion |
|:---:|---|:---:|:---:|
| `0` | `STRAFE_LEFT` | `100` | `8.31%` |
| `1` | `STRAFE_RIGHT` | `103` | `8.55%` |
| `2` | `JUMP` | `54` | `4.49%` |
| `3` | `SLIDE` | `22` | `1.83%` |
| `4` | `TURN_LEFT` | `6` | `0.50%` |
| `5` | `TURN_RIGHT` | `9` | `0.75%` |
| `6` | `NOOP` | `910` | `75.58%` |

![Action Distribution](figures/action_distribution.png)

---

## 3. Episode Outcomes & Survival Metrics

- **Total Cumulative Rewards:** Mean `10.26` (Min: `2.84`, Max: `27.93`).
- **Outcome Breakdown:**
  - **died:** `15` episodes (100.0%)

![Episode Distances](figures/episode_distances.png)

---

## 4. Feature Coverage & Spatial Cues (First 15 Features)

| Index | Feature Name | Mean | Std | Min | Max | Sparsity (% zeros) |
|:---:|---|:---:|:---:|:---:|:---:|:---:|
| `0` | `is_dead` | `0.000` | `0.000` | `0.0` | `0.0` | `100.0%` |
| `1` | `is_jumping` | `0.220` | `0.414` | `0.0` | `1.0` | `78.0%` |
| `2` | `is_sliding` | `0.118` | `0.323` | `0.0` | `1.0` | `88.2%` |
| `3` | `is_on_ground` | `0.780` | `0.414` | `0.0` | `1.0` | `22.0%` |
| `4` | `is_stumbling` | `0.007` | `0.086` | `0.0` | `1.0` | `99.3%` |
| `5` | `is_strafing` | `0.262` | `0.440` | `0.0` | `1.0` | `73.8%` |
| `6` | `must_jump` | `0.103` | `0.304` | `0.0` | `1.0` | `89.7%` |
| `7` | `must_slide` | `0.000` | `0.000` | `0.0` | `0.0` | `100.0%` |
| `8` | `is_game_over` | `0.000` | `0.000` | `0.0` | `0.0` | `100.0%` |
| `9` | `can_turn_left` | `0.005` | `0.070` | `0.0` | `1.0` | `99.5%` |
| `10` | `can_turn_right` | `0.003` | `0.058` | `0.0` | `1.0` | `99.7%` |
| `11` | `is_turn` | `0.007` | `0.081` | `0.0` | `1.0` | `99.3%` |
| `12` | `next_is_turn` | `0.037` | `0.188` | `0.0` | `1.0` | `96.3%` |
| `13` | `next_can_turn_left` | `0.027` | `0.161` | `0.0` | `1.0` | `97.3%` |
| `14` | `next_can_turn_right` | `0.020` | `0.140` | `0.0` | `1.0` | `98.0%` |

---

## 5. Conclusions & Readiness for Contrastive Modeling

1. **Clean Feature Representation:** Every feature vector adheres strictly to the $[0.0, 1.0]$ bounds with zero null entries.
2. **Action Diversity:** The dataset captures active reactions (jumps, slides, lateral turns) alongside cruising steps.
3. **Reproducible Pipeline:** Serialized through PyArrow Parquet format with high compression efficiency.
