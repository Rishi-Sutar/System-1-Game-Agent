# Dataset Analysis & Quality Audit Report

**Dataset Path:** `data\splits\train.parquet`  
**Total Transitions:** 25,440  
**Total Episodes:** 189  
**Mean Episode Length:** 134.6 steps (Median: 77.0, Max: 778)  
**Mean Survival Distance:** 583.1m (Median: 181.2m, Max: 2641.9m)  

---

## 1. Data Integrity and Health Check

- **Missing / Null Values:** `0` (Zero missing data across all feature vectors).
- **Unique Observation States:** `17,114` / `25,440` (67.3% unique states).
- **Duplicate Observations:** `8326` (32.7% state repetition, expected during stationary NOOP sequences).
- **Action Mask Adherence:** `99.65%` of actions satisfied physical validity constraints at execution time.

---

## 2. Action Distribution & Policy Behavior

| Action ID | Action Name | Executed Count (%) | Positive Target Count (%) |
|:---:|---|:---:|:---:|
| `0` | `STRAFE_LEFT` | `303` (1.19%) | `185` (0.73%) |
| `1` | `STRAFE_RIGHT` | `370` (1.45%) | `138` (0.54%) |
| `2` | `JUMP` | `621` (2.44%) | `788` (3.10%) |
| `3` | `SLIDE` | `153` (0.60%) | `124` (0.49%) |
| `4` | `TURN_LEFT` | `177` (0.70%) | `78` (0.31%) |
| `5` | `TURN_RIGHT` | `124` (0.49%) | `78` (0.31%) |
| `6` | `NOOP` | `23,692` (93.13%) | `24,077` (94.64%) |

- **Positive / Hard-Negative Overlap Count:** `0`
- **Invalid Masked Positives Count:** `0`
- **Episodes > 300 m (Slide Zone) / > 1600 m (Narrow Zone):** `81` / `28`
- **Episode Length P90 / Max:** `341.0` / `778` steps
- **Scenario Encounters:** `{'must_jump': 2614, 'next_must_jump': 2849, 'must_slide': 393, 'next_must_slide': 391, 'is_turn': 245, 'next_is_turn': 1016, 'narrow_offcenter': 127, 'wall_edge': 306}`

![Action Distribution](figures/action_distribution.png)

---

## 3. Episode Outcomes & Survival Metrics

- **Total Cumulative Rewards:** Mean `19.87` (Min: `2.84`, Max: `126.36`).
- **Outcome Breakdown:**
  - **died:** `189` episodes (100.0%)

![Episode Distances](figures/episode_distances.png)

---

## 4. Feature Coverage & Spatial Cues (First 15 Features)

| Index | Feature Name | Mean | Std | Min | Max | Sparsity (% zeros) |
|:---:|---|:---:|:---:|:---:|:---:|:---:|
| `0` | `is_dead` | `0.000` | `0.000` | `0.0` | `0.0` | `100.0%` |
| `1` | `is_jumping` | `0.175` | `0.380` | `0.0` | `1.0` | `82.5%` |
| `2` | `is_sliding` | `0.041` | `0.198` | `0.0` | `1.0` | `95.9%` |
| `3` | `is_on_ground` | `0.825` | `0.380` | `0.0` | `1.0` | `17.5%` |
| `4` | `is_stumbling` | `0.014` | `0.118` | `0.0` | `1.0` | `98.6%` |
| `5` | `is_strafing` | `0.042` | `0.202` | `0.0` | `1.0` | `95.8%` |
| `6` | `must_jump` | `0.103` | `0.304` | `0.0` | `1.0` | `89.7%` |
| `7` | `must_slide` | `0.015` | `0.123` | `0.0` | `1.0` | `98.5%` |
| `8` | `is_game_over` | `0.000` | `0.000` | `0.0` | `0.0` | `100.0%` |
| `9` | `can_turn_left` | `0.006` | `0.077` | `0.0` | `1.0` | `99.4%` |
| `10` | `can_turn_right` | `0.006` | `0.076` | `0.0` | `1.0` | `99.4%` |
| `11` | `is_turn` | `0.010` | `0.098` | `0.0` | `1.0` | `99.0%` |
| `12` | `next_is_turn` | `0.040` | `0.196` | `0.0` | `1.0` | `96.0%` |
| `13` | `next_can_turn_left` | `0.025` | `0.155` | `0.0` | `1.0` | `97.5%` |
| `14` | `next_can_turn_right` | `0.024` | `0.154` | `0.0` | `1.0` | `97.6%` |

---

## 5. Conclusions & Readiness for Contrastive Modeling

1. **Clean Feature Representation:** Every feature vector adheres strictly to the $[0.0, 1.0]$ bounds with zero null entries.
2. **Action Diversity:** The dataset captures active reactions (jumps, slides, lateral turns) alongside cruising steps.
3. **Reproducible Pipeline:** Serialized through PyArrow Parquet format with high compression efficiency.
