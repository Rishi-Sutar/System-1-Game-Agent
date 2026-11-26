# Counterfactual Label Validation Report

**States Evaluated:** 64 across 8 scenario types  
**Rollout Horizon:** 15 steps (via `copy.deepcopy(TempleRunSimEnv)` + `RuleBasedAgent` continuation)

## 1. Aggregate Label Alignment

- **Positive Action Step-1 Survival:** `100.0%`
- **Positive Action 15-Step Horizon Survival:** `100.0%`
- **Hard-Negative 15-Step Horizon Survival:** `44.8%`
- **Discrepancy Count (Hard Neg Survived > Pos by >2 steps):** `0`

## 2. Scenario Breakdown

| Scenario | States | Pos Step-1 Surv | Pos Horizon Surv | Hard-Neg Horizon Surv | Pos Mean Dist (m) | Hard-Neg Mean Dist (m) | Discrepancies |
|---|---:|---:|---:|---:|---:|---:|---:|
| `airborne_or_sliding` | 8 | 100.0% | 100.0% | 0.0% | 22.2 | 0.0 | 0 |
| `clear_straight` | 8 | 100.0% | 100.0% | 0.0% | 18.7 | 0.0 | 0 |
| `immediate_jump` | 8 | 100.0% | 100.0% | 0.0% | 21.6 | 1.4 | 0 |
| `junction_turn` | 8 | 100.0% | 100.0% | 37.5% | 22.2 | 8.1 | 0 |
| `lookahead_jump` | 8 | 100.0% | 100.0% | 0.0% | 22.1 | 4.4 | 0 |
| `narrow_correction` | 8 | 100.0% | 100.0% | 75.0% | 30.8 | 23.9 | 0 |
| `slide_window` | 8 | 100.0% | 100.0% | 56.2% | 23.7 | 14.8 | 0 |
| `wall_recovery` | 8 | 100.0% | 100.0% | 100.0% | 20.8 | 20.8 | 0 |

## 3. Documented Methodology & Limitations

1. **Continuation Policy Dependence:** Multi-step outcomes depend on both the candidate action $a_t$ and the continuation policy (`RuleBasedAgent`) over steps $t+1 \dots t+H$.
2. **Future Track Divergence Beyond Lookahead:** `copy.deepcopy(env)` clones exact physics state, the generated track window, and the internal RNG stream; however, once diverging actions alter speeds or take different turns past the lookahead buffer, newly generated procedural cells may differ unless evaluated on a frozen replay track.
3. **Simulator Proxy Estimate:** Results reflect `TempleRunSimEnv` physics estimates rather than unquestionable real-device ground truth.
