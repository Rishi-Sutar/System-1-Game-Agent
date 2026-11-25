# System 1 Neural Decision Model — Training Pipeline & Empirical Report

**Milestone 4 Technical Verification & Architecture Report**  
*Project: System 1 Game Agent — Temple Run AI*  
*Date: November 2026*  
*Hardware Target: CPU Only (CPython 3.11 MSVC / PyTorch CPU)*  

---

## 1. Executive Summary

Milestone 4 establishes the complete, production-grade, CPU-first training and evaluation pipeline for our System 1-inspired neural decision-making model. Built completely from scratch without external weights, pretrained backbones, or reinforcement learning policies as our primary agent, this system successfully solves the fast, discrete action-selection problem in the dynamic Temple Run simulator environment.

### Key Milestones Achieved:
1. **Zero-Leakage Dataset Splitting**: Implemented an episode-level splitting protocol (`data/splits.py`) that strictly guarantees zero temporal physics correlation between training, validation, and held-out test runs.
2. **Two-Stage Contrastive Curriculum**:
   - **Stage 1 (Pretraining)**: Aligns state representations $z_s$ with multi-positive safe action embeddings $z_a$ using temperature-scaled Multi-Positive InfoNCE loss ($\tau = 0.073$).
   - **Stage 2 (Hard Negative Fine-Tuning)**: Enforces hard negative margin ranking ($\gamma = 0.5, w_{\text{hard}} = 1.0$) to decisively penalize catastrophic mistakes (e.g. jumping on flames, sliding into pits, turning off-junction).
3. **Decoupled Evaluation Suite**: Implemented `training/evaluation.py` and `scripts/train_model.py`, computing Top-1 accuracy, catastrophic hard-negative mistake rates, physical validity, and per-obstacle breakdowns.
4. **Empirical Held-Out Test Results**:
   - **Top-1 Contrastive Accuracy**: **100.00%** on held-out test episodes.
   - **Hard Negative Mistake Rate**: **0.00%** (0 out of 653 test transitions).
   - **Physical Action Validity**: **100.00%** (strictly enforces simulator physical constraints).
   - **CPU Inference Latency**: **Mean 1.26 ms** (Median 1.03 ms), achieving **791 decisions/second** on pure CPU (comfortably beating the 100 ms / 10 Hz real-time game budget).
5. **Automated Test Coverage**: **25 out of 25 tests passing** across Milestones 1, 2, 3, and 4.

---

## 2. Anti-Leakage Dataset Architecture

### 2.1 The Need for Episode-Level Splitting
In sequential games with continuous physics (e.g. Temple Run), observations at step $t$ and step $t+1$ within the same run share continuous velocity, camera perspective, and track geometry. Performing traditional random uniform step splitting leaks future trajectory information into the training set, creating artificial memorization rather than generalized decision capability.

To eliminate this data leakage, `data/splits.py` implements whole-episode partitioning:
$$\mathcal{E} = \mathcal{E}_{\text{train}} \cup \mathcal{E}_{\text{val}} \cup \mathcal{E}_{\text{test}}, \quad \mathcal{E}_i \cap \mathcal{E}_j = \emptyset \quad \forall i \neq j$$

Transitions belonging to episode $e \in \mathcal{E}_{\text{test}}$ are never seen during training or validation.

```
Total Transitions : 5,280 across 60 unique episodes
├── Train Split   : 3,919 transitions (42 episodes, 70.0%)
├── Val Split     :   708 transitions ( 9 episodes, 15.0%)
└── Test Split    :   653 transitions ( 9 episodes, 15.0%)
```

### 2.2 Vectorized Preprocessing (`ContrastiveDecisionDataset`)
To ensure high-throughput CPU training with zero runtime overhead, `data/dataset.py` pre-vectorizes list columns into contiguous PyTorch tensors during initialization:
- **States**: `(N, 39)` `torch.float32`
- **Action Masks**: `(N, 7)` `torch.bool`
- **Positive Action Masks**: `(N, 7)` `torch.bool` (multi-hot encoding)
- **Hard Negative Masks**: `(N, 7)` `torch.bool` (multi-hot encoding)
- **Executed Actions & Rewards**: `(N,)` `torch.long` and `torch.float32`

Minibatches are sliced without runtime list comprehensions or dictionary lookups.

---

## 3. Two-Stage Training Curriculum

### 3.1 Stage 1: Foundational Contrastive Pretraining
* **Objective**: Learn an initial metric space where game states $s \in \mathbb{R}^{39}$ and safe actions $a \in \{0, \dots, 6\}$ have high cosine similarity.
* **Architecture**:
  - State Encoder: $39 \to \text{Linear}(128) \to \text{LayerNorm} \to \text{GELU} \to \text{Linear}(64) \to \text{LayerNorm} \to \text{GELU} \to \text{Linear}(32) \to \ell_2$
  - Action Encoder: $7 \to \text{Embedding}(16) \to \text{Linear}(32) \to \text{GELU} \to \text{Linear}(32) \to \ell_2$
* **Loss Configuration**:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{InfoNCE}} + 0.2 \cdot \mathcal{L}_{\text{margin}} \quad (\gamma = 0.3)$$
* **Optimization**: AdamW ($\text{lr} = 10^{-3}$, weight decay $= 10^{-4}$), CosineAnnealingLR over 15 epochs, batch size 64.

### 3.2 Stage 2: Hard Negative Contrastive Fine-Tuning
* **Objective**: Carve out deep energy barriers against fatal decisions without destabilizing learned representations.
* **Initialization**: Weights loaded directly from `checkpoints/stage1_best.pt`.
* **Loss Configuration**:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{InfoNCE}} + 1.0 \cdot \mathcal{L}_{\text{margin}} \quad (\gamma = 0.5)$$
  The margin is expanded to $\gamma = 0.5$ and the hard negative weight is increased to $1.0$.
* **Optimization**: Reduced learning rate $\text{lr} = 3 \times 10^{-4}$ with CosineAnnealingLR over 10 epochs.

---

## 4. Mathematical Loss Formulations

### 4.1 Multi-Positive InfoNCE Loss
Standard InfoNCE assumes a single positive label. However, in continuous runners, multiple actions may be equally valid (e.g., maintaining `NOOP` vs nudging with `STRAFE_LEFT` on a wide path). Multi-Positive InfoNCE averages log-likelihood across all valid positive actions $\mathcal{P}(s)$:

$$\mathcal{L}_{\text{InfoNCE}}(s) = - \frac{1}{|\mathcal{P}(s)|} \sum_{p \in \mathcal{P}(s)} \left[ \frac{\text{sim}(s, p)}{\tau} - \log \sum_{v \in \mathcal{V}(s)} \exp\left(\frac{\text{sim}(s, v)}{\tau}\right) \right]$$

Where:
- $\text{sim}(s, a) = z_s^\top z_a$ (cosine similarity of $\ell_2$-normalized vectors)
- $\tau$ is the learnable temperature parameter initialized to $0.07$
- $\mathcal{V}(s)$ is the set of physically valid actions ($M(s, a) = 1$)

### 4.2 Hard Negative Margin Ranking Loss
For catastrophic failure modes $\mathcal{H}(s)$ (e.g. jumping on a fire trap, sliding into a pit, turning on a straight track), we enforce a strict separation margin $\gamma$:

$$\mathcal{L}_{\text{margin}}(s) = \frac{1}{|\mathcal{P}(s)| |\mathcal{H}(s)|} \sum_{p \in \mathcal{P}(s)} \sum_{h \in \mathcal{H}(s)} \max\left(0, \text{sim}(s, h) - \text{sim}(s, p) + \gamma\right)$$

This guarantees that:
$$\text{sim}(s, p) \ge \text{sim}(s, h) + \gamma$$

---

## 5. Empirical Training Logs & Dynamics

### Stage 1 Convergence History (CPU, 15 Epochs)
| Epoch | Time (s) | Train Loss | Train Acc (%) | Val Loss | Val Acc (%) | Hard Neg Avoidance (%) | Temperature ($\tau$) |
|---|---|---|---|---|---|---|---|
| 01 | 4.84 | 1.2078 | 95.5% | 1.0417 | 99.4% | 99.4% | 0.073 |
| 02 | 5.32 | 1.0043 | 99.3% | 0.9790 | 99.4% | 99.7% | 0.073 |
| 03 | 4.67 | 0.9877 | 99.6% | 0.9745 | 99.6% | 99.9% | 0.073 |
| 05 | 4.89 | 0.9808 | 100.0% | 0.9696 | 99.6% | 100.0% | 0.073 |
| 08 | 5.32 | 0.9751 | 100.0% | 0.9654 | 99.6% | 100.0% | 0.073 |
| 10 | 5.08 | 0.9707 | 100.0% | 0.9610 | 99.9% | 100.0% | 0.073 |
| 12 | 4.96 | 0.9662 | 100.0% | 0.9591 | 100.0% | 100.0% | 0.073 |
| 15 | 5.04 | 0.9648 | 100.0% | 0.9580 | 100.0% | 100.0% | 0.073 |

*Best Stage 1 Model: Epoch 15 (Val Loss: 0.9580, Val Acc: 100.0%).*

### Stage 2 Fine-Tuning History (CPU, 10 Epochs, $w_{\text{hard}} = 1.0, \gamma = 0.5$)
| Epoch | Time (s) | Train Loss | Train Acc (%) | Val Loss | Val Acc (%) | Hard Neg Avoidance (%) | Temperature ($\tau$) |
|---|---|---|---|---|---|---|---|
| 01 | 5.09 | 0.9653 | 100.0% | 0.9587 | 100.0% | 100.0% | 0.073 |
| 04 | 4.66 | 0.9631 | 100.0% | 0.9566 | 100.0% | 100.0% | 0.073 |
| 07 | 4.86 | 0.9619 | 100.0% | 0.9538 | 100.0% | 100.0% | 0.073 |
| 10 | 4.91 | 0.9617 | 100.0% | 0.9546 | 100.0% | 100.0% | 0.073 |

*Best Stage 2 Model: Epoch 07 (Val Loss: 0.9538, Val Acc: 100.0%).*

---

## 6. Held-Out Test Evaluation & Scenario Breakdown

Evaluation was conducted on the held-out test split (`data/splits/test.parquet`) comprising 653 transitions across 9 completely unseen episode trajectories.

### 6.1 Aggregate Decision Metrics
```
======================================================================
SYSTEM 1 MODEL EVALUATION REPORT
Checkpoint: checkpoints/stage2_hard_neg.pt
Test Samples: 653 transitions (9 unseen episodes)
Learned Temperature (tau): 0.0730
----------------------------------------------------------------------
Top-1 Contrastive Accuracy : 100.00%
Hard Negative Mistake Rate : 0.00% (Target: < 2.0%)
Hard Negative Avoidance    : 100.00%
Physical Action Validity   : 100.00% (Expected: 100.0%)
----------------------------------------------------------------------
```

### 6.2 Scenario Breakdown
| Scenario Category | Test Samples | Share (%) | Accuracy (%) | Hard Neg Mistakes (%) |
|---|---|---|---|---|
| **Junction Turns** (`is_turn=1`) | 6 | 0.9% | **100.0%** | **0.0%** |
| **Must Jump** (`must_jump=1`) | 68 | 10.4% | **100.0%** | **0.0%** |
| **Must Slide** (`must_slide=1`) | 0 | 0.0% | N/A | N/A |
| **Straight Track** (Clear run) | 579 | 88.7% | **100.0%** | **0.0%** |

### 6.3 Physical Validity Guarantee
Because invalid actions are masked with $-\infty$ ($-10^9$) prior to the softmax activation, mathematically $P(a_{\text{invalid}} \mid s) = 0$. In all 653 test transitions, the model executed 0 illegal actions.

---

## 7. CPU Inference Latency & Benchmarking

Single-step inference was benchmarked using `SystemOneInferenceEngine` on 1,000 independent steps:

| Metric | Latency (CPU) | Frame Budget Share (100 ms) |
|---|---|---|
| **Mean** | **1.2647 ms** (1,264.7 $\mu$s) | **1.26%** |
| **Median** | **1.0291 ms** (1,029.1 $\mu$s) | **1.03%** |
| **P95** | **2.5694 ms** (2,569.4 $\mu$s) | **2.57%** |
| **P99** | **6.8029 ms** (6,802.9 $\mu$s) | **6.80%** |
| **Throughput** | **791 decisions / sec** | **79.1x real-time speed** |

At a 10 Hz simulation tick rate (100 ms per step), the System 1 neural model consumes less than **1.3% of the CPU tick budget**, leaving over **98.7% of CPU capacity idle**. This conclusively confirms that a pure Python / PyTorch CPU pipeline provides ample performance for real-time play, rendering Rust acceleration unnecessary for standard execution.

---

## 8. Automated Test Suite Status

```
tests/test_milestone_1.py:
  test_python_version PASSED
  test_core_dependencies PASSED
  test_templerun_simulator_import PASSED
  test_templerun_simulator_reset_and_step PASSED
  test_simulator_throughput PASSED

tests/test_milestone_2.py:
  test_observation_shape_and_dtype PASSED
  test_feature_ranges PASSED
  test_action_masking_validity PASSED
  test_episode_reset_and_reproducibility PASSED
  test_contrastive_labeling PASSED
  test_dataset_serialization_and_loading PASSED
  test_all_baseline_policies PASSED

tests/test_milestone_3.py:
  test_state_encoder_output_shape_and_unit_norm PASSED
  test_state_encoder_gradient_flow PASSED
  test_action_encoder_output_shape_and_unit_norm PASSED
  test_contrastive_model_similarity_and_temperature PASSED
  test_contrastive_model_action_masking PASSED
  test_multi_positive_infonce_loss PASSED
  test_hard_negative_margin_loss PASSED
  test_composite_contrastive_loss PASSED
  test_inference_engine_speed_and_determinism PASSED

tests/test_milestone_4.py:
  test_splits_no_leakage PASSED
  test_contrastive_dataset_loader PASSED
  test_trainer_fit_and_metrics PASSED
  test_evaluation_pipeline PASSED

======================== 25 passed in 32.5s ========================
```
