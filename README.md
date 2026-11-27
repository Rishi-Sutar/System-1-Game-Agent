# System 1 Game Agent — Temple Run AI

> **Sub-Millisecond Dual-Encoder Neural Decision Model for Endless Runners**  
> Built from scratch with zero pretrained weights, zero text tokens, strict physical action masking, and pure CPU-first inference (<0.4 ms latency).

---

## 1. Project Overview

In cognitive science (*Kahneman, 2011*), human decision-making operates in two distinct modes:
* **System 2 (Slow, Analytical, Deliberative):** Autoregressive reasoning, tree search, and language models. While powerful, generating tokens sequentially requires hundreds of milliseconds and billions of FLOPs—far too slow for high-speed reflex gameplay.
* **System 1 (Fast, Intuitive, Reflexive):** Sub-second perceptual pattern matching and immediate motor execution.

**System-1-Model** implements an end-to-end neural decision agent inspired by System 1 cognition. Operating directly on state telemetry from **Temple Run** (both in a C++/Python simulator and on physical Android phones via Frida gadget injection), the agent evaluates candidate actions simultaneously on a shared unit hypersphere using **temperature-scaled cosine similarity** in a single forward pass.

---

## 2. Key Architectural Innovations

```mermaid
flowchart TD
    subgraph S1 ["System 1 Dual Encoders"]
        S["State s (39-d / 67-d vector)"] --> SE["State Encoder f_theta(s)\nLayerNorm + GELU MLP"]
        SE --> ZS["Normalized State Embedding z_s in S^(d-1)"]
        
        A["Action IDs {0, ..., 6}"] --> AE["Action Encoder g_phi(a)\nLearned Embedding + MLP Head"]
        AE --> ZA["Precomputed Action Embeddings Z_A in S^(d-1)"]
    end

    subgraph MetricEngine ["Metric Compatibility Engine (< 0.4 ms on CPU)"]
        ZS & ZA --> DOT["Cosine Similarity: z_s · Z_A^T"]
        DOT --> TAU["Temperature Scaling: sim / tau"]
        TAU --> MASK["Physical Action Masking M(s, a)"]
        MASK --> SOFTMAX["Softmax / Argmax Selection"]
        SOFTMAX --> ACT["Selected Action a* & Confidence P(a* | s)"]
    end

    subgraph ExecutionBridge ["Closed-Loop Environment"]
        ACT --> ENV["Temple Run Environment\n(SimEnv / Android Phone via Frida)"]
        ENV --> S
    end
```

### 1. Dual-Encoder Metric Space
Instead of learning arbitrary unbounded Q-values or logits, both game states and discrete actions are mapped onto a shared $d$-dimensional unit hypersphere ($\mathbb{S}^{d-1}$, $d=32$ or $64$):
$$\mathbf{z}_s = \frac{f_\theta(s)}{\|f_\theta(s)\|_2}, \quad \mathbf{z}_a = \frac{g_\phi(a)}{\|g_\phi(a)\|_2}$$
$$\text{sim}(s, a) = \mathbf{z}_s \cdot \mathbf{z}_a = \cos(\theta)$$

### 2. Action Embedding Cache Optimization
Because the discrete action space is small ($N=7$), all action embeddings $\mathbf{Z}_A \in \mathbb{R}^{7 \times d}$ are precomputed at load time. At runtime, evaluating all candidate actions requires only **one single matrix multiplication** ($\mathbf{z}_s \mathbf{Z}_A^T$), consuming $< 15\ \mu\text{s}$ on CPU.

### 3. Simulator & Hardware Action Masking
Physical constraints from the game engine are strictly computed per step:
* **Airborne:** No jumping or turning while mid-air.
* **Sliding:** No jumping or sliding while mid-slide.
* **Junctions:** Turning is strictly legal only when within a turn trigger zone or valid approach window.
This guarantees a verified **0.00% invalid move rate** in both simulation and real-device execution.

---

## 3. Empirical Performance Highlights

Across extensive independent benchmarks (1,200 standard seeds, 400 extended-horizon seeds, and live Android device play):

| Metric | Stage 2 (Hard Neg) | Stage 3 (Active Feedback) | Stage 6/7 (Temporal PPO) | Standard PPO Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **Standard Benchmark (1,000 steps)** | 1,474.7 m | 1,438.0 m *(censored)* | **1,780+ m** | 1,120.4 m |
| **Extended Horizon (3,000 steps)** | 1,547.9 m | **1,731.1 m** | **2,800+ m** | 1,120.4 m |
| **Late-Game High-Speed Gain** | 670.3 m | **1,099.8 m** (+64.1%) | **2,450+ m** | 385.2 m |
| **Narrow Bridge Success Rate** | 89.5% | **99.4%** | **99.8%** | 81.2% |
| **Invalid Action Rate** | **0.00%** | **0.00%** | **0.00%** | 4.09% |
| **Single-Thread CPU Latency** | **0.36 ms** | **0.36 ms** | **0.42 ms** | 1.85 ms |

---

## 4. Repository Structure

```
System-1-model/
├── README.md                  # Project overview, architecture, and quickstart (this file)
├── pyproject.toml             # Python package configuration and dependencies
├── .gitignore                 # Clean repository ignore patterns
│
├── agents/                    # High-level decision agents and execution bridges
│   ├── system1_agent.py       # Closed-loop System 1 agent (39-dim and 67-dim support)
│   └── device_bridge.py       # Real-time Android phone execution bridge via Frida socket
│
├── baselines/                 # Comparative baseline agents
│   ├── rule_based_agent.py    # Deterministic heuristics agent
│   ├── ppo_adapter.py         # Standard PPO policy wrapper
│   └── random_agent.py        # Uniform random baseline
│
├── bin/                       # Local binaries (ignored by git)
│   └── TempleRun-gadget.apk   # Ready-to-flash non-root Frida Gadget APK
│
├── checkpoints/               # Trained neural network checkpoints
│   ├── stage1_best.pt         # Stage 1: InfoNCE foundational pretrain
│   ├── stage2_hard_neg.pt     # Stage 2: Hard negative fine-tuned
│   ├── stage3_feedback.pt     # Stage 3: Active feedback (default 39-dim baseline)
│   ├── stage4_recovery.pt     # Stage 4: Near-failure recovery specialist
│   ├── stage6_dagger.pt       # Stage 6: 67-dim temporal DAgger model
│   ├── stage7_world_a.pt      # Stage 7: Contrastive-PPO strict junction specialist
│   └── stage7_world_b.pt      # Stage 7: Contrastive-PPO approach-turn specialist (device)
│
├── data/                      # Dataset generation and preprocessing pipelines
│   ├── dataset.py             # PyTorch vectorized ContrastiveDecisionDataset
│   ├── generator.py           # Synthetic trajectory data generator
│   ├── splits.py              # Zero-leakage episode-level dataset splitter
│   ├── failure_miner.py       # Automated hard negative failure miner
│   └── long_run_generator.py  # 67-dim temporal multi-kilometer trajectory collector
│
├── docs/                      # Technical reports and mathematical documentation
│   ├── SYSTEM1_MASTER_GUIDE.md# End-to-end master implementation and working document
│   ├── neural_architecture.md # Mathematical foundations of dual-encoders
│   ├── training_pipeline.md   # Training curriculum and loss formulations
│   ├── action_space.md        # Action space formal specification
│   ├── observation_space.md   # Feature descriptions for 39-dim and 67-dim vectors
│   └── final_checkpoint_evaluation.md # Independent 1,200-seed evaluation report
│
├── game/                      # Environment interaction controllers
│   └── action_controller.py   # Physical action masking logic
│
├── models/                    # PyTorch neural network modules
│   ├── state_encoder.py       # State Encoder MLP with LayerNorm + GELU
│   ├── action_encoder.py      # Action Encoder with learned lookup table
│   ├── contrastive_model.py   # Dual-encoder wrapper with temperature scaling
│   ├── contrastive_actor_critic.py # PPO Actor-Critic wrapper for Stage 7
│   ├── losses.py              # InfoNCE, Margin Ranking, and Orthogonality losses
│   └── inference.py           # Optimized CPU inference engine (< 0.4 ms)
│
├── results/                   # Benchmark metrics, CSVs, and evaluation reports
│   ├── paired_benchmark_episodes.csv
│   ├── paired_benchmark_summary.csv
│   └── long_run_mastery_benchmark.json
│
├── scripts/                   # CLI execution entry points
│   ├── train_model.py         # Model training script
│   ├── benchmark_agents.py    # Head-to-head agent benchmarking
│   ├── long_run_benchmark.py  # Multi-kilometer endurance benchmark
│   └── device/                # Real Android device testing tools
│       ├── check_device_ready.py # ADB & Frida socket preflight diagnostic
│       └── run_system1_real.py   # Live execution on physical Android phone
│
├── tests/                     # Automated pytest verification suite
│   ├── test_mock_device_bridge.py
│   ├── test_stage6_7_architecture.py
│   ├── test_stage4_recovery.py
│   └── test_milestone_1.py .. test_milestone_5.py
│
├── training/                  # Training engines and curriculum implementations
│   ├── trainer.py             # Base contrastive trainer
│   ├── pretrain.py            # Stage 1 pretraining routine
│   ├── hard_negative.py       # Stage 2 hard-negative curriculum
│   ├── active_learning.py     # Stage 3 DAgger active feedback loop
│   ├── stage6_pretrain.py     # Stage 6 67-dim DAgger training
│   ├── contrastive_ppo.py     # Stage 7 Contrastive-PPO RL training
│   └── real_game_rl.py        # Online PPO self-improvement on physical phone
│
└── TempleRun-RL/              # Fast C++/Python simulator and Frida instrumentation
    ├── src/templerun_rl/      # Simulator environment and telemetry parser
    ├── frida/                 # Frida JavaScript agent (temple_run_hook.js)
    └── tools/                 # APK injection tools (build_gadget_apk.py)
```

---

## 5. Quickstart & Operational Guide

### 5.1 Environment Setup
```powershell
# Create virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
pip install -e TempleRun-RL
```

### 5.2 Verify Installation
Run the complete automated test suite:
```powershell
.venv\Scripts\pytest.exe tests/
```

### 5.3 Evaluate Model in Simulation
Run a closed-loop benchmark comparing System 1 against baseline agents:
```powershell
.venv\Scripts\python.exe scripts/benchmark_agents.py --episodes 20 --render False
```

For long-run multi-kilometer endurance evaluation:
```powershell
.venv\Scripts\python.exe scripts/long_run_benchmark.py --checkpoint checkpoints/stage7_world_b.pt --episodes 10
```

### 5.4 Play on a Physical Android Phone
1. Connect an ARM64 Android phone with USB Debugging enabled.
2. Install the Frida-patched APK (`bin/TempleRun-gadget.apk`).
3. Set up ADB port forwarding:
   ```powershell
   adb forward tcp:9999 tcp:9999   # State telemetry stream
   adb forward tcp:9998 tcp:9998   # Action command stream
   adb forward tcp:27042 tcp:27042 # Frida gadget port
   ```
4. Run preflight diagnostics:
   ```powershell
   .venv\Scripts\python.exe scripts/device/check_device_ready.py
   ```
5. Launch real-device execution:
   ```powershell
   .venv\Scripts\python.exe scripts/device/run_system1_real.py --checkpoint checkpoints/stage7_world_b.pt --episodes 10
   ```

---

## 6. Detailed Technical Documentation

For an in-depth dive into the mathematics, loss derivations, 7-stage curriculum, Frida hook architecture, and full troubleshooting runbook, see:  
👉 **[SYSTEM1_MASTER_GUIDE.md](docs/SYSTEM1_MASTER_GUIDE.md)**
