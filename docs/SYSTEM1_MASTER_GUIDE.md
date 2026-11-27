# System 1 Game Agent — End-to-End Implementation & Working Guide

**Target Application:** Temple Run (Simulation Engine & Physical Android Device)  
**Architecture:** Dual-Encoder Metric Compatibility Space on Unit Hypersphere ($\mathbb{S}^{d-1}$)  
**Inference Profile:** Pure CPU-First, Single-Threaded, Sub-Millisecond (< 0.40 ms)  
**Version:** 2.0 (Master Unified Specification)  

---

## Table of Contents
1. [Cognitive Philosophy: System 1 vs. System 2](#1-cognitive-philosophy-system-1-vs-system-2)
2. [Dual-Encoder Neural Architecture](#2-dual-encoder-neural-architecture)
3. [Observation & Action Spaces](#3-observation--action-spaces)
4. [Mathematical Loss Formulations](#4-mathematical-loss-formulations)
5. [The 7-Stage Evolutionary Curriculum](#5-the-7-stage-evolutionary-curriculum)
6. [Simulator Architecture & Data Generation](#6-simulator-architecture--data-generation)
7. [Physical Android Device Integration (Frida Gadget)](#7-physical-android-device-integration-frida-gadget)
8. [End-to-End Operational Runbook](#8-end-to-end-operational-runbook)
9. [Troubleshooting & Diagnostics Guide](#9-troubleshooting--diagnostics-guide)

---

## 1. Cognitive Philosophy: System 1 vs. System 2

Human gameplay in fast-paced arcade games (like Temple Run) relies on **rapid reflexes** rather than analytical deliberation. In cognitive psychology (*Daniel Kahneman, Thinking, Fast and Slow, 2011*), intelligence is split into two modes:

| Dimension | System 2 (Analytical) | System 1 (Reflexive - Our Architecture) |
| :--- | :--- | :--- |
| **Operational Mode** | Deliberative, sequential planning, autoregressive token generation | Intuitive, associative pattern-matching, parallel metric projection |
| **Typical AI Model** | Large Language Models (LLMs), Monte Carlo Tree Search (MCTS) | Dual-Encoder Neural Decision Networks |
| **Latency Budget** | 200 ms to 10+ seconds per decision | **< 0.40 milliseconds** (< 400 microseconds) |
| **Output Format** | Text tokens, rationale strings, search trees | Direct discrete motor action ID $a^* \in \{0, \dots, 6\}$ |
| **Hardware Need** | Massive GPU accelerators / cloud clusters | **Single-thread commodity CPU** (mobile / embedded ready) |

In Temple Run, a runner covers 20 to 30 meters per second at late-game speeds. A control latency exceeding 50 ms causes fatal collisions. **System 1 Model** bypasses sequential token generation entirely: it evaluates observation states and all available motor actions **simultaneously in a single forward pass** over a learned metric hypersphere.

---

## 2. Dual-Encoder Neural Architecture

```mermaid
flowchart TD
    subgraph StatePipeline ["State Processing Pipeline"]
        S["Observation Vector s\n(39-dim or 67-dim)"] --> LN0["LayerNorm + Linear(128/256)"]
        LN0 --> GELU1["GELU Activation"]
        GELU1 --> LN1["LayerNorm + Linear(64/128)"]
        LN1 --> GELU2["GELU Activation"]
        GELU2 --> PROJ_S["Linear Projection Head (32/64)"]
        PROJ_S --> L2_S["L2 Normalization: z_s in S^(d-1)"]
    end

    subgraph ActionPipeline ["Action Processing Pipeline"]
        A["Action IDs {0, 1, ..., 6}"] --> EMB["Learned Embedding Table E (16-dim)"]
        EMB --> PROJ_A["Linear Projection + GELU + Linear (32/64)"]
        PROJ_A --> L2_A["L2 Normalization: z_a in S^(d-1)"]
        L2_A --> CACHE["Action Embedding Cache Z_A\n(Precomputed once at boot)"]
    end

    subgraph DecisionEngine ["Sub-Millisecond Inference Engine"]
        L2_S & CACHE --> MULL["Matrix Multiplication: z_s · Z_A^T"]
        MULL --> SCALED["Temperature Scaling: sim(s, a) / tau"]
        SCALED --> MASK["Action Masking M(s, a)\n(Invalid actions set to -1e9)"]
        MASK --> SOFTMAX["Softmax Probability Distribution P(a | s)"]
        SOFTMAX --> ARGMAX["Argmax / Categorical Sampling: Action a*"]
    end
```

### 2.1 State Encoder ($f_\theta$)
The State Encoder transforms the continuous observation vector $s \in [0.0, 1.0]^{D}$ into a normalized $d$-dimensional embedding $\mathbf{z}_s \in \mathbb{S}^{d-1}$ on a unit hypersphere ($d=32$ for Stages 1–5, $d=64$ for Stages 6–7).
* **LayerNorm:** Essential because input features mix heterogeneous semantics (continuous lateral positions, binary flags, normalized velocities). LayerNorm normalizes each sample independently of batch statistics.
* **GELU (Gaussian Error Linear Unit):** Provides a smooth, non-monotonic activation gradient preventing the "dying neuron" failure common with standard ReLU.
* **$\ell_2$ Normalization:** Maps the final linear projection onto the surface of the unit sphere:
  $$\mathbf{z}_s = \frac{\mathbf{h}_s}{\|\mathbf{h}_s\|_2} = \frac{\mathbf{h}_s}{\sqrt{\sum_{k=1}^d h_{s, k}^2 + \epsilon}}$$

### 2.2 Action Encoder ($g_\phi$)
The Action Encoder projects discrete action categories $a \in \{0, \dots, 6\}$ into the **exact same** metric hypersphere:
$$\mathbf{e}_a = E[a, :] \in \mathbb{R}^{d_{emb\_act}}, \quad \mathbf{z}_a = \frac{W_{\text{proj}} \mathbf{e}_a + \mathbf{b}}{\|W_{\text{proj}} \mathbf{e}_a + \mathbf{b}\|_2} \in \mathbb{S}^{d-1}$$

### 2.3 Precomputed Action Embedding Cache
Because the action vocabulary is small ($N=7$) and static:
$$\mathbf{Z}_A = \begin{bmatrix} \mathbf{z}_0^\top \\ \mathbf{z}_1^\top \\ \vdots \\ \mathbf{z}_6^\top \end{bmatrix} \in \mathbb{R}^{7 \times d}$$
All action vectors are evaluated once during initialization. At runtime, evaluating candidate actions requires only **one single vector-matrix multiplication** ($\mathbf{z}_s \mathbf{Z}_A^\top$), taking **$< 15\ \mu\text{s}$** on CPU.

### 2.4 Temperature Scaling ($\tau$)
Cosine similarity is strictly bounded in $[-1.0, 1.0]$. Passing raw cosine similarities into Softmax results in an overly diffuse, low-entropy distribution. We parameterize a learnable temperature $\tau$:
$$\text{logits}(s, a) = \frac{\mathbf{z}_s \cdot \mathbf{z}_a}{\tau}$$
Where $\tau = \exp(\log \tau)$ is strictly positive (initialized around $0.07$ to $0.10$).

---

## 3. Observation & Action Spaces

### 3.1 Discrete Action Space ($N=7$)
| Action ID | Name | Physical Mechanic | Key Usage |
| :---: | :---: | :--- | :--- |
| **0** | `NOOP` | Maintain current path and velocity | Safe straight paths, narrow bridges |
| **1** | `STRAFE_LEFT` | Shift runner laterally to the left lane | Coin collection, dodging obstacles |
| **2** | `STRAFE_RIGHT` | Shift runner laterally to the right lane | Coin collection, dodging obstacles |
| **3** | `JUMP` | Launch runner vertically over obstacles | Low hurdles, tree roots, ground gaps |
| **4** | `SLIDE` | Drop runner to belly slide under obstacles | Overhead fire rings, high arches, arches |
| **5** | `TURN_LEFT` | Execute a 90° left turn at track junction | 90° left turns and T-junctions |
| **6** | `TURN_RIGHT` | Execute a 90° right turn at track junction | 90° right turns and T-junctions |

### 3.2 Observation Spaces: Legacy 39-dim vs Modern 67-dim
The agent supports two observation formats seamlessly:

#### 1. Baseline 39-Dimensional Vector (Stages 1–5)
Contains immediate environmental telemetry:
* **Indices 0–2:** Player state (normalized speed, lateral lane offset $x \in [-1, 1]$, vertical state).
* **Indices 3–11:** Longitudinal track state (curvature, segment type, segment progress).
* **Indices 12–23:** Upcoming obstacle envelopes (distance to obstacle, obstacle type one-hot, required action flags).
* **Indices 24–31:** Turn junction indicators (distance to junction, valid turn directions, junction window status).
* **Indices 32–38:** Environmental hazard flags (narrow bridge active, lateral drift risk, flame proximity).

#### 2. Temporal 67-Dimensional Vector (Stages 6–7)
To provide the agent with temporal context without adding recurrent network overhead (LSTM/GRU), the observation vector is augmented with an **Action History Buffer**:
$$\text{Observation}_{67} = \left[ \mathbf{s}_{39} \quad \Big| \quad \mathbf{a}_{t-1} \quad \mathbf{a}_{t-2} \quad \mathbf{a}_{t-3} \quad \mathbf{a}_{t-4} \right]$$
Where each past action is a 7-dimensional one-hot vector ($4 \times 7 = 28$ features). Total dimension: $39 + 28 = 67$.
This enables the network to implicitly track:
1. Mid-air jump decay time without internal recurrent hidden states.
2. Slide recovery duration.
3. Rapid lateral oscillation dampening on narrow bridges.

### 3.3 Physical Action Masking ($M(s, a)$)
To guarantee that the neural agent never executes an illegal command that violates physics or game engine rules, `game/action_controller.py` evaluates an analytical validity mask $M(s, a) \in \{0, 1\}^7$:
* $M(s, \text{JUMP}) = 0$ if already airborne (`is_jumping == 1`).
* $M(s, \text{SLIDE}) = 0$ if already sliding (`is_sliding == 1`).
* $M(s, \text{TURN\_LEFT}) = 0$ if not within a valid left junction trigger zone (or approach window in World B).
* $M(s, \text{TURN\_RIGHT}) = 0$ if not within a valid right junction trigger zone (or approach window in World B).
Masked actions have their logits set to $-10^9$ before Softmax, ensuring $P(a | s) = 0.0$ and achieving a verified **0.00% invalid action rate**.

---

## 4. Mathematical Loss Formulations

### 4.1 Multi-Positive InfoNCE Loss ($\mathcal{L}_{\text{InfoNCE}}$)
In runner games, multiple actions may be equally valid at step $t$ (e.g. keeping `NOOP` or nudging `STRAFE_LEFT` on an open road). Multi-Positive InfoNCE averages log-likelihood over the set of physically safe actions $\mathcal{P}(s)$:
$$\mathcal{L}_{\text{InfoNCE}}(s) = - \frac{1}{|\mathcal{P}(s)|} \sum_{p \in \mathcal{P}(s)} \left[ \frac{\text{sim}(s, p)}{\tau} - \log \sum_{v \in \mathcal{V}(s)} \exp\left( \frac{\text{sim}(s, v)}{\tau} \right) \right]$$
Where $\mathcal{V}(s) = \{a \mid M(s, a) = 1\}$ is the set of valid actions.

### 4.2 Hard Negative Margin Ranking Loss ($\mathcal{L}_{\text{margin}}$)
For catastrophic mistakes $\mathcal{H}(s)$ (e.g., jumping on fire, sliding into a pit, turning into a wall), we carve out a deep energy barrier using margin ranking:
$$\mathcal{L}_{\text{margin}}(s) = \frac{1}{|\mathcal{P}(s)| |\mathcal{H}(s)|} \sum_{p \in \mathcal{P}(s)} \sum_{h \in \mathcal{H}(s)} \max\left(0, \text{sim}(s, h) - \text{sim}(s, p) + \gamma\right)$$
Where $\gamma = 0.3$ (Stage 1) or $\gamma = 0.5$ (Stage 2). This guarantees that every safe action embedding is separated from fatal actions by at least margin $\gamma$.

### 4.3 Action Orthogonality Loss ($\mathcal{L}_{\text{ortho}}$)
To prevent semantic collapse where distinct actions (e.g. `JUMP` and `SLIDE`) map to identical vectors on the hypersphere:
$$\mathcal{L}_{\text{ortho}} = \frac{1}{N(N-1)} \sum_{i=0}^{N-1} \sum_{j \neq i} \left(\mathbf{z}_i \cdot \mathbf{z}_j\right)^2$$
Penalizing non-zero dot products pushes distinct action representations toward mutual orthogonality ($\mathbf{z}_i \perp \mathbf{z}_j$).

---

## 5. The 7-Stage Evolutionary Curriculum

```mermaid
flowchart LR
    S1["Stage 1\nInfoNCE Pretrain"] --> S2["Stage 2\nHard Negative Tuning"]
    S2 --> S3["Stage 3\nActive Feedback DAgger"]
    S3 --> S4["Stage 4\nRecovery Training"]
    S4 --> S5["Stage 5\nCurvature Optimization"]
    S5 --> S6["Stage 6\n67-d Temporal DAgger"]
    S6 --> S7["Stage 7\nContrastive-PPO Mastery"]
```

### Stage 1: Foundational Contrastive Pretraining (`training/pretrain.py`)
* **Goal:** Establish a coherent metric hypersphere where state embeddings $z_s$ cluster with safe actions $z_a$.
* **Data:** 60 unique simulator trajectories split episode-wise (zero leakage).
* **Loss:** $\mathcal{L} = \mathcal{L}_{\text{InfoNCE}} + 0.2 \mathcal{L}_{\text{margin}}$ ($\gamma = 0.3$).
* **Checkpoint:** `checkpoints/stage1_best.pt`.

### Stage 2: Hard Negative Fine-Tuning (`training/hard_negative.py`)
* **Goal:** Eliminate catastrophic fatal mistakes (turning off-junction, jumping on fire).
* **Loss:** Increased margin $\gamma = 0.5$ and hard negative weight $w_{\text{hard}} = 1.0$.
* **Result:** Achieved 0.00% catastrophic mistake rate on held-out test episodes.
* **Checkpoint:** `checkpoints/stage2_hard_neg.pt`.

### Stage 3: Active Feedback & DAgger Mining (`training/active_learning.py`)
* **Goal:** Cure narrow bridge lateral drift and high-speed cornering deaths.
* **Method:** Run Stage 2 in closed-loop, record failure states, mine counterfactual labels, and retrain.
* **Result:** Narrow bridge traversal jumped from 89.5% to 99.4%; extended horizon distance jumped from 1,547 m to 1,731 m ($p < 0.002$).
* **Checkpoint:** `checkpoints/stage3_feedback.pt` (Designated standard 39-dim baseline).

### Stage 4: Near-Failure Physical Recovery (`training/stage4_recovery.py`)
* **Goal:** Teach the agent to recover when starting from perturbed off-center or late-timing states.
* **Data:** Synthetic perturbations near obstacle margins (`data/recovery_generator.py`).
* **Checkpoint:** `checkpoints/stage4_recovery.pt`.

### Stage 5: High-Speed Curvature Optimization (`training/stage5_optimization.py`)
* **Goal:** Address high-speed curved tracks where lateral inertia causes wall clipping.
* **Data:** High-speed segments ($v > 20.0\text{ m/s}$) with procedural track generation.
* **Checkpoint:** `checkpoints/stage5`.

### Stage 6: 67-dim Temporal Pretraining with Counterfactual DAgger (`training/stage6_pretrain.py`)
* **Goal:** Transition from 39-dim static states to 67-dim temporal action-history states across two distinct track environments:
  * **World A:** Strict junction turning (`allow_approach_turn=False`).
  * **World B:** Approach turn buffering (`allow_approach_turn=True`), matching human gameplay and real-device timing.
* **Architecture:** $67 \to 256 \to 128 \to 64$ with $d_{\text{emb}}=64$.
* **Checkpoints:** `checkpoints/stage6_dagger_a.pt`, `checkpoints/stage6_dagger_b.pt`, `checkpoints/stage6_dagger.pt`.

### Stage 7: Contrastive-PPO Long-Run Mastery (`training/contrastive_ppo.py`)
* **Goal:** Uncapped multi-kilometer survival via Generalized Advantage Estimation (GAE) and clipped PPO surrogate updates directly on masked dual-encoder logits.
* **Actor-Critic Wrapper:** Attaches a value head critic during training (`models/contrastive_actor_critic.py`) and strips it for production inference.
* **Checkpoints:**
  * `checkpoints/stage7_world_a.pt` (Strict simulator benchmark model).
  * `checkpoints/stage7_world_b.pt` (Physical Android phone production model).

---

## 6. Simulator Architecture & Data Generation

The underlying simulation environment is implemented in `TempleRun-RL/src/templerun_rl/`:
* **Environment Class:** `TempleRunSimEnv` (`sim_env.py`), providing Gym-compliant `reset()` and `step()`.
* **Determinism:** Seed-driven procedural generation generates identical track geometry, obstacle placement, and coin paths for any integer seed.
* **Physics Engine:** Runs at 10 Hz ($\Delta t = 0.1\text{ s}$) or 20 Hz ($\Delta t = 0.05\text{ s}$), simulating runner velocity, acceleration, jump parabolas, and slide deceleration.

### Synthetic Trajectory Generation
* `data/generator.py`: Generates balanced multi-obstacle trajectories using rule-based and expert policies.
* `data/long_run_generator.py`: Generates extended multi-kilometer trajectories with 4-step action history vectors.
* `data/splits.py`: Partitions trajectories **strictly at the episode level** (70% Train, 15% Val, 15% Test) to prevent temporal data leakage.

---

## 7. Physical Android Device Integration (Frida Gadget)

```mermaid
sequenceDiagram
    participant Host as Python Host (DeviceSystemOneBridge)
    participant ADB as ADB Port Forwarding
    participant Gadget as Frida Gadget (libgadget.so)
    participant Game as Temple Run (Unity / libil2cpp.so)

    Note over Gadget,Game: Game starts, libmain.so auto-loads libgadget.so via DT_NEEDED
    Gadget->>ADB: Listens on TCP 27042 (Control), 9999 (State), 9998 (Action)
    Host->>ADB: Connects to 127.0.0.1:9999 (State) & 127.0.0.1:9998 (Action)
    
    loop Every 100 ms (10 Hz Game Loop)
        Game->>Gadget: Update() hook samples CharacterPlayer memory
        Gadget->>Host: State JSON broadcast (port 9999)
        Host->>Host: SystemOneAgent forward pass (< 0.4 ms)
        Host->>Gadget: Dispatches Action Byte (port 9998)
        Gadget->>Game: Dispatches in-process call (Jump/Slide/Turn) on Main Thread
    end

    Note over Game,Host: On death, Host sends Byte 8 (RunAgainClicked) to restart run
```

### 7.1 Non-Root Frida Gadget Architecture
Standard `frida-server` requires root privileges to `ptrace` attach to another application. Because modern consumer Android phones are unrooted, we embed **Frida Gadget** directly into the game APK:
1. **ELF Patching (`TempleRun-RL/tools/build_gadget_apk.py`):**
   Using `LIEF`, we inject a `DT_NEEDED("libgadget.so")` entry into `lib/arm64-v8a/libmain.so`. When Unity boots `libmain.so`, the Android dynamic linker automatically loads `libgadget.so` before the game code initializes—with **zero Smali modifications**.
2. **Gadget Configuration (`libgadget.config.so`):**
   ```json
   {"interaction": {"type": "listen", "address": "127.0.0.1", "port": 27042, "on_load": "resume"}}
   ```
   `on_load: resume` ensures the game runs normally without freezing at startup.
3. **Frida Runtime Hook (`TempleRun-RL/frida/temple_run_hook.js`):**
   * **State Server (Port 9999):** Reads memory offsets from `CharacterPlayer` and `GameController` every 100 ms and broadcasts newline-delimited JSON.
   * **Action Server (Port 9998):** Reads 1 action byte from a persistent TCP socket and executes the corresponding Unity method (`Jump`, `Slide`, `TurnLeft`, `TurnRight`) **on the main Unity thread**.
   * **Reset Protocol:** Resets use byte `8` (`EndGameUI.RunAgainClicked()`), avoiding the "game-over limbo" bug caused by byte `7` (`RestartGame()`).

### 7.2 Closed-Loop Device Bridge (`agents/device_bridge.py`)
`DeviceSystemOneBridge` orchestrates live execution:
* Maintains a single persistent socket to avoid TCP close-wait races.
* Maps incoming state JSON into the normalized 67-dim observation vector.
* Evaluates action validity masks and calls the model with $< 0.4\text{ ms}$ latency.
* Monitors death states, computes game rewards, and triggers auto-restarts.

---

## 8. End-to-End Operational Runbook

All commands are executed using the project's local virtual environment on Windows PowerShell.

### 8.1 Verification & Unit Tests
```powershell
.venv\Scripts\pytest.exe tests/ -v
```

### 8.2 Data Generation
To regenerate clean synthetic training trajectories:
```powershell
# Generate standard 39-dim dataset
.venv\Scripts\python.exe -m data.generator --episodes 100 --out-dir data/processed

# Prepare zero-leakage splits
.venv\Scripts\python.exe scripts/prepare_splits.py
```

### 8.3 Model Training
```powershell
# Stage 1: Contrastive Pretraining
.venv\Scripts\python.exe scripts/train_model.py --stage 1 --epochs 15 --batch-size 64

# Stage 2: Hard Negative Fine-Tuning
.venv\Scripts\python.exe scripts/train_model.py --stage 2 --epochs 10 --lr 3e-4

# Stage 6: 67-dim Counterfactual DAgger Pretraining
.venv\Scripts\python.exe -m training.stage6_pretrain --world B --rounds 2

# Stage 7: Contrastive-PPO Long-Run Mastery Training
.venv\Scripts\python.exe -m training.contrastive_ppo --world B --timesteps 50000
```

### 8.4 Simulation Benchmarking
```powershell
# Benchmark all agents (System 1 vs Rule-based vs PPO vs Random)
.venv\Scripts\python.exe scripts/benchmark_agents.py --episodes 50

# Extended-horizon 3,000-step test
.venv\Scripts\python.exe scripts/long_run_benchmark.py --checkpoint checkpoints/stage7_world_b.pt --episodes 20

# Single-thread CPU latency profiling
.venv\Scripts\python.exe scripts/profile_latency.py
```

### 8.5 Physical Android Device Deployment
1. Connect Android phone via USB and enable USB Debugging.
2. Install the gadget-injected APK:
   ```powershell
   adb install -r bin/TempleRun-gadget.apk
   ```
3. Establish port forwarding:
   ```powershell
   adb forward tcp:9999 tcp:9999
   adb forward tcp:9998 tcp:9998
   adb forward tcp:27042 tcp:27042
   ```
4. Run preflight readiness check:
   ```powershell
   .venv\Scripts\python.exe scripts/device/check_device_ready.py
   ```
5. Launch live gameplay:
   ```powershell
   .venv\Scripts\python.exe scripts/device/run_system1_real.py `
       --checkpoint checkpoints/stage7_world_b.pt `
       --episodes 10 `
       --turn-approach `
       --auto-restart
   ```

---

## 9. Troubleshooting & Diagnostics Guide

### 1. `ADB device unauthorized` or `device not found`
* **Cause:** USB debugging prompt was not accepted on phone screen.
* **Fix:** Reconnect USB cable, unlock phone, and select "Always allow from this computer". Verify with `adb devices`.

### 2. `Connection refused` on Port 9999 or 9998
* **Cause:** Frida Gadget has not started or port forwarding was not configured.
* **Fix:**
  1. Verify the game is open and running on the phone.
  2. Re-run port forwarding: `adb forward tcp:9999 tcp:9999` and `adb forward tcp:9998 tcp:9998`.
  3. Run `python scripts/device/check_device_ready.py` to test socket heartbeat.

### 3. Action Ingestion Dropout
* **Cause:** Opening and closing TCP connections per action causes socket exhaustion and packet drops.
* **Fix:** Always use the persistent socket maintained inside `templerun_rl.client.ActionClient` (built into `DeviceSystemOneBridge`).

### 4. Game-Over Limbo (Run Does Not Restart)
* **Cause:** Calling `RestartGame()` (Byte 7) resets game variables but does not re-spawn the player on track.
* **Fix:** Ensure `--auto-restart` is active in `run_system1_real.py`, which dispatches Byte 8 (`RunAgainClicked`).

### 5. CPU Latency Spikes (> 2.0 ms)
* **Cause:** PyTorch multi-threading thread contention on small batch sizes.
* **Fix:** Set `torch.set_num_threads(1)` at the start of your script. Evaluating a single 39-dim or 67-dim vector on 1 thread is faster (< 0.4 ms) than multi-threaded coordination overhead.
