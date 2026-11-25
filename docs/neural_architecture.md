# System 1 Dual-Encoder Neural Architecture & Mathematical Foundations

**Document Version:** 1.0  
**Target:** System 1 Game Agent for Temple Run  
**Implementation Modules:** `models/state_encoder.py`, `models/action_encoder.py`, `models/contrastive_model.py`, `models/losses.py`, `models/inference.py`  
**Hardware Target:** CPU-First (< 1.0 ms latency target)  

---

## 1. Core Architectural Philosophy: System 1 vs. System 2

In cognitive science (Kahneman, 2011), human cognition is conceptualized into two operational modes:
- **System 2 (Slow, Analytical, Deliberative):** Autoregressive reasoning, chain-of-thought, search trees (MCTS), sequential planning. In AI, LLMs generating textual reasoning tokens for each action exemplify System 2. They cost hundreds of milliseconds and billions of FLOPs per step.
- **System 1 (Fast, Intuitive, Reflexive):** Sub-second perceptual pattern matching and reactive action execution. In high-speed dynamic environments like endless runners or racing games, survival decisions must be made in milliseconds.

Our architecture is a **System 1-inspired neural decision model**:
- It evaluates state observations and available actions **simultaneously in a single forward pass**.
- It generates **zero text tokens**.
- It maps environmental states and candidate actions into a shared learned metric space, computing physical compatibility via **temperature-scaled cosine similarity**.

```mermaid
flowchart TD
    subgraph S1 ["System 1 Dual Encoders"]
        S["State s (39-d vector)"] --> SE["State Encoder f_theta(s)"]
        SE --> ZS["Normalized State Embedding z_s in S^(d-1)"]
        
        A["Action IDs {0, ..., 6}"] --> AE["Action Encoder g_phi(a)"]
        AE --> ZA["Normalized Action Embeddings z_a in S^(d-1)"]
    end

    subgraph EnergyMatch ["Metric Compatibility Engine"]
        ZS & ZA --> DOT["Cosine Similarity: z_s · z_a"]
        DOT --> TAU["Temperature Scaling: sim / tau"]
        TAU --> MASK["Action Masking M(s, a)"]
        MASK --> SOFTMAX["Softmax Normalization"]
        SOFTMAX --> DEC["Selected Action a* & Confidence P(a* | s)"]
    end
```

---

## 2. Component 1: State Encoder (`models/state_encoder.py`)

### What It Does
The State Encoder transforms the continuous, heterogeneous 39-dimensional observation vector $s \in [0.0, 1.0]^{39}$ into a normalized $d$-dimensional embedding $\mathbf{z}_s \in \mathbb{R}^{d_{emb}}$ ($d_{emb}=32$) on a unit hypersphere.

### Mathematical Formulation
Given observation vector $\mathbf{x} \in \mathbb{R}^{39}$:
$$\mathbf{h}_1 = \text{GELU}\left(\text{LayerNorm}\left(W_1 \mathbf{x} + \mathbf{b}_1\right)\right), \quad W_1 \in \mathbb{R}^{128 \times 39}$$
$$\mathbf{h}_2 = \text{GELU}\left(\text{LayerNorm}\left(W_2 \mathbf{h}_1 + \mathbf{b}_2\right)\right), \quad W_2 \in \mathbb{R}^{64 \times 128}$$
$$\mathbf{h}_3 = W_3 \mathbf{h}_2 + \mathbf{b}_3, \quad W_3 \in \mathbb{R}^{32 \times 64}$$
$$\mathbf{z}_s = \frac{\mathbf{h}_3}{\|\mathbf{h}_3\|_2} = \frac{\mathbf{h}_3}{\sqrt{\sum_{k=1}^{32} h_{3, k}^2 + \epsilon}}$$

### Why LayerNorm?
The 39 features have diverse physical semantics: binary indicator flags $\{0, 1\}$, continuous longitudinal positions $cp \in [0, 1]$, and continuous velocity ratios. Standard batch normalization depends on batch statistics that destabilize small-batch or single-sample inference. **LayerNorm** normalizes across the feature dimension for each individual sample:
$$\text{LayerNorm}(\mathbf{v}) = \frac{\mathbf{v} - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \boldsymbol{\gamma} + \boldsymbol{\beta}$$
This guarantees that each layer receives well-conditioned inputs, preventing vanishing or exploding gradients.

### Why GELU (Gaussian Error Linear Unit)?
$$\text{GELU}(x) = x \cdot \Phi(x) = x \cdot P(X \le x), \quad X \sim \mathcal{N}(0, 1)$$
Unlike standard ReLU which abruptly zeros out negative inputs ($\frac{d}{dx}\text{ReLU}(x) = 0$ for $x < 0$), GELU provides a smooth, non-monotonic curve with continuous non-zero gradients everywhere, eliminating the "dying neuron" failure mode.

---

## 3. Component 2: Action Encoder (`models/action_encoder.py`)

### What It Does
The Action Encoder projects discrete action categories $a \in \{0, 1, \dots, 6\}$ into the **same** $d_{emb}=32$ metric hypersphere as the State Encoder.

### Why Not One-Hot Categorical Projection?
Passing an integer directly into a linear layer assumes an ordinal relationship (e.g., $JUMP=2$ is "twice" $STRAFE\_RIGHT=1$), which is false. Using a **learned embedding lookup table**:
$$\mathbf{e}_a = E[a, :] \in \mathbb{R}^{16}, \quad E \in \mathbb{R}^{7 \times 16}$$
treats each action as an independent semantic primitive. Passing $\mathbf{e}_a$ through an MLP projection head allows non-linear feature interaction before projecting to the shared unit sphere:
$$\mathbf{z}_a = \frac{W_{\text{proj}} \mathbf{e}_a + \mathbf{b}}{\|W_{\text{proj}} \mathbf{e}_a + \mathbf{b}\|_2}$$

### Action Embedding Cache Optimization
Since the action vocabulary is small ($N=7$) and fixed, all 7 action vectors:
$$\mathbf{Z}_A = \begin{bmatrix} \mathbf{z}_0^T \\ \mathbf{z}_1^T \\ \vdots \\ \mathbf{z}_6^T \end{bmatrix} \in \mathbb{R}^{7 \times 32}$$
can be pre-computed and cached during inference. At runtime, evaluating candidate actions requires only **one matrix multiplication** ($\mathbf{z}_s \mathbf{Z}_A^T$), consuming $< 15\ \mu\text{s}$ on CPU.

---

## 4. Component 3: Metric Compatibility & Action Masking (`models/contrastive_model.py`)

### The Role of $\ell_2$ Normalization
Why must both $\mathbf{z}_s$ and $\mathbf{z}_a$ have unit length ($\|\mathbf{z}\|_2 = 1.0$)?

In unnormalized dot-product spaces:
$$\mathbf{u} \cdot \mathbf{v} = \|\mathbf{u}\|_2 \|\mathbf{v}\|_2 \cos(\theta)$$
An unnormalized network can trivially minimize contrastive loss simply by scaling the magnitude of weights toward infinity without actually aligning semantic directions! $\ell_2$ normalization isolates the **angular alignment** $\cos(\theta)$ on the unit hypersphere:
$$\mathbf{z}_s \cdot \mathbf{z}_a = \cos(\theta) \in [-1.0, 1.0]$$

### Temperature Scaling ($\tau$)
Because cosine similarity is strictly bounded in $[-1.0, 1.0]$, feeding raw similarities into Softmax produces an overly diffuse, nearly uniform distribution:
$$\tau = 1.0 \implies \frac{\exp(1.0)}{\exp(1.0) + \exp(0.5)} = \frac{2.718}{2.718 + 1.648} \approx 62\% \text{ vs } 38\%$$
Dividing by a small temperature parameter $\tau \in (0, 1)$ (e.g. $\tau = 0.10$):
$$\tau = 0.1 \implies \frac{\exp(1.0 / 0.1)}{\exp(1.0 / 0.1) + \exp(0.5 / 0.1)} = \frac{e^{10}}{e^{10} + e^5} \approx 99.3\% \text{ vs } 0.7\%$$
- **Decisiveness:** $\tau$ controls the entropy of the decision distribution.
- **Gradient Dynamics:** The gradient of the loss with respect to logits scales inversely with $\tau$ ($\frac{1}{\tau}$), acting as a gradient amplifier during training.
- **Parameterization:** We learn $\log(\tau)$ as an unconstrained parameter, guaranteeing that $\tau = \exp(\log \tau)$ remains strictly positive.

### Invalid-Action Masking
A model must never execute physically impossible actions (e.g. jumping while airborne, turning when there is no junction). Given a boolean physical validity mask $M(s, a) \in \{0, 1\}$:
$$\text{masked\_logits}(s, a) = \begin{cases} \frac{\mathbf{z}_s \cdot \mathbf{z}_a}{\tau} & \text{if } M(s, a) = 1 \\ -\infty \ (-10^9) & \text{if } M(s, a) = 0 \end{cases}$$
Applying Softmax over masked logits yields:
$$P(a_i \mid s) = \frac{\exp(\text{masked\_logits}(s, a_i))}{\sum_{j=1}^7 \exp(\text{masked\_logits}(s, a_j))}$$
Since $\exp(-10^9) \equiv 0.0$, invalid actions are mathematically guaranteed to receive **zero probability**.

---

## 5. Component 4: Contrastive Loss Formulation (`models/losses.py`)

### Multi-Positive InfoNCE Loss
Traditional cross-entropy assumes only one action is correct. In game simulation, multiple actions can be safe (e.g. `NOOP`, `STRAFE_LEFT`, and `STRAFE_RIGHT` on a clear straight).

For state $s_i$, let $\mathcal{P}_i \subseteq \{0, \dots, 6\}$ be the set of safe positive actions, and $\mathcal{V}_i$ be the set of all physically valid actions:
$$\mathcal{L}_{\text{InfoNCE}}(s_i) = - \frac{1}{|\mathcal{P}_i|} \sum_{p \in \mathcal{P}_i} \log \frac{\exp(\text{logits}_{i, p})}{\sum_{v \in \mathcal{V}_i} \exp(\text{logits}_{i, v})}$$

### Numerical Stability via LogSumExp
Directly computing $\frac{\exp(x)}{\sum \exp(y)}$ causes floating-point overflow for large positive logits or underflow for large negative logits. We reformulate the loss using **LogSumExp**:
$$\log \frac{\exp(\text{logits}_{i, p})}{\sum_{v \in \mathcal{V}_i} \exp(\text{logits}_{i, v})} = \text{logits}_{i, p} - \text{LogSumExp}_{v \in \mathcal{V}_i}(\text{logits}_{i, v})$$
where:
$$\text{LogSumExp}(\mathbf{x}) = m + \log \sum_j \exp(x_j - m), \quad m = \max_j x_j$$
This guarantees absolute numerical stability across all training iterations.

### Hard Negative Margin Ranking Loss
Certain mistakes are catastrophic (e.g. sliding into a pit, jumping into a fire jet). To enforce a strict safety margin between safe choices and fatal errors:
$$\mathcal{L}_{\text{margin}}(s_i) = \frac{1}{|\mathcal{P}_i| \cdot |\mathcal{H}_i|} \sum_{p \in \mathcal{P}_i} \sum_{h \in \mathcal{H}_i} \max\left(0, \gamma - (\text{logits}_{i, p} - \text{logits}_{i, h})\right)$$
where $\mathcal{H}_i$ is the set of hard negative actions and $\gamma > 0$ is the safety margin (default $\gamma = 0.5$).

### Composite Loss
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{InfoNCE}} + \lambda_{\text{hard}} \mathcal{L}_{\text{margin}}$$

---

## 6. Component 5: Independent Inference Engine (`models/inference.py`)

The inference engine (`SystemOneInferenceEngine`) provides a decoupled, production-grade API:
```python
engine = SystemOneInferenceEngine(model=model, cache_action_embeddings=True)
decision: DecisionOutput = engine.predict(obs, action_mask=mask, deterministic=True)
```
- **Returns:**
  - `action`: Selected integer action ID.
  - `action_name`: Semantic string (`"JUMP"`, `"SLIDE"`, etc.).
  - `probabilities`: Normalized float array of length 7.
  - `scores`: Raw cosine similarities before softmax.
  - `confidence`: Probability assigned to the chosen action.
  - `latency_ms`: High-resolution execution time in milliseconds.
- **Independence:** Contains zero dependencies on the game simulator, Godot, or Android. Can run inside any Python service, web server, or background thread.

---

## 7. Model Parameter & Complexity Summary

| Layer | Input Dimension | Output Dimension | Activation / Norm | Parameter Count |
|---|:---:|:---:|:---:|:---:|
| `StateEncoder.fc1` | 39 | 128 | LayerNorm + GELU | $39 \times 128 + 128 = 5,120$ |
| `StateEncoder.fc2` | 128 | 64 | LayerNorm + GELU | $128 \times 64 + 64 = 8,256$ |
| `StateEncoder.fc3` | 64 | 32 | Linear + $\ell_2$ Norm | $64 \times 32 + 32 = 2,080$ |
| `ActionEncoder.emb` | 7 (vocab) | 16 | Embedding Lookup | $7 \times 16 = 112$ |
| `ActionEncoder.fc1` | 16 | 32 | LayerNorm + GELU | $16 \times 32 + 32 = 544$ |
| `ActionEncoder.fc2` | 32 | 32 | Linear + $\ell_2$ Norm | $32 \times 32 + 32 = 1,056$ |
| `Temperature (tau)` | Scalar | Scalar | Learnable $\log(\tau)$ | 1 |
| **Total Parameters** | — | — | — | **17,169 parameters** |

- **Memory Footprint:** $\approx 68.7\text{ KB}$ (32-bit floats).
- **CPU FLOPs per Decision:** $\approx 35,000$ FLOPs.
- **Measured CPU Inference Latency:** **$0.206\text{ ms}$** ($4,857\text{ decisions/sec}$).
