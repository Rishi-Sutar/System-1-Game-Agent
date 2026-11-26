"""Interactive Streamlit Dashboard for System 1 Temple Run Model."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import pandas as pd
import streamlit as st
import templerun_rl.constants as C
import templerun_rl.sim_env as sim

from agents.system1_agent import SystemOneAgent
from baselines.ppo_adapter import PPOAgent
from baselines.random_agent import RandomAgent
from baselines.rule_based_agent import RuleBasedAgent

st.set_page_config(
    page_title="System 1 Temple Run AI",
    page_icon="🏃",
    layout="wide",
)

st.title("🏃 System 1 Neural Decision Model — Temple Run AI")
st.markdown(
    """
    **Autonomous Dual-Encoder Decision Engine** built from scratch in PyTorch CPU.  
    Observes 39-dimensional continuous states, evaluates cosine similarity against candidate actions,
    and dispatches safe actions in **< 1.5 ms** on pure CPU.
    """
)

# Sidebar Configuration
st.sidebar.header("🕹️ Simulation Settings")
agent_choice = st.sidebar.selectbox(
    "Select Agent Policy",
    [
        "System 1 Stage 4 (Recovery - Ours)",
        "System 1 Stage 3 (Feedback - Ours)",
        "System 1 Stage 2 (Hard Neg - Ours)",
        "Rule-Based Agent",
        "PPO Baseline (Pretrained)",
        "Random (Masked)",
        "Random (Unmasked)",
    ],
)

seed = st.sidebar.number_input("Episode Random Seed", min_value=1, max_value=99999, value=42, step=1)
max_steps = st.sidebar.slider("Maximum Steps", min_value=50, max_value=5000, value=2000, step=50)


@st.cache_resource
def load_system1_agent(checkpoint_path: str | Path | None = None):
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        return SystemOneAgent(checkpoint_path=checkpoint_path)

    for candidate in (
        Path("checkpoints/stage4_recovery.pt"),
        Path("checkpoints/stage3_feedback.pt"),
        Path("checkpoints/stage2_hard_neg.pt"),
        Path("checkpoints/stage1_best.pt"),
    ):
        if candidate.exists():
            return SystemOneAgent(checkpoint_path=candidate)
    return SystemOneAgent()


def get_agent(choice: str, seed: int):
    if choice == "System 1 Stage 4 (Recovery - Ours)":
        p = Path("checkpoints/stage4_recovery.pt")
        return load_system1_agent(p if p.exists() else None)
    elif choice == "System 1 Stage 3 (Feedback - Ours)":
        return load_system1_agent(Path("checkpoints/stage3_feedback.pt"))
    elif choice == "System 1 Stage 2 (Hard Neg - Ours)":
        return load_system1_agent(Path("checkpoints/stage2_hard_neg.pt"))
    elif choice == "Rule-Based Agent":
        return RuleBasedAgent()
    elif choice == "PPO Baseline (Pretrained)":
        return PPOAgent()
    elif choice == "Random (Masked)":
        return RandomAgent(masked=True, seed=seed)
    else:
        return RandomAgent(masked=False, seed=seed)


tab_run, tab_inspect, tab_leaderboard = st.tabs(["🚀 Live Episode Run", "🔍 Decision Inspector", "🏆 Benchmark Leaderboard"])

with tab_run:
    if st.button("▶️ Execute Closed-Loop Episode", type="primary"):
        with st.spinner("Simulating closed-loop gameplay..."):
            agent = get_agent(agent_choice, seed)
            if hasattr(agent, "reset"):
                agent.reset()

            env = sim.TempleRunSimEnv()
            obs, info = env.reset(seed=seed)

            records = []
            stumbles = 0

            for step in range(max_steps):
                act = agent.predict(obs, info)
                tel = agent.get_telemetry() if hasattr(agent, "get_telemetry") else {}

                next_obs, reward, term, trunc, next_info = env.step(act)
                raw_st = next_info.get("raw_state", {})
                stumbles = int(raw_st.get("stumble_count", 0))

                records.append(
                    {
                        "step": step,
                        "action": int(act),
                        "action_name": C.Action(act).name,
                        "reward": float(reward),
                        "distance": float(raw_st.get("distance", 0.0)),
                        "velocity": float(raw_st.get("velocity", 0.0)),
                        "lane": float(raw_st.get("lane", 0.0)),
                        "latency_ms": float(tel.get("latency_ms", 0.0)),
                        "confidence": float(tel.get("confidence", 0.0)),
                        "is_turn": bool(obs[11] > 0.5),
                        "must_jump": bool(obs[6] > 0.5),
                        "must_slide": bool(obs[7] > 0.5),
                        "probabilities": tel.get("probabilities", []),
                    }
                )

                obs = next_obs
                info = next_info
                if term or trunc:
                    break

            df_run = pd.DataFrame(records)
            st.session_state["last_run"] = df_run

            # Summary Metrics
            final_dist = df_run["distance"].iloc[-1] if not df_run.empty else 0.0
            total_steps = len(df_run)
            mean_lat = df_run["latency_ms"].mean() if "latency_ms" in df_run else 0.0

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Final Distance", f"{final_dist:.1f} m")
            col2.metric("Steps Survived", total_steps)
            col3.metric("Stumble Count", stumbles)
            col4.metric("Mean Decision Latency", f"{mean_lat:.3f} ms" if mean_lat > 0 else "< 0.01 ms")

            # Trajectory Chart
            st.subheader("📈 Trajectory Progression")
            st.line_chart(df_run.set_index("step")[["distance", "velocity"]])

            # Action Distribution
            st.subheader("📊 Action Distribution")
            act_counts = df_run["action_name"].value_counts().reset_index()
            act_counts.columns = ["Action", "Count"]
            st.bar_chart(act_counts.set_index("Action"))

with tab_inspect:
    st.subheader("Neural State-Action Probability Inspector")
    if "last_run" in st.session_state and not st.session_state["last_run"].empty:
        df_run = st.session_state["last_run"]
        selected_step = st.slider("Select Step to Inspect", 0, len(df_run) - 1, 0)
        row = df_run.iloc[selected_step]

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Step {selected_step} Overview**")
            st.write(f"- **Executed Action**: `{row['action_name']}`")
            st.write(f"- **Distance**: `{row['distance']:.1f} m`")
            st.write(f"- **Current Lane**: `{row['lane']:.2f}`")
            st.write(f"- **Obstacle Flags**: Turn={row['is_turn']}, Jump={row['must_jump']}, Slide={row['must_slide']}")

        with c2:
            if row["probabilities"]:
                prob_df = pd.DataFrame(
                    {
                        "Action": [C.Action(i).name for i in range(C.N_ACTIONS)],
                        "Probability": row["probabilities"],
                    }
                )
                st.bar_chart(prob_df.set_index("Action"))
            else:
                st.info("Decision probabilities only tracked for System 1 neural model.")
    else:
        st.info("Execute a live episode in the 'Live Episode Run' tab first.")

with tab_leaderboard:
    st.subheader("🏆 Multi-Agent Benchmark Leaderboard")
    paired_summary_path = Path("results/paired_benchmark_summary.csv")
    checkpoint_summary_path = Path("results/paired_checkpoint_summary.csv")
    legacy_summary_path = Path("data/benchmark/benchmark_summary.json")

    if paired_summary_path.exists():
        bench_df = pd.read_csv(paired_summary_path)
        st.dataframe(bench_df, use_container_width=True)
    elif checkpoint_summary_path.exists():
        bench_df = pd.read_csv(checkpoint_summary_path)
        st.dataframe(bench_df, use_container_width=True)
    elif legacy_summary_path.exists():
        bench_df = pd.read_json(legacy_summary_path)
        st.dataframe(bench_df, use_container_width=True)
    else:
        st.info("No benchmark summary found. Run `scripts/independent_benchmark.py` to generate the paired benchmark leaderboard.")

    fig_dist = Path("results/figures/paired_distance_distribution.png")
    if not fig_dist.exists():
        fig_dist = Path("docs/figures/benchmark_survival_distance.png")
    if fig_dist.exists():
        st.image(str(fig_dist), caption="Survival Distance Comparison across Agents")

    fig_lat = Path("results/figures/latency_vs_distance.png")
    if not fig_lat.exists():
        fig_lat = Path("docs/figures/benchmark_latency_comparison.png")
    if fig_lat.exists():
        st.image(str(fig_lat), caption="Decision Latency vs Survival Performance")

