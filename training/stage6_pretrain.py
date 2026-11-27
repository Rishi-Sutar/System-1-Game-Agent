"""Stage 6 Contrastive Pretraining + Iterative Counterfactual DAgger Pipeline.

Trains 67-dimensional Dual-Encoder models (state_dim=67, hidden=(256, 128), d_emb=64)
from scratch using counterfactual-verified multi-start datasets and 2 rounds of DAgger
failure-lookback refinement independently for World A and World B.

Preserves all existing Stage 2/3/4/5 checkpoints and keeps Stage 3 as default.
Outputs:
  - checkpoints/stage6_dagger_a.pt (World A specialist, allow_approach_turn=False)
  - checkpoints/stage6_dagger_b.pt (World B specialist, allow_approach_turn=True)
  - checkpoints/stage6_dagger.pt   (primary Stage 6 alias -> World B)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import pandas as pd
import templerun_rl.constants as C
import torch
from torch.utils.data import DataLoader

from agents.system1_agent import SystemOneAgent
from baselines.ppo_adapter import PPOAgent
from data.dataset import ContrastiveDecisionDataset
from data.long_run_generator import (
    collect_counterfactual_dataset,
    collect_dagger_failures,
    get_stage6_model_config,
    make_sim_env,
)
from models.contrastive_model import SystemOneContrastiveModel
from models.losses import ContrastiveDecisionLoss
from training.trainer import ContrastiveTrainer
from training.weighted_sampler import build_weighted_sampler


def evaluate_policy_on_world(
    policy: Any,
    world: str,
    seeds: list[int],
    max_steps: int = 5000,
) -> dict[str, Any]:
    """Evaluate an agent deterministically on untouched validation seeds (start=0m)."""
    env = make_sim_env(world=world, max_steps=max_steps, action_history_len=4)
    dists: list[float] = []
    steps_list: list[int] = []
    collisions = 0
    truncations = 0
    death_types: dict[int, int] = {}

    for seed in seeds:
        obs, info = env.reset(seed=seed)
        if hasattr(policy, "reset"):
            policy.reset()
        ep_steps = 0
        for ep_steps in range(1, max_steps + 1):
            act = policy.predict(obs, info)
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                d = float(info.get("raw_state", {}).get("distance", 0.0))
                dists.append(d)
                steps_list.append(ep_steps)
                if term:
                    collisions += 1
                    dt = int(info.get("death_type") or -1)
                    death_types[dt] = death_types.get(dt, 0) + 1
                else:
                    truncations += 1
                break

    return {
        "episodes": len(seeds),
        "mean_dist": float(np.mean(dists)),
        "median_dist": float(np.median(dists)),
        "p10_dist": float(np.percentile(dists, 10)),
        "p90_dist": float(np.percentile(dists, 90)),
        "max_dist": float(np.max(dists)),
        "collision_rate": collisions / max(1, len(seeds)),
        "truncation_rate": truncations / max(1, len(seeds)),
        "mean_steps": float(np.mean(steps_list)),
        "death_types": death_types,
    }


def _train_contrastive_round(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model: SystemOneContrastiveModel,
    model_config: dict[str, Any],
    checkpoint_dir: Path,
    epochs: int,
    lr: float,
    batch_size: int = 128,
    seed: int = 42,
    early_stopping_patience: int = 6,
) -> tuple[SystemOneContrastiveModel, list[dict[str, Any]]]:
    """Run one balanced contrastive training or DAgger fine-tuning round."""
    torch.manual_seed(seed)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ContrastiveDecisionDataset(train_df, expected_obs_dim=model_config["state_dim"])
    val_ds = ContrastiveDecisionDataset(val_df, expected_obs_dim=model_config["state_dim"])

    multipliers = {
        int(C.Action.SLIDE): 1.3,
        int(C.Action.JUMP): 1.1,
        int(C.Action.STRAFE_LEFT): 1.2,
        int(C.Action.STRAFE_RIGHT): 1.2,
        int(C.Action.TURN_LEFT): 1.3,
        int(C.Action.TURN_RIGHT): 1.3,
    }
    sampler, _, _ = build_weighted_sampler(
        train_ds,
        max_weight=5.0,
        action_multipliers=multipliers,
        seed=seed,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    loss_fn = ContrastiveDecisionLoss(
        margin=0.6,
        hard_negative_weight=1.2,
        orthogonality_weight=0.04,
        orthogonality_target=0.25,
    )
    trainer = ContrastiveTrainer(
        model=model,
        loss_fn=loss_fn,
        lr=lr,
        weight_decay=1e-4,
        device="cpu",
        model_config=model_config,
    )
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        checkpoint_dir=checkpoint_dir,
        early_stopping_patience=early_stopping_patience,
        min_delta=1e-4,
        verbose=True,
    )
    return model, history


def _eval_baselines(world: str, val_seeds: list[int], val_eval_steps: int) -> dict[str, Any]:
    """Evaluate fixed legacy/competitor baselines on the same validation seeds."""
    w = world.strip().upper()
    baselines: dict[str, Any] = {}
    if w == "A":
        baselines["stage3"] = evaluate_policy_on_world(
            SystemOneAgent("checkpoints/stage3_feedback.pt"), world=w, seeds=val_seeds, max_steps=val_eval_steps
        )
        baselines["stage5c"] = evaluate_policy_on_world(
            SystemOneAgent("checkpoints/stage5_candidate_c.pt"), world=w, seeds=val_seeds, max_steps=val_eval_steps
        )
    else:
        baselines["stage5c"] = evaluate_policy_on_world(
            SystemOneAgent("checkpoints/stage5_candidate_c.pt"), world=w, seeds=val_seeds, max_steps=val_eval_steps
        )
        baselines["ppo_shipped"] = evaluate_policy_on_world(
            PPOAgent(), world=w, seeds=val_seeds, max_steps=val_eval_steps
        )
    return baselines


def run_stage6_for_world(
    world: str,
    train_episodes: int = 120,
    val_episodes: int = 30,
    dagger_rounds: int = 2,
    dagger_episodes: int = 100,
    dagger_steps: int = 2200,
    pretrain_epochs: int = 22,
    dagger_epochs: int = 12,
    val_eval_episodes: int = 30,
    val_eval_steps: int = 5000,
    workers: int = 4,
    data_dir: Path = Path("data/splits"),
    ckpt_dir: Path = Path("checkpoints"),
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """Execute full Stage 6 pretraining + DAgger pipeline for one world ('A' or 'B')."""
    w = world.strip().upper()
    val_seeds = [75000 + (0 if w == "A" else 2000) + i * 17 for i in range(val_eval_episodes)]
    final_out = ckpt_dir / f"stage6_dagger_{w.lower()}.pt"

    if reuse_existing and final_out.exists():
        print(f"\n[World {w}] Reusing existing Stage 6 checkpoint -> {final_out}")
        re_eval = evaluate_policy_on_world(
            SystemOneAgent(final_out, deterministic=True), world=w, seeds=val_seeds, max_steps=val_eval_steps
        )
        print(
            f"  [World {w} Reused Eval] mean={re_eval['mean_dist']:.1f}m | med={re_eval['median_dist']:.1f}m "
            f"| max={re_eval['max_dist']:.1f}m | dt={re_eval['death_types']}"
        )
        baselines = _eval_baselines(w, val_seeds, val_eval_steps)
        return {
            "world": w,
            "checkpoint": str(final_out),
            "val_seeds_count": len(val_seeds),
            "rounds": [{"round": "reused", "eval": re_eval, "ckpt": str(final_out)}],
            "baselines": baselines,
        }

    model_config = get_stage6_model_config(w)
    data_dir.mkdir(parents=True, exist_ok=True)
    work_dir = ckpt_dir / f"stage6_world_{w.lower()}"
    work_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / f"stage6_world_{w.lower()}_train.parquet"
    val_path = data_dir / f"stage6_world_{w.lower()}_val.parquet"

    if train_path.exists() and val_path.exists():
        print(f"\n[World {w}] Loading cached counterfactual splits from {train_path} and {val_path}")
        train_df = pd.read_parquet(train_path)
        val_df = pd.read_parquet(val_path)
    else:
        tr_seed = 50000 if w == "A" else 55000
        va_seed = 70000 if w == "A" else 72000
        print(f"\n[World {w}] Collecting counterfactual training dataset ({train_episodes} eps)...")
        train_df, st_tr = collect_counterfactual_dataset(
            world=w,
            num_episodes=train_episodes,
            max_steps=800,
            base_seed=tr_seed,
            workers=workers,
        )
        print(f"  Train stats: {st_tr}")
        val_df, st_va = collect_counterfactual_dataset(
            world=w,
            num_episodes=val_episodes,
            max_steps=800,
            base_seed=va_seed,
            curriculum_dists=(0.0, 1000.0, 3000.0),
            workers=workers,
        )
        print(f"  Val stats: {st_va}")
        train_df.to_parquet(train_path, index=False, engine="pyarrow")
        val_df.to_parquet(val_path, index=False, engine="pyarrow")

    # Initialize fresh 67-dim dual encoder from scratch
    model = SystemOneContrastiveModel(
        state_dim=model_config["state_dim"],
        num_actions=model_config["num_actions"],
        embedding_dim=model_config["embedding_dim"],
        state_hidden_dims=tuple(model_config["state_hidden_dims"]),
        action_hidden_dim=model_config["action_hidden_dim"],
        initial_temperature=0.10,
        learnable_temperature=True,
    )

    val_seeds = [75000 + (0 if w == "A" else 2000) + i * 17 for i in range(val_eval_episodes)]
    round_reports: list[dict[str, Any]] = []

    print(f"\n[World {w}] Round 0 (Supervised Pretrain on {len(train_df)} rows, val={len(val_df)} rows)...")
    r0_dir = work_dir / "round_0"
    model, hist0 = _train_contrastive_round(
        train_df=train_df,
        val_df=val_df,
        model=model,
        model_config=model_config,
        checkpoint_dir=r0_dir,
        epochs=pretrain_epochs,
        lr=1e-3,
        seed=42,
    )
    cand_ckpt = r0_dir / "best_model.pt"
    eval0 = evaluate_policy_on_world(
        SystemOneAgent(cand_ckpt, deterministic=True), world=w, seeds=val_seeds, max_steps=val_eval_steps
    )
    print(f"  [World {w} R0 Eval] mean={eval0['mean_dist']:.1f}m | med={eval0['median_dist']:.1f}m | max={eval0['max_dist']:.1f}m | dt={eval0['death_types']}")
    round_reports.append({"round": 0, "train_rows": len(train_df), "val_loss": min(h["val_loss"] for h in hist0), "eval": eval0, "ckpt": str(cand_ckpt)})

    best_score = eval0["mean_dist"]
    best_median = eval0["median_dist"]
    best_ckpt = cand_ckpt
    replay_df = train_df.copy()

    for r_idx in range(1, dagger_rounds + 1):
        mine_seed = (52000 if w == "A" else 57000) + (r_idx - 1) * 3000
        print(f"\n[World {w}] DAgger Round {r_idx}: Mining failures across {dagger_episodes} rollouts (seed {mine_seed}+)...")
        dag_df, dag_stats = collect_dagger_failures(
            checkpoint_path=best_ckpt,
            world=w,
            num_episodes=dagger_episodes,
            max_steps=dagger_steps,
            base_seed=mine_seed,
            lookback=7,
            workers=workers,
        )
        print(f"  [World {w} DAgger R{r_idx}] Mined {len(dag_df)} verified recovery rows | stats={dag_stats}")

        if dag_df.empty:
            continue

        # Weight recent DAgger failure recoveries cleanly (2x) while retaining full baseline replay
        dag_path = data_dir / f"stage6_world_{w.lower()}_dagger_r{r_idx}.parquet"
        dag_df.to_parquet(dag_path, index=False, engine="pyarrow")
        replay_df = pd.concat([replay_df, dag_df, dag_df], ignore_index=True)

        # Resume from the best selected checkpoint weights cleanly before fine-tuning
        best_payload = torch.load(str(best_ckpt), map_location="cpu")
        model.load_state_dict(best_payload["model_state_dict"])

        r_dir = work_dir / f"round_{r_idx}"
        lr_round = 3e-4 if r_idx == 1 else 1.5e-4
        model, hist_r = _train_contrastive_round(
            train_df=replay_df,
            val_df=val_df,
            model=model,
            model_config=model_config,
            checkpoint_dir=r_dir,
            epochs=dagger_epochs,
            lr=lr_round,
            seed=42 + r_idx,
            early_stopping_patience=5,
        )
        cand_ckpt = r_dir / "best_model.pt"
        eval_r = evaluate_policy_on_world(
            SystemOneAgent(cand_ckpt, deterministic=True), world=w, seeds=val_seeds, max_steps=val_eval_steps
        )
        print(f"  [World {w} R{r_idx} Eval] mean={eval_r['mean_dist']:.1f}m | med={eval_r['median_dist']:.1f}m | max={eval_r['max_dist']:.1f}m | dt={eval_r['death_types']}")
        round_reports.append({"round": r_idx, "train_rows": len(replay_df), "val_loss": min(h["val_loss"] for h in hist_r), "eval": eval_r, "ckpt": str(cand_ckpt), "dagger_stats": dag_stats})

        # Select best checkpoint by isolated validation gameplay mean distance (tie-break median)
        if eval_r["mean_dist"] > best_score or (
            abs(eval_r["mean_dist"] - best_score) < 25.0 and eval_r["median_dist"] > best_median
        ):
            best_score = eval_r["mean_dist"]
            best_median = eval_r["median_dist"]
            best_ckpt = cand_ckpt

    final_out = ckpt_dir / f"stage6_dagger_{w.lower()}.pt"
    shutil.copyfile(best_ckpt, final_out)
    print(f"\n[World {w}] Selected Stage 6 checkpoint -> {final_out} (val mean={best_score:.1f}m)")

    baselines = _eval_baselines(w, val_seeds, val_eval_steps)

    return {
        "world": w,
        "checkpoint": str(final_out),
        "val_seeds_count": len(val_seeds),
        "rounds": round_reports,
        "baselines": baselines,
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 6 Counterfactual DAgger Training")
    parser.add_argument("--world", choices=["A", "B", "both"], default="both")
    parser.add_argument("--train-episodes", type=int, default=120)
    parser.add_argument("--val-episodes", type=int, default=30)
    parser.add_argument("--dagger-rounds", type=int, default=2)
    parser.add_argument("--dagger-episodes", type=int, default=100)
    parser.add_argument("--dagger-steps", type=int, default=2200)
    parser.add_argument("--pretrain-epochs", type=int, default=22)
    parser.add_argument("--dagger-epochs", type=int, default=12)
    parser.add_argument("--val-eval-episodes", type=int, default=30)
    parser.add_argument("--val-eval-steps", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()

    summary: dict[str, Any] = {}
    worlds = ["A", "B"] if args.world == "both" else [args.world]

    for w in worlds:
        summary[f"world_{w.lower()}"] = run_stage6_for_world(
            world=w,
            train_episodes=args.train_episodes,
            val_episodes=args.val_episodes,
            dagger_rounds=args.dagger_rounds,
            dagger_episodes=args.dagger_episodes,
            dagger_steps=args.dagger_steps,
            pretrain_epochs=args.pretrain_epochs,
            dagger_epochs=args.dagger_epochs,
            val_eval_episodes=args.val_eval_episodes,
            val_eval_steps=args.val_eval_steps,
            workers=args.workers,
            reuse_existing=args.reuse_existing,
        )

    b_ckpt = Path("checkpoints/stage6_dagger_b.pt")
    if b_ckpt.exists():
        shutil.copyfile(b_ckpt, Path("checkpoints/stage6_dagger.pt"))

    Path("results").mkdir(exist_ok=True)
    report_path = Path("results/stage6_validation_summary.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Stage 6 summary -> {report_path}")


if __name__ == "__main__":
    main()
