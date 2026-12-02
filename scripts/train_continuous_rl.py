"""Continuous Self-Improving RL Training with Multi-Iteration Model Promotion.

Trains a ModularResidualActorCritic iteratively in the Temple Run simulation.
Applies selective gradient updates only to maneuver branches that demonstrate
positive advantage, and promotes the candidate model to replace the champion
checkpoint only after sustaining a consecutive winning streak (K=3) across paired
evaluation seeds.

Usage:
    python scripts/train_continuous_rl.py --champion checkpoints/stage7_world_b.pt --total-episodes 100
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import templerun_rl.sim_env as sim
import torch

from data.long_run_generator import load_world_b_config
from game.action_controller import compute_action_mask
from models.residual_rl import ModularResidualActorCritic
from training.model_promoter import MultiIterationPromotionGate
from training.online_rl import SelectiveOnlineRLTrainer


def parse_args():
    p = argparse.ArgumentParser(description="Continuous RL Self-Improvement with Multi-Iteration Promotion Gate.")
    p.add_argument("--champion", default="checkpoints/stage7_world_b.pt", help="Path to initial champion checkpoint")
    p.add_argument("--total-episodes", type=int, default=100, help="Total continuous training episodes")
    p.add_argument("--eval-interval", type=int, default=20, help="Episodes between promotion evaluation cycles")
    p.add_argument("--required-streak", type=int, default=3, help="Consecutive winning cycles needed to promote")
    p.add_argument("--eval-seeds", type=int, default=30, help="Number of paired seeds per evaluation cycle")
    p.add_argument("--max-steps", type=int, default=3000, help="Max steps per training episode")
    p.add_argument("--lr", type=float, default=3e-4, help="Learning rate for residual heads")
    p.add_argument("--device", default="cpu", help="Device (cpu or cuda)")
    p.add_argument("--out-dir", default="checkpoints", help="Directory for checkpoints and archives")
    return p.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(1)
    np.random.seed(42)
    torch.manual_seed(42)

    champ_path = Path(args.champion)
    if not champ_path.exists():
        sys.exit(f"Champion checkpoint not found: {champ_path}")

    # Set up champion destination (e.g., checkpoints/champion.pt)
    active_champion_path = Path(args.out_dir) / "champion.pt"
    if not active_champion_path.exists() and champ_path.resolve() != active_champion_path.resolve():
        import shutil
        shutil.copy2(champ_path, active_champion_path)
        print(f"Initialized active champion: {active_champion_path} from {champ_path}")

    target_champion = active_champion_path if active_champion_path.exists() else champ_path

    print("=================================================================")
    print("   CONTINUOUS RL SELF-IMPROVEMENT & MULTI-ITERATION PROMOTION")
    print("=================================================================")
    print(f"Initial Champion : {target_champion}")
    print(f"Total Episodes   : {args.total_episodes}")
    print(f"Eval Interval    : Every {args.eval_interval} episodes")
    print(f"Required Streak  : {args.required_streak} consecutive winning cycles")
    print(f"Eval Seeds       : {args.eval_seeds} paired seeds")
    print("=================================================================\n")

    # 1. Instantiate Challenger Model and Selective Trainer
    challenger, spec = ModularResidualActorCritic.from_champion_checkpoint(
        champion_path=target_champion,
        device=args.device,
        freeze_base=True,
    )
    challenger.eval()
    trainer = SelectiveOnlineRLTrainer(
        model=challenger,
        lr=args.lr,
        critic_warmup_episodes=3,
        update_every_episodes=4,
        min_batch_steps=1024,
        device=args.device,
    )

    # 2. Instantiate Multi-Iteration Promotion Gate
    promoter = MultiIterationPromotionGate(
        champion_path=target_champion,
        archive_dir=Path(args.out_dir) / "archive",
        promotions_log_path=Path("results/promotions/promotion_log.json"),
        required_streak=args.required_streak,
        eval_max_steps=args.max_steps,
        allow_approach_turn=bool(spec.get("allow_approach_turn", True)),
    )

    # Setup training environment with World B physics and rich ridge mix
    sim_cfg = load_world_b_config()
    sim_cfg["narrow_prob"] = 0.75       # Ensure high ridge frequency for continuous learning
    sim_cfg["compound_prob"] = 0.20     # Include compound obstacle + ridge transitions
    env = sim.TempleRunSimEnv(config=sim_cfg, max_episode_steps=args.max_steps, action_history_len=4)

    eval_seed_pool = list(range(90000, 90000 + args.eval_seeds))
    total_promotions = 0
    t_start = time.perf_counter()

    for ep in range(args.total_episodes):
        ep_seed = 10000 + ep * 37
        obs, info = env.reset(seed=ep_seed)
        ep_reward = 0.0
        steps = 0
        narrow_steps = 0

        while steps < args.max_steps:
            valid_mask = compute_action_mask(obs[:39], allow_approach_turn=bool(spec.get("allow_approach_turn", True)))

            with torch.inference_mode():
                s_t = torch.from_numpy(obs).unsqueeze(0).float().to(args.device)
                m_t = torch.from_numpy(valid_mask).unsqueeze(0).bool().to(args.device)
                acts, logp, _, val, _ = challenger.get_action_and_value(s_t, m_t)

            act_int = int(acts.item())
            val_flt = float(val.item())
            logp_flt = float(logp.item())

            # Track narrow ridge steps
            narrow_norm = float(obs[29])
            if (0.10 <= narrow_norm <= 0.90) and (abs(narrow_norm - 0.5) > 0.05):
                narrow_steps += 1

            next_obs, rew, term, trunc, next_info = env.step(act_int)
            ep_reward += float(rew)
            steps += 1

            trainer.add_step(
                obs=obs,
                action=act_int,
                raw_reward=float(rew),
                terminated=bool(term),
                truncated=bool(trunc),
                action_mask=valid_mask,
                value=val_flt,
                log_prob=logp_flt,
                info=next_info,
            )

            obs = next_obs
            info = next_info
            if term or trunc:
                break

        # Post-episode selective gradient update
        update_res = trainer.update()
        allowed = [k for k, v in update_res.get("allowed_updates", {}).items() if v and k != "critic"]
        raw = info.get("raw_state", {})
        final_dist = float(raw.get("distance", 0.0) or 0.0)

        print(
            f"Ep {ep+1:03d}/{args.total_episodes:03d} | "
            f"Dist: {final_dist:6.1f}m | Steps: {steps:4d} | "
            f"RidgeSteps: {narrow_steps:3d} | "
            f"Status: {update_res.get('status')} | Updated: {allowed} | Loss: {update_res.get('mean_loss', 0.0):.4f}"
        )

        # Trigger Promotion Evaluation Cycle
        if (ep + 1) % args.eval_interval == 0:
            print(f"\n>>> Running Paired Evaluation Cycle against Champion ({len(eval_seed_pool)} seeds)...")
            promoted, cycle_res = promoter.step_promotion_gate(
                challenger=challenger,
                eval_seeds=eval_seed_pool,
                sim_config=sim_cfg,
                model_config=spec,
            )
            print(
                f">>> Cycle Result: {'PASS' if cycle_res.passed_cycle else 'FAIL'} | "
                f"Champ Med: {cycle_res.champion_median_dist:.1f}m | "
                f"Chall Med: {cycle_res.challenger_median_dist:.1f}m | "
                f"Delta: {cycle_res.median_delta_dist:+.1f}m | "
                f"WinRate: {cycle_res.challenger_win_rate*100:.1f}% | "
                f"Streak: {promoter.consecutive_wins}/{args.required_streak}\n"
            )
            if promoted:
                total_promotions += 1
                # Re-load challenger with fresh zero-residuals over the newly promoted champion
                challenger, spec = ModularResidualActorCritic.from_champion_checkpoint(
                    champion_path=promoter.champion_path,
                    device=args.device,
                    freeze_base=True,
                )
                trainer.reset_model(challenger)

    elapsed = time.perf_counter() - t_start
    print("=================================================================")
    print("              TRAINING COMPLETE")
    print("=================================================================")
    print(f"Total Time       : {elapsed / 60.0:.1f} minutes")
    print(f"Total Promotions : {total_promotions}")
    print(f"Final Champion   : {target_champion}")
    print("=================================================================")


if __name__ == "__main__":
    main()
