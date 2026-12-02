"""Run System 1 Agent directly on physical Android phone playing Temple Run.

Usage:
    python scripts/device/run_system1_real.py --checkpoint checkpoints/stage7_world_b.pt --episodes 10
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))

import numpy as np
import templerun_rl.constants as C
from templerun_rl.env import TempleRunEnv

from agents.device_bridge import DeviceSystemOneBridge
from agents.system1_agent import SystemOneAgent


def main():
    p = argparse.ArgumentParser(description="Play Temple Run on a real phone with System 1 Agent.")
    p.add_argument("--checkpoint", default="checkpoints/stage7_world_b.pt", help="System 1 checkpoint path")
    p.add_argument("--episodes", type=int, default=10, help="Number of episodes to play")
    p.add_argument("--device-index", type=int, default=0, help="Device index (offset 0 -> 9999/9998)")
    p.add_argument("--step-dt", type=float, default=0.1, help="Control interval (0.1 = 10Hz, 0.05 = 20Hz)")
    p.add_argument("--max-steps", type=int, default=15000, help="Max episode steps (~15-20km)")
    p.add_argument("--turn-cooldown", type=int, default=3, help="Cooldown steps after a turn")
    p.add_argument(
        "--turn-approach",
        dest="turn_approach",
        action="store_true",
        default=True,
        help="Enable proactive turn buffering on straight approaches (default: True)",
    )
    p.add_argument(
        "--no-turn-approach",
        dest="turn_approach",
        action="store_false",
        help="Disable proactive turn buffering on straight approaches",
    )
    p.add_argument(
        "--auto-restart",
        dest="auto_restart",
        action="store_true",
        default=True,
        help="Automatically send RunAgainClicked / PlayFromMenu on episode reset/recovery (default: True)",
    )
    p.add_argument(
        "--no-auto-restart",
        dest="auto_restart",
        action="store_false",
        help="Disable automatic reset/restart bytes (wait passively for manual restart)",
    )
    p.add_argument("--online-rl", action="store_true", default=False, help="Enable online self-improving RL during runs")
    p.add_argument("--eval-interval", type=int, default=25, help="Episodes between promotion evaluation cycles")
    p.add_argument("--required-streak", type=int, default=3, help="Consecutive winning cycles needed to promote")
    p.add_argument("--rl-lr", type=float, default=3e-4, help="Learning rate for residual RL layer")
    p.add_argument("--critic-warmup", type=int, default=3, help="Initial episodes updating critic only before actor updates")
    p.add_argument("--update-every", type=int, default=4, help="Completed episodes per batched PPO update after warmup")
    p.add_argument("--log-dir", default=None, help="Directory to save telemetry logs")
    args = p.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        sys.exit(f"Checkpoint not found at: {ckpt_path}")

    target_ckpt = ckpt_path
    if args.online_rl and ckpt_path.name != "champion.pt":
        active_champion_path = ckpt_path.parent / "champion.pt"
        if not active_champion_path.exists() and ckpt_path.resolve() != active_champion_path.resolve():
            shutil.copy2(ckpt_path, active_champion_path)
            print(f"[Online RL] Initialized mutable champion: {active_champion_path} from {ckpt_path}")
        elif active_champion_path.exists():
            print(f"[Online RL] Resuming existing mutable champion: {active_champion_path} (preserving {ckpt_path})")
        target_ckpt = active_champion_path

    print("=================================================================")
    print("      SYSTEM 1 GAME AGENT — REAL-DEVICE EXECUTION")
    print("=================================================================")
    print(f"Loading checkpoint: {target_ckpt}")
    print(f"Turn approach buffering: {args.turn_approach}")
    print(f"Auto-restart: {args.auto_restart}")
    agent = SystemOneAgent(checkpoint_path=target_ckpt, allow_approach_turn=args.turn_approach)

    ports = C.device_ports(args.device_index)
    print(f"Connecting to phone at 127.0.0.1 (state={ports['state_port']}, action={ports['action_port']})...")

    try:
        env = TempleRunEnv(
            host="127.0.0.1",
            state_port=ports["state_port"],
            action_port=ports["action_port"],
            max_episode_steps=args.max_steps,
            reward_mode="distance",
            step_dt=args.step_dt,
            frame_stack=1,
            action_history_len=4,
            turn_cooldown=args.turn_cooldown,
            auto_connect=True,
            auto_restart=args.auto_restart,
            freeze_timeout=20.0,
            reset_timeout=10.0,
        )
    except (RuntimeError, OSError) as e:
        print(f"\n[Error connecting to device]: {e}")
        print("Please run `python scripts/device/check_device_ready.py` to verify your ADB and Frida connection.")
        return 1

    trainer = None
    promoter = None
    if args.online_rl:
        from models.residual_rl import ModularResidualActorCritic
        from training.model_promoter import MultiIterationPromotionGate
        from training.online_rl import SelectiveOnlineRLTrainer

        print("[Online RL] Initializing Modular Residual Actor-Critic & Selective Trainer...")
        challenger, _spec = ModularResidualActorCritic.from_champion_checkpoint(
            champion_path=target_ckpt,
            device="cpu",
            freeze_base=True,
        )
        challenger.eval()
        trainer = SelectiveOnlineRLTrainer(
            model=challenger,
            lr=args.rl_lr,
            critic_warmup_episodes=args.critic_warmup,
            update_every_episodes=args.update_every,
            min_batch_steps=1024,
            device="cpu",
        )
        promoter = MultiIterationPromotionGate(
            champion_path=target_ckpt,
            required_streak=args.required_streak,
            allow_approach_turn=args.turn_approach,
        )

    runner = DeviceSystemOneBridge(
        agent=agent,
        env=env,
        log_dir=args.log_dir,
        max_steps_per_episode=args.max_steps,
        allow_approach_turn=args.turn_approach,
        trainer=trainer,
        promoter=promoter,
        eval_interval=args.eval_interval,
        auto_restart=args.auto_restart,
        enable_adb_ad_check=True,
    )

    all_dists: list[float] = []
    all_scores: list[int] = []

    try:
        for ep in range(args.episodes):
            print(f"\n--- Episode {ep+1}/{args.episodes} ---")
            summary = runner.play_episode(episode_idx=ep + 1)
            if summary.get("degraded_skipped"):
                print("  Skipped: device remained degraded / blocked on ad or popup.")
                continue

            dist = summary["distance_gained"]
            score = summary["score_gained"]
            all_dists.append(dist)
            all_scores.append(score)

            print(
                f"  Finished: distance={dist:.1f}m | score={score} | steps={summary['steps']} "
                f"| latency={summary['latency_median_ms']:.3f}ms | death_type={summary['death_type']}"
            )

        print("\n=================================================================")
        print("                   DEVICE SESSION SUMMARY")
        print("=================================================================")
        print(f"Episodes:    {len(all_dists)}")
        if all_dists:
            print(f"Mean Dist:   {np.mean(all_dists):.1f} m")
            print(f"Median Dist: {np.median(all_dists):.1f} m")
            print(f"Max Dist:    {np.max(all_dists):.1f} m")
            print(f"Mean Score:  {np.mean(all_scores):.0f}")
            print(f"Max Score:   {np.max(all_scores)}")

    finally:
        env.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
