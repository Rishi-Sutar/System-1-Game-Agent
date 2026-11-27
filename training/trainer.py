"""Core Trainer for System 1 Dual-Encoder Model on CPU."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import templerun_rl.constants as C
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from models.contrastive_model import SystemOneContrastiveModel
from models.losses import ContrastiveDecisionLoss


class ContrastiveTrainer:
    """Trains the System 1 Dual-Encoder model using InfoNCE and Hard Negative Margin ranking."""

    def __init__(
        self,
        model: SystemOneContrastiveModel,
        loss_fn: ContrastiveDecisionLoss | None = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        margin: float = 0.5,
        hard_negative_weight: float = 0.5,
        device: str = "cpu",
        model_config: dict[str, Any] | None = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.model_config = dict(model_config) if model_config is not None else None
        self.loss_fn = loss_fn or ContrastiveDecisionLoss(
            margin=margin,
            hard_negative_weight=hard_negative_weight,
        )

        # AdamW with weight decay
        self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler: Any = None

    def train_epoch(self, dataloader: DataLoader) -> dict[str, float]:
        """Execute one complete training epoch over the dataset."""
        self.model.train()
        total_loss = 0.0
        total_infonce = 0.0
        total_margin = 0.0
        total_ortho = 0.0
        correct_top1 = 0
        avoided_hard_negs = 0
        valid_actions = 0
        total_samples = 0

        t0 = time.perf_counter()

        for batch in dataloader:
            states = batch["state"].to(self.device)
            action_masks = batch["action_mask"].to(self.device)
            pos_masks = batch["positive_mask"].to(self.device)
            hard_masks = batch["hard_negative_mask"].to(self.device)
            batch_size = states.shape[0]

            self.optimizer.zero_grad()

            # Forward pass through dual encoders and similarity matcher
            outputs = self.model(states, action_mask=action_masks)

            # Compute composite contrastive loss
            loss, metrics = self.loss_fn(
                outputs,
                positive_mask=pos_masks,
                hard_negative_mask=hard_masks,
                valid_mask=action_masks,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += metrics["loss_total"] * batch_size
            total_infonce += metrics["loss_infonce"] * batch_size
            total_margin += metrics["loss_margin"] * batch_size
            total_ortho += metrics.get("loss_ortho", 0.0) * batch_size

            # Evaluate decision accuracy
            probs = outputs["probabilities"]
            chosen_actions = torch.argmax(probs, dim=-1)  # (B,)

            # 1. Top-1 Contrastive Accuracy: Is chosen action in positive set?
            is_pos = pos_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            correct_top1 += int(is_pos.sum().item())

            # 2. Hard Negative Avoidance: Is chosen action NOT in hard negative set?
            is_hard_neg = hard_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            avoided_hard_negs += int((~is_hard_neg).sum().item())

            # 3. Validity: Is chosen action physically legal?
            is_valid = action_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            valid_actions += int(is_valid.sum().item())

            total_samples += batch_size

        if self.scheduler is not None:
            self.scheduler.step()

        elapsed = time.perf_counter() - t0

        return {
            "loss_total": total_loss / total_samples,
            "loss_infonce": total_infonce / total_samples,
            "loss_margin": total_margin / total_samples,
            "loss_ortho": total_ortho / total_samples,
            "accuracy_top1": correct_top1 / total_samples,
            "avoidance_hard_neg": avoided_hard_negs / total_samples,
            "validity_rate": valid_actions / total_samples,
            "temperature": float(self.model.temperature.item()),
            "time_sec": elapsed,
        }

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> dict[str, float]:
        """Evaluate model performance on held-out validation or test data."""
        self.model.eval()
        total_loss = 0.0
        total_infonce = 0.0
        total_margin = 0.0
        total_ortho = 0.0
        correct_top1 = 0
        avoided_hard_negs = 0
        valid_actions = 0
        total_samples = 0
        per_action_hits = [0] * C.N_ACTIONS
        per_action_totals = [0] * C.N_ACTIONS

        for batch in dataloader:
            states = batch["state"].to(self.device)
            action_masks = batch["action_mask"].to(self.device)
            pos_masks = batch["positive_mask"].to(self.device)
            hard_masks = batch["hard_negative_mask"].to(self.device)
            batch_size = states.shape[0]

            outputs = self.model(states, action_mask=action_masks)
            _loss, metrics = self.loss_fn(
                outputs,
                positive_mask=pos_masks,
                hard_negative_mask=hard_masks,
                valid_mask=action_masks,
            )

            total_loss += metrics["loss_total"] * batch_size
            total_infonce += metrics["loss_infonce"] * batch_size
            total_margin += metrics["loss_margin"] * batch_size
            total_ortho += metrics.get("loss_ortho", 0.0) * batch_size

            probs = outputs["probabilities"]
            chosen_actions = torch.argmax(probs, dim=-1)

            is_pos = pos_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            correct_top1 += int(is_pos.sum().item())

            is_hard_neg = hard_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            avoided_hard_negs += int((~is_hard_neg).sum().item())

            is_valid = action_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            valid_actions += int(is_valid.sum().item())

            for act_id in range(C.N_ACTIONS):
                has_pos = pos_masks[:, act_id]
                cnt = int(has_pos.sum().item())
                if cnt > 0:
                    per_action_totals[act_id] += cnt
                    per_action_hits[act_id] += int(((chosen_actions == act_id) & has_pos).sum().item())

            total_samples += batch_size

        per_action_acc = {
            C.Action(a).name: (per_action_hits[a] / per_action_totals[a] if per_action_totals[a] > 0 else 0.0)
            for a in range(C.N_ACTIONS)
        }
        rare_vals = [
            per_action_acc[C.Action(a).name]
            for a in range(C.N_ACTIONS)
            if a != int(C.Action.NOOP) and per_action_totals[a] > 0
        ]
        macro_rare_recall = float(sum(rare_vals) / len(rare_vals)) if rare_vals else 0.0

        return {
            "loss_total": total_loss / total_samples,
            "loss_infonce": total_infonce / total_samples,
            "loss_margin": total_margin / total_samples,
            "loss_ortho": total_ortho / total_samples,
            "accuracy_top1": correct_top1 / total_samples,
            "avoidance_hard_neg": avoided_hard_negs / total_samples,
            "validity_rate": valid_actions / total_samples,
            "macro_rare_recall": macro_rare_recall,
            "per_action_acc": per_action_acc,
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 10,
        checkpoint_dir: str | Path | None = None,
        early_stopping_patience: int | None = None,
        min_delta: float = 1e-4,
        verbose: bool = True,
    ) -> list[dict[str, Any]]:
        """Run training loop with cosine LR scheduling, checkpointing, and early stopping."""
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-5)
        history = []
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        ckpt_path: Path | None = None

        if checkpoint_dir:
            ckpt_path = Path(checkpoint_dir)
            ckpt_path.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)

            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss_total"],
                "train_acc": train_metrics["accuracy_top1"],
                "val_loss": val_metrics["loss_total"],
                "val_acc": val_metrics["accuracy_top1"],
                "val_macro_rare_recall": val_metrics["macro_rare_recall"],
                "val_per_action_acc": val_metrics["per_action_acc"],
                "val_avoid_hard_neg": val_metrics["avoidance_hard_neg"],
                "tau": train_metrics["temperature"],
                "epoch_time": train_metrics["time_sec"],
            }
            history.append(record)

            if verbose:
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} [{train_metrics['time_sec']:.2f}s] | "
                    f"Train Loss: {train_metrics['loss_total']:.4f} (Acc: {train_metrics['accuracy_top1']*100:.1f}%) | "
                    f"Val Loss: {val_metrics['loss_total']:.4f} (Acc: {val_metrics['accuracy_top1']*100:.1f}%, "
                    f"RareRec: {val_metrics['macro_rare_recall']*100:.1f}%, "
                    f"AvoidHard: {val_metrics['avoidance_hard_neg']*100:.1f}%) | "
                    f"tau: {train_metrics['temperature']:.3f}"
                )

            if val_metrics["loss_total"] < best_val_loss - min_delta:
                best_val_loss = val_metrics["loss_total"]
                epochs_without_improvement = 0
                if ckpt_path is not None:
                    self.save_checkpoint(ckpt_path / "best_model.pt", epoch=epoch, val_loss=best_val_loss)
            else:
                epochs_without_improvement += 1

            if early_stopping_patience is not None and epochs_without_improvement >= early_stopping_patience:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch} (best val_loss={best_val_loss:.4f}).")
                break

        if ckpt_path is not None:
            self.save_checkpoint(ckpt_path / "final_model.pt", epoch=history[-1]["epoch"], val_loss=val_metrics["loss_total"])
            best_file = ckpt_path / "best_model.pt"
            if best_file.exists():
                best_ckpt = torch.load(str(best_file), map_location=self.device)
                self.model.load_state_dict(best_ckpt["model_state_dict"])

        return history

    def save_checkpoint(self, path: Path, epoch: int, val_loss: float):
        """Save model weights and metadata."""
        payload: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "temperature": float(self.model.temperature.item()),
        }
        if self.model_config is not None:
            payload["model_config"] = dict(self.model_config)
        torch.save(payload, path)
