"""Core Trainer for System 1 Dual-Encoder Model on CPU."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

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
    ):
        self.model = model.to(device)
        self.device = device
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
        correct_top1 = 0
        avoided_hard_negs = 0
        valid_actions = 0
        total_samples = 0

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

            probs = outputs["probabilities"]
            chosen_actions = torch.argmax(probs, dim=-1)

            is_pos = pos_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            correct_top1 += int(is_pos.sum().item())

            is_hard_neg = hard_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            avoided_hard_negs += int((~is_hard_neg).sum().item())

            is_valid = action_masks.gather(1, chosen_actions.unsqueeze(1)).squeeze(1)
            valid_actions += int(is_valid.sum().item())

            total_samples += batch_size

        return {
            "loss_total": total_loss / total_samples,
            "loss_infonce": total_infonce / total_samples,
            "loss_margin": total_margin / total_samples,
            "accuracy_top1": correct_top1 / total_samples,
            "avoidance_hard_neg": avoided_hard_negs / total_samples,
            "validity_rate": valid_actions / total_samples,
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 10,
        checkpoint_dir: str | Path | None = None,
        verbose: bool = True,
    ) -> list[dict[str, Any]]:
        """Run full training loop with learning rate scheduling and checkpointing."""
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-5)
        history = []
        best_val_loss = float("inf")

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
                    f"AvoidHard: {val_metrics['avoidance_hard_neg']*100:.1f}%) | "
                    f"tau: {train_metrics['temperature']:.3f}"
                )

            # Checkpoint best model
            if checkpoint_dir and val_metrics["loss_total"] < best_val_loss:
                best_val_loss = val_metrics["loss_total"]
                self.save_checkpoint(Path(checkpoint_dir) / "best_model.pt", epoch=epoch, val_loss=best_val_loss)

        if checkpoint_dir:
            self.save_checkpoint(Path(checkpoint_dir) / "final_model.pt", epoch=epochs, val_loss=val_metrics["loss_total"])

        return history

    def save_checkpoint(self, path: Path, epoch: int, val_loss: float):
        """Save model weights and metadata."""
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_loss": val_loss,
                "temperature": float(self.model.temperature.item()),
            },
            path,
        )
