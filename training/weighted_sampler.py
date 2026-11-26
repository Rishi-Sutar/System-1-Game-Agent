"""Rarity-weighted DataLoader sampler keyed on positive contrastive targets."""

from __future__ import annotations

from typing import Any

import numpy as np
import templerun_rl.constants as C
import torch
from torch.utils.data import WeightedRandomSampler

from data.dataset import ContrastiveDecisionDataset


def compute_positive_label_weights(
    positive_masks: torch.Tensor,
    max_weight: float = 8.0,
    action_multipliers: dict[int, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute inverse-square-root sample weights keyed on ground-truth positive actions.

    Each sample receives the maximum weight of any action in its ``positive_actions`` set:
        w_a = min(max_weight, mult_a * sqrt(N_NOOP / max(1, N_a))),   with w_NOOP = 1.0

    This preserves baseline exposure to straight-track NOOP transitions while amplifying
    rare maneuver targets (SLIDE, TURN_LEFT, TURN_RIGHT, JUMP, corrective STRAFE).
    """
    pos_np = positive_masks.detach().cpu().numpy().astype(bool)
    action_counts = pos_np.sum(axis=0)  # shape: (7,)
    noop_idx = int(C.Action.NOOP)
    n_noop = max(1, int(action_counts[noop_idx]))

    action_weights = np.ones(C.N_ACTIONS, dtype=np.float64)
    for act_id in range(C.N_ACTIONS):
        if act_id == noop_idx:
            action_weights[act_id] = 1.0
        else:
            cnt = max(1, int(action_counts[act_id]))
            raw_w = np.sqrt(float(n_noop) / float(cnt))
            if action_multipliers and act_id in action_multipliers:
                raw_w *= float(action_multipliers[act_id])
            action_weights[act_id] = float(min(max_weight, max(1.0, raw_w)))

    sample_weights = np.ones(len(pos_np), dtype=np.float64)
    for i in range(len(pos_np)):
        active = np.where(pos_np[i])[0]
        if len(active) > 0:
            sample_weights[i] = float(np.max(action_weights[active]))

    meta = {
        "raw_positive_counts": {C.Action(i).name: int(action_counts[i]) for i in range(C.N_ACTIONS)},
        "action_weights": {C.Action(i).name: round(float(action_weights[i]), 3) for i in range(C.N_ACTIONS)},
        "max_weight_cap": float(max_weight),
        "mean_sample_weight": float(np.mean(sample_weights)),
    }
    return sample_weights, meta


def build_weighted_sampler(
    dataset: ContrastiveDecisionDataset,
    max_weight: float = 8.0,
    action_multipliers: dict[int, float] | None = None,
    num_samples: int | None = None,
    seed: int = 42,
) -> tuple[WeightedRandomSampler, np.ndarray, dict[str, Any]]:
    """Construct a PyTorch WeightedRandomSampler keyed on positive contrastive labels."""
    sample_weights, meta = compute_positive_label_weights(
        dataset.positive_masks,
        max_weight=max_weight,
        action_multipliers=action_multipliers,
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    n_draws = len(dataset) if num_samples is None else int(num_samples)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=n_draws,
        replacement=True,
        generator=gen,
    )
    return sampler, sample_weights, meta


def summarize_sampled_indices(
    indices: list[int] | np.ndarray,
    positive_masks: torch.Tensor,
) -> dict[str, Any]:
    """Measure effective positive-label distribution and replacement duplication rate."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    total_draws = len(idx_arr)
    unique_count = len(np.unique(idx_arr))
    dataset_len = int(positive_masks.shape[0])

    sampled_pos = positive_masks[idx_arr].detach().cpu().numpy().astype(bool)
    sampled_counts = sampled_pos.sum(axis=0)
    total_pos_hits = max(1, int(sampled_counts.sum()))

    return {
        "total_draws": total_draws,
        "unique_samples_drawn": unique_count,
        "unique_coverage_ratio": float(unique_count / max(1, dataset_len)),
        "duplication_factor": float(total_draws / max(1, unique_count)),
        "sampled_positive_counts": {C.Action(i).name: int(sampled_counts[i]) for i in range(C.N_ACTIONS)},
        "sampled_positive_shares": {
            C.Action(i).name: round(float(sampled_counts[i] / total_pos_hits), 4) for i in range(C.N_ACTIONS)
        },
    }
