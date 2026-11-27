"""PyTorch Dataset implementation for Contrastive Decision Modeling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import templerun_rl.constants as C
import templerun_rl.obs as O
import torch
from torch.utils.data import Dataset


class ContrastiveDecisionDataset(Dataset):
    """PyTorch Dataset loading transition records for System 1 contrastive training.

    Transforms list columns (obs, action_mask, positive_actions, hard_negatives)
    into pre-allocated fixed-size tensors for zero-copy CPU minibatch creation.
    """

    def __init__(
        self,
        data_or_path: str | Path | pd.DataFrame,
        expected_obs_dim: int | None = None,
    ):
        if isinstance(data_or_path, (str, Path)):
            self.df = pd.read_parquet(data_or_path)
        else:
            self.df = data_or_path.copy().reset_index(drop=True)

        self.expected_obs_dim = expected_obs_dim
        self._preprocess()

    def _preprocess(self):
        """Pre-vectorize data into contiguous PyTorch tensors."""
        num_samples = len(self.df)

        # 1. State observations: (N, D) float32 where D is 39 (legacy) or 67 (39 + 4*7 history)
        obs_raw = np.array(self.df["obs"].tolist(), dtype=np.float32)
        if obs_raw.ndim != 2:
            raise ValueError(f"Expected 2D obs tensor, got shape {obs_raw.shape}")
        if self.expected_obs_dim is not None:
            assert obs_raw.shape == (num_samples, self.expected_obs_dim)
        else:
            allowed_dims = {O.OBS_LEN, O.full_obs_len(frame_stack=1, action_history_len=4)}
            if obs_raw.shape[1] not in allowed_dims:
                raise ValueError(
                    f"Unsupported obs width {obs_raw.shape[1]}; expected one of {sorted(allowed_dims)}"
                )
        self.state_dim = int(obs_raw.shape[1])
        self.states = torch.from_numpy(obs_raw)

        # 2. Action masks: (N, 7) bool
        mask_raw = np.array(self.df["action_mask"].tolist(), dtype=bool)
        self.action_masks = torch.from_numpy(mask_raw)

        # 3. Positive action multi-hot masks: (N, 7) bool
        pos_masks = np.zeros((num_samples, C.N_ACTIONS), dtype=bool)
        for i, pos_list in enumerate(self.df["positive_actions"]):
            for act in pos_list:
                if 0 <= act < C.N_ACTIONS:
                    pos_masks[i, act] = True
        self.positive_masks = torch.from_numpy(pos_masks)

        # 4. Hard negative multi-hot masks: (N, 7) bool
        hard_masks = np.zeros((num_samples, C.N_ACTIONS), dtype=bool)
        for i, hard_list in enumerate(self.df["hard_negatives"]):
            for act in hard_list:
                if 0 <= act < C.N_ACTIONS:
                    hard_masks[i, act] = True
        self.hard_negative_masks = torch.from_numpy(hard_masks)

        # 5. Executed actions and rewards
        self.executed_actions = torch.tensor(self.df["action"].to_numpy(), dtype=torch.long)
        self.rewards = torch.tensor(self.df["reward"].to_numpy(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "state": self.states[idx],
            "action_mask": self.action_masks[idx],
            "positive_mask": self.positive_masks[idx],
            "hard_negative_mask": self.hard_negative_masks[idx],
            "executed_action": self.executed_actions[idx],
            "reward": self.rewards[idx],
        }
