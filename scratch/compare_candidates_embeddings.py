"""Compare action embedding geometry across Stage 3, Candidate B, and Candidate C."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(r"d:\project\System-1-model")
SIM_SRC = PROJECT_ROOT / "TempleRun-RL" / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SIM_SRC))

import templerun_rl.constants as C
import torch

from models.contrastive_model import SystemOneContrastiveModel


def load_model(p):
    ckpt = torch.load(str(p), map_location="cpu")
    sd = ckpt["model_state_dict"]
    emb = sd["action_encoder.projection.3.weight"].shape[0]
    m = SystemOneContrastiveModel(state_dim=39, num_actions=7, embedding_dim=emb)
    m.load_state_dict(sd)
    m.eval()
    return m

ckpts = {
    "Stage 3": PROJECT_ROOT / "checkpoints" / "stage3_feedback.pt",
    "Candidate B": PROJECT_ROOT / "checkpoints" / "stage4_candidate_b.pt",
    "Candidate C (Ortho)": PROJECT_ROOT / "checkpoints" / "stage4_candidate_c.pt",
}

action_names = [C.Action(i).name for i in range(C.N_ACTIONS)]
tl_idx = int(C.Action.TURN_LEFT)
tr_idx = int(C.Action.TURN_RIGHT)
j_idx = int(C.Action.JUMP)
s_idx = int(C.Action.SLIDE)
sl_idx = int(C.Action.STRAFE_LEFT)
sr_idx = int(C.Action.STRAFE_RIGHT)

print(f"{'Checkpoint':<22} {'cos(TL, TR)':<14} {'cos(JUMP, SLIDE)':<18} {'cos(SL, SR)':<14} {'Temperature':<12}")
print("-" * 80)

for name, path in ckpts.items():
    if not path.exists():
        print(f"{name:<22} NOT FOUND")
        continue
    m = load_model(path)
    with torch.no_grad():
        za = m.action_encoder().cpu().numpy()
    sim = za @ za.T
    tau = float(m.temperature.item())
    print(f"{name:<22} {sim[tl_idx, tr_idx]:<14.4f} {sim[j_idx, s_idx]:<18.4f} {sim[sl_idx, sr_idx]:<14.4f} {tau:<12.5f}")
