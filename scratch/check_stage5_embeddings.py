"""Compare action embeddings of Stage 3, Stage 4, Stage 5B, and Stage 5C."""

from pathlib import Path

import templerun_rl.constants as C
import torch

from models.contrastive_model import SystemOneContrastiveModel

ckpts = {
    "Stage 3": "checkpoints/stage3_feedback.pt",
    "Stage 4": "checkpoints/stage4_recovery.pt",
    "Stage 5B": "checkpoints/stage5_candidate_b.pt",
    "Stage 5C": "checkpoints/stage5_candidate_c.pt",
}

print("=" * 75)
print("ACTION EMBEDDING COSINE SIMILARITIES COMPARISON")
print("=" * 75)

for name, path in ckpts.items():
    p = Path(path)
    if not p.exists():
        continue
    data = torch.load(p, map_location="cpu")
    state_dict = data["model_state_dict"]
    model = SystemOneContrastiveModel(state_dim=39, num_actions=7, embedding_dim=32)
    model.load_state_dict(state_dict)
    model.eval()
    
    with torch.no_grad():
        z_a = model.action_encoder() # shape: (7, 32)
        # Cosine similarity matrix
        sim_mat = torch.mm(z_a, z_a.t()).numpy()
        
    tl = int(C.Action.TURN_LEFT)
    tr = int(C.Action.TURN_RIGHT)
    jmp = int(C.Action.JUMP)
    sld = int(C.Action.SLIDE)
    sl = int(C.Action.STRAFE_LEFT)
    sr = int(C.Action.STRAFE_RIGHT)
    noop = int(C.Action.NOOP)
    
    print(f"\n{name} ({path}):")
    print(f"  cos(TURN_L, TURN_R)   : {sim_mat[tl, tr]:+.4f}")
    print(f"  cos(JUMP, SLIDE)      : {sim_mat[jmp, sld]:+.4f}")
    print(f"  cos(STRAFE_L, STRAFE_R): {sim_mat[sl, sr]:+.4f}")
    print(f"  cos(NOOP, STRAFE_L)   : {sim_mat[noop, sl]:+.4f}")
    print(f"  cos(NOOP, STRAFE_R)   : {sim_mat[noop, sr]:+.4f}")
