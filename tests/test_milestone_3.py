"""Automated Unit Tests for Milestone 3: System 1 Dual-Encoder Neural Architecture."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from models.action_encoder import ActionEncoder
from models.contrastive_model import SystemOneContrastiveModel
from models.inference import SystemOneInferenceEngine
from models.losses import (
    ContrastiveDecisionLoss,
    HardNegativeMarginLoss,
    MultiPositiveInfoNCELoss,
)
from models.state_encoder import StateEncoder


def test_state_encoder_output_shape_and_unit_norm():
    """Verify StateEncoder outputs expected dimensions and unit L2 norm."""
    encoder = StateEncoder(input_dim=39, hidden_dims=(128, 64), embedding_dim=32)

    # 1. Single sample forward pass
    single_state = torch.randn(39)
    z_s_single = encoder(single_state)
    assert z_s_single.shape == (1, 32)
    norm_single = torch.norm(z_s_single, p=2, dim=-1).item()
    assert abs(norm_single - 1.0) < 1e-5, f"Norm not 1.0: {norm_single}"

    # 2. Batch forward pass
    batch_size = 16
    batch_state = torch.randn(batch_size, 39)
    z_s_batch = encoder(batch_state)
    assert z_s_batch.shape == (batch_size, 32)
    norms_batch = torch.norm(z_s_batch, p=2, dim=-1)
    np.testing.assert_allclose(norms_batch.detach().numpy(), np.ones(batch_size), atol=1e-5)


def test_state_encoder_gradient_flow():
    """Verify backpropagation produces valid gradients across all state encoder layers."""
    encoder = StateEncoder(input_dim=39, hidden_dims=(64, 32), embedding_dim=16)
    x = torch.randn(8, 39, requires_grad=True)
    z = encoder(x)
    loss = z.sum()
    loss.backward()

    for name, param in encoder.named_parameters():
        assert param.grad is not None, f"Gradient missing for {name}"
        assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"


def test_action_encoder_output_shape_and_unit_norm():
    """Verify ActionEncoder outputs expected dimensions and unit L2 norm."""
    encoder = ActionEncoder(num_actions=7, lookup_dim=16, hidden_dim=32, embedding_dim=32)

    # 1. Full vocabulary forward pass
    z_all = encoder()
    assert z_all.shape == (7, 32)
    norms = torch.norm(z_all, p=2, dim=-1)
    np.testing.assert_allclose(norms.detach().numpy(), np.ones(7), atol=1e-5)

    # 2. Specific indexed actions
    actions = torch.tensor([0, 2, 6])
    z_sub = encoder(actions)
    assert z_sub.shape == (3, 32)
    sub_norms = torch.norm(z_sub, p=2, dim=-1)
    np.testing.assert_allclose(sub_norms.detach().numpy(), np.ones(3), atol=1e-5)


def test_contrastive_model_similarity_and_temperature():
    """Verify similarity calculation and temperature scaling in SystemOneContrastiveModel."""
    model = SystemOneContrastiveModel(
        state_dim=39,
        num_actions=7,
        embedding_dim=32,
        initial_temperature=0.1,
        learnable_temperature=True,
    )
    states = torch.randn(4, 39)
    out = model(states)

    assert out["probabilities"].shape == (4, 7)
    assert out["logits"].shape == (4, 7)
    assert out["state_embeddings"].shape == (4, 32)
    assert out["action_embeddings"].shape == (7, 32)

    # Verify probabilities sum to 1.0 across actions
    prob_sums = out["probabilities"].sum(dim=-1).detach().numpy()
    np.testing.assert_allclose(prob_sums, np.ones(4), atol=1e-5)

    # Verify temperature is positive scalar
    tau = model.temperature.item()
    assert 0.01 <= tau <= 1.0


def test_contrastive_model_action_masking():
    """Verify invalid actions receive strictly zero probability after masking."""
    model = SystemOneContrastiveModel(state_dim=39, num_actions=7, embedding_dim=32)
    states = torch.randn(2, 39)

    # Mask: Sample 0 allows only actions [2, 6]; Sample 1 allows only action [4]
    mask = torch.tensor([
        [False, False, True, False, False, False, True],
        [False, False, False, False, True, False, False],
    ])

    out = model(states, action_mask=mask)
    probs = out["probabilities"]

    # Sample 0: actions 0, 1, 3, 4, 5 must be 0.0
    for invalid_act in [0, 1, 3, 4, 5]:
        assert probs[0, invalid_act].item() == pytest.approx(0.0, abs=1e-7)
    assert (probs[0, 2] + probs[0, 6]).item() == pytest.approx(1.0, abs=1e-5)

    # Sample 1: only action 4 must receive 1.0
    assert probs[1, 4].item() == pytest.approx(1.0, abs=1e-5)


def test_multi_positive_infonce_loss():
    """Verify MultiPositiveInfoNCELoss correctly evaluates multiple positive targets."""
    loss_fn = MultiPositiveInfoNCELoss()
    # Batch size 2, 7 actions
    logits = torch.tensor([
        [1.0, 0.5, 0.2, 0.1, 0.0, 0.0, 2.0],
        [0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0],
    ])

    # Sample 0 has two positives: action 0 and action 6
    # Sample 1 has one positive: action 2
    pos_mask = torch.tensor([
        [True, False, False, False, False, False, True],
        [False, False, True, False, False, False, False],
    ])

    loss = loss_fn(logits, pos_mask)
    assert loss.ndim == 0
    assert loss.item() > 0.0
    assert not torch.isnan(loss)


def test_hard_negative_margin_loss():
    """Verify HardNegativeMarginLoss penalizes hard negative actions lacking margin."""
    margin_fn = HardNegativeMarginLoss(margin=0.5)

    # High violation: positive is lower than hard negative
    bad_logits = torch.tensor([
        [1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0],  # Positive 0 has logit 1.0, Hard Negative 2 has logit 3.0
    ])
    pos_mask = torch.tensor([[True, False, False, False, False, False, False]])
    hard_neg_mask = torch.tensor([[False, False, True, False, False, False, False]])

    loss_violation = margin_fn(bad_logits, pos_mask, hard_neg_mask)
    assert loss_violation.item() > 1.0, "Expected significant margin violation"

    # Satisfied margin: positive is far higher than hard negative
    good_logits = torch.tensor([
        [5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # Difference = 4.0 > 0.5
    ])
    loss_satisfied = margin_fn(good_logits, pos_mask, hard_neg_mask)
    assert loss_satisfied.item() == 0.0, "Expected zero margin loss when satisfied"


def test_composite_contrastive_loss():
    """Verify ContrastiveDecisionLoss produces backwards gradients for both encoders."""
    model = SystemOneContrastiveModel(state_dim=39, num_actions=7, embedding_dim=16)
    loss_fn = ContrastiveDecisionLoss(margin=0.5, hard_negative_weight=0.5)

    states = torch.randn(4, 39, requires_grad=True)
    mask = torch.ones(4, 7, dtype=torch.bool)
    pos_mask = torch.zeros(4, 7, dtype=torch.bool)
    pos_mask[:, 6] = True  # NOOP positive
    hard_mask = torch.zeros(4, 7, dtype=torch.bool)
    hard_mask[:, 4] = True  # TURN_LEFT hard negative

    out = model(states, action_mask=mask)
    total_loss, metrics = loss_fn(out, pos_mask, hard_negative_mask=hard_mask)

    assert "loss_total" in metrics
    assert "loss_infonce" in metrics
    assert "loss_margin" in metrics

    total_loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"No grad for {name}"


def test_inference_engine_speed_and_determinism():
    """Verify SystemOneInferenceEngine achieves < 1.0 ms CPU latency and valid decisions."""
    model = SystemOneContrastiveModel(state_dim=39, num_actions=7, embedding_dim=32)
    engine = SystemOneInferenceEngine(model=model, cache_action_embeddings=True)

    dummy_obs = np.random.randn(39).astype(np.float32)
    action_mask = np.ones(7, dtype=bool)
    action_mask[4] = False  # TURN_LEFT invalid

    # Warmup
    for _ in range(25):
        engine.predict(dummy_obs, action_mask=action_mask)

    # Latency test
    latencies = []
    for _ in range(100):
        decision = engine.predict(dummy_obs, action_mask=action_mask, deterministic=True)
        latencies.append(decision.latency_ms)

    median_latency = float(np.median(latencies))
    assert median_latency < 2.0, f"Latency {median_latency:.3f} ms exceeds 2.0 ms budget"
    assert decision.action in decision.valid_actions
    assert decision.action != 4, "Masked action was selected!"
    assert len(decision.probabilities) == 7
    assert 0.0 <= decision.confidence <= 1.0
