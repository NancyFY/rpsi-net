"""Tests pinning the behaviour of the loss terms and the model contract.

Several of these encode bugs that were present in the original prototype; if a
future refactor reintroduces one, the corresponding test fails.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rpsi.config import LossConfig, ModelConfig
from rpsi.data.signals import motion_energy, work_debt
from rpsi.losses import ContrastivePhysioLoss
from rpsi.metrics import auroc, low_motion_auroc
from rpsi.models.mcpinn import MultimodalContrastivePINN


@pytest.fixture
def batch():
    torch.manual_seed(0)
    n, dim = 8, 16
    z_p = torch.nn.functional.normalize(torch.randn(n, dim), dim=1)
    z_k = torch.nn.functional.normalize(torch.randn(n, dim), dim=1)
    return n, z_p, z_k


# ------------------------------------------------------------------ shapes --
def test_model_returns_three_tuple_and_bounded_rpsi():
    model = MultimodalContrastivePINN(latent_dim=32)
    physio, acc = torch.randn(4, 2, 512), torch.randn(4, 3, 512)
    z_p, z_k, rpsi = model(physio, acc)  # must still unpack as a 3-tuple
    assert z_p.shape == (4, 32) and z_k.shape == (4, 32)
    assert rpsi.shape == (4, 1)
    assert torch.all((rpsi >= 0) & (rpsi <= 1))
    assert torch.allclose(z_p.norm(dim=1), torch.ones(4), atol=1e-5)


@pytest.mark.parametrize("pooling", ["attention", "stats", "avg"])
def test_all_pooling_modes_run(pooling):
    model = MultimodalContrastivePINN(config=ModelConfig(latent_dim=16, pooling=pooling))
    _, _, rpsi = model(torch.randn(2, 2, 256), torch.randn(2, 3, 256))
    assert rpsi.shape == (2, 1)


def test_attention_pooling_distinguishes_signals_average_pooling_cannot():
    """Two windows with equal mean but opposite dynamics must not collide."""
    from rpsi.models.encoder import SignalEncoder1D

    t = torch.linspace(0, 8 * np.pi, 512)
    rising = torch.stack([torch.sin(t), torch.linspace(-1, 1, 512)]).unsqueeze(0)
    falling = torch.stack([torch.sin(t), torch.linspace(1, -1, 512)]).unsqueeze(0)

    enc = SignalEncoder1D(2, latent_dim=16, pooling="attention").eval()
    with torch.no_grad():
        a, b = enc(rising), enc(falling)
    assert torch.norm(a - b) > 1e-4


# ------------------------------------------------------------- supervision --
def test_zero_weight_windows_do_not_affect_the_supervised_term(batch):
    n, z_p, z_k = batch
    loss = ContrastivePhysioLoss(LossConfig())
    rpsi = torch.rand(n, 1)
    target = torch.rand(n)
    motion = torch.zeros(n)
    zeros, aro = torch.zeros(n), torch.zeros(n)

    w_all = torch.ones(n)
    w_half = torch.ones(n)
    w_half[n // 2 :] = 0.0

    # Corrupt the targets of the zero-weight half; the term must not move.
    corrupted = target.clone()
    corrupted[n // 2 :] = 1.0 - corrupted[n // 2 :]

    a = loss(z_p, z_k, rpsi, target, w_half, motion, zeros, aro).supervised
    b = loss(z_p, z_k, rpsi, corrupted, w_half, motion, zeros, aro).supervised
    assert torch.allclose(a, b, atol=1e-6)
    assert not torch.allclose(a, loss(z_p, z_k, rpsi, target, w_all, motion, zeros, aro).supervised)


def test_all_zero_weights_yield_finite_gradient_safe_loss(batch):
    n, z_p, z_k = batch
    loss = ContrastivePhysioLoss(LossConfig())
    terms = loss(
        z_p,
        z_k,
        torch.rand(n, 1),
        torch.rand(n),
        torch.zeros(n),
        torch.zeros(n),
        torch.zeros(n),
        torch.zeros(n),
    )
    assert torch.isfinite(terms.total)
    assert float(terms.supervised) == 0.0


# -------------------------------------------------------------- contrastive --
def test_contrastive_is_inactive_when_nobody_is_moving(batch):
    """Regression test: the original loss aligned physiology to kinematics on
    every window, including seated cognitive tasks where there is no motion to
    align to."""
    n, z_p, z_k = batch
    loss = ContrastivePhysioLoss(LossConfig())
    terms = loss(
        z_p,
        z_k,
        torch.rand(n, 1),
        torch.rand(n),
        torch.ones(n),
        motion=torch.zeros(n),
        work_debt=torch.zeros(n),
        arousal=torch.zeros(n),
    )
    assert float(terms.contrastive) == 0.0
    assert float(terms.n_anchors) == 0.0


def test_contrastive_activates_for_moving_windows(batch):
    n, z_p, z_k = batch
    loss = ContrastivePhysioLoss(LossConfig())
    terms = loss(
        z_p,
        z_k,
        torch.rand(n, 1),
        torch.rand(n),
        torch.ones(n),
        motion=torch.ones(n),
        work_debt=torch.zeros(n),
        arousal=torch.zeros(n),
    )
    assert float(terms.contrastive) > 0
    assert float(terms.n_anchors) == n


def test_same_session_columns_are_excluded_from_negatives(batch):
    """Overlapping windows from one recording are near-duplicates, not negatives."""
    n, z_p, z_k = batch
    loss = ContrastivePhysioLoss(LossConfig())
    motion = torch.ones(n)
    all_same = torch.zeros(n, dtype=torch.long)
    all_distinct = torch.arange(n)

    shared = loss(
        z_p,
        z_k,
        torch.rand(n, 1),
        torch.rand(n),
        torch.ones(n),
        motion,
        torch.zeros(n),
        torch.zeros(n),
        session=all_same,
    ).contrastive
    distinct = loss(
        z_p,
        z_k,
        torch.rand(n, 1),
        torch.rand(n),
        torch.ones(n),
        motion,
        torch.zeros(n),
        torch.zeros(n),
        session=all_distinct,
    ).contrastive

    # With every negative masked out the problem is trivial, so the loss floors.
    assert float(shared) < float(distinct)
    assert float(shared) == pytest.approx(0.0, abs=1e-5)


# ------------------------------------------------------------------ physics --
def test_physics_cap_penalises_high_rpsi_during_work(batch):
    n, z_p, z_k = batch
    loss = ContrastivePhysioLoss(LossConfig())
    args = (torch.rand(n), torch.ones(n), torch.ones(n))  # target, weight, motion
    high = loss(
        z_p, z_k, torch.ones(n, 1), *args, work_debt=torch.ones(n), arousal=torch.zeros(n)
    ).physics_cap
    low = loss(
        z_p, z_k, torch.zeros(n, 1), *args, work_debt=torch.ones(n), arousal=torch.zeros(n)
    ).physics_cap
    assert float(high) > 0.5
    assert float(low) == pytest.approx(0.0)


def test_physics_cap_is_bounded_and_label_free(batch):
    """The original penalty multiplied predictions by raw 1/64 g accelerometer
    counts, so its magnitude depended on sensor units and it consulted labels."""
    n, z_p, z_k = batch
    loss = ContrastivePhysioLoss(LossConfig())
    for target in (torch.zeros(n), torch.ones(n), torch.rand(n)):
        cap = loss(
            z_p,
            z_k,
            torch.rand(n, 1),
            target,
            torch.ones(n),
            torch.rand(n),
            torch.rand(n),
            torch.rand(n),
        ).physics_cap
        assert 0.0 <= float(cap) <= 1.0


def test_physics_floor_is_suppressed_during_recovery(batch):
    """A still, highly aroused participant recovering from a sprint must not be
    pushed towards a high RPSI."""
    n, z_p, z_k = batch
    loss = ContrastivePhysioLoss(LossConfig())
    common = (torch.zeros(n, 1), torch.zeros(n), torch.ones(n), torch.zeros(n))
    recovering = loss(
        z_p, z_k, *common, work_debt=torch.ones(n), arousal=torch.ones(n)
    ).physics_floor
    stressed = loss(
        z_p, z_k, *common, work_debt=torch.zeros(n), arousal=torch.ones(n)
    ).physics_floor
    assert float(recovering) == pytest.approx(0.0)
    assert float(stressed) > 0.5


def test_loss_backpropagates():
    model = MultimodalContrastivePINN(latent_dim=16)
    loss = ContrastivePhysioLoss(LossConfig())
    z_p, z_k, rpsi = model(torch.randn(6, 2, 256), torch.randn(6, 3, 256))
    terms = loss(
        z_p,
        z_k,
        rpsi,
        torch.rand(6),
        torch.ones(6),
        torch.rand(6),
        torch.rand(6),
        torch.rand(6),
        session=torch.arange(6),
    )
    terms.total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


# ------------------------------------------------------------------ physics features --
def test_work_debt_decays_after_motion_stops():
    motion = np.concatenate([np.ones(20), np.zeros(40)])
    debt = work_debt(motion, hop_s=15.0, tau_s=180.0)
    assert debt[19] == pytest.approx(1.0, abs=1e-6)
    assert debt[20] > 0.8, "debt must persist immediately after exercise ends"
    assert debt[-1] < 0.3, "debt must eventually decay"
    assert np.all(np.diff(debt[20:]) <= 1e-9), "decay must be monotonic"


def test_work_debt_is_causal():
    """Future motion must never influence the present, or real-time use breaks."""
    quiet = np.zeros(30)
    later_burst = quiet.copy()
    later_burst[25:] = 1.0
    a = work_debt(quiet, 15.0, 180.0)
    b = work_debt(later_burst, 15.0, 180.0)
    assert np.allclose(a[:25], b[:25])


def test_motion_energy_ignores_gravity_offset():
    fs, n = 32.0, 32 * 120
    still = np.zeros((n, 3))
    still[:, 2] = 1.0  # 1 g of gravity, no movement
    energy = motion_energy(still, fs, 60.0, 15.0)
    assert np.all(energy < 1e-6)


def test_motion_energy_increases_with_movement():
    fs, n = 32.0, 32 * 120
    rng = np.random.default_rng(0)
    quiet = motion_energy(np.zeros((n, 3)), fs, 60.0, 15.0)
    active = motion_energy(rng.normal(0, 0.3, (n, 3)), fs, 60.0, 15.0)
    assert active.mean() > quiet.mean()
    assert np.all((active >= 0) & (active < 1))


# ------------------------------------------------------------------ metrics --
def test_auroc_matches_known_values():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == pytest.approx(1.0)
    assert auroc([0, 0, 1, 1], [0.4, 0.3, 0.2, 0.1]) == pytest.approx(0.0)
    assert auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert np.isnan(auroc([1, 1, 1], [0.1, 0.2, 0.3]))


def test_low_motion_auroc_restricts_to_the_confuser_subset():
    is_stress = np.array([1, 1, 0, 0, 0, 0])
    motion = np.array([0.0, 0.1, 0.05, 0.1, 0.9, 0.95])
    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.0, 0.0])
    result = low_motion_auroc(is_stress, scores, motion, threshold=0.2)
    assert result["n"] == 4
    assert result["n_stress"] == 2 and result["n_exercise"] == 2
    assert result["auroc"] == pytest.approx(1.0)


# ------------------------------------------------------- validity metrics --
def test_within_session_auroc_uses_only_stress_blocks():
    """The momentary metric must ignore exercise windows entirely."""
    from rpsi.metrics import within_session_auroc

    block = np.array(["stress_task", "stress_rest", "exercise_work", "exercise_recovery"])
    scores = np.array([0.9, 0.1, 0.99, 0.0])
    out = within_session_auroc(block, scores)
    assert out["n"] == 2 and out["n_task"] == 1 and out["n_rest"] == 1
    assert out["auroc"] == pytest.approx(1.0)


def test_within_session_auroc_is_nan_without_stress_blocks():
    from rpsi.metrics import within_session_auroc

    out = within_session_auroc(np.array(["exercise_work"] * 4), np.arange(4.0))
    assert out["n"] == 0 and np.isnan(out["auroc"])


def test_pre_protocol_auroc_detects_session_identity_leakage():
    """A model that separates conditions before the protocol starts is using a
    session-level cue, not physiology. The probe must surface that."""
    from rpsi.metrics import pre_protocol_auroc

    block = np.array(["baseline"] * 4 + ["stress_task"] * 4)
    is_stress = np.array([1, 1, 0, 0, 1, 1, 0, 0], dtype=float)
    leaky = np.array([0.9, 0.8, 0.1, 0.2, 0.5, 0.5, 0.5, 0.5])
    clean = np.array([0.5, 0.5, 0.5, 0.5, 0.9, 0.9, 0.1, 0.1])

    assert pre_protocol_auroc(is_stress, leaky, block)["auroc"] == pytest.approx(1.0)
    assert pre_protocol_auroc(is_stress, clean, block)["auroc"] == pytest.approx(0.5)


def test_evaluate_predictions_includes_validity_metrics_when_blocks_given():
    from rpsi.metrics import evaluate_predictions

    n = 8
    block = np.array(["baseline", "stress_task", "stress_rest", "exercise_work"] * 2)
    out = evaluate_predictions(
        np.random.rand(n),
        np.random.rand(n),
        np.ones(n),
        np.array([1.0, 1, 1, 0] * 2),
        np.random.rand(n),
        block_type=block,
    )
    assert "within_session" in out and "pre_protocol" in out
    assert "within_session" not in evaluate_predictions(
        np.random.rand(n),
        np.random.rand(n),
        np.ones(n),
        np.array([1.0, 1, 1, 0] * 2),
        np.random.rand(n),
    )


# ----------------------------------------------- ranking + adversarial terms --
def test_ranking_term_only_compares_windows_from_the_same_recording():
    """Cross-recording pairs must not contribute: they are the shortcut."""
    n = 4
    z = torch.nn.functional.normalize(torch.randn(n, 8), dim=1)
    loss = ContrastivePhysioLoss(LossConfig())
    rpsi = torch.tensor([[0.1], [0.9], [0.1], [0.9]])  # wrongly ordered in pairs 0-1, 2-3
    target = torch.tensor([0.9, 0.1, 0.9, 0.1])
    common = (target, torch.ones(n), torch.zeros(n), torch.zeros(n), torch.zeros(n))

    same = loss(z, z, rpsi, *common, session=torch.zeros(n, dtype=torch.long)).ranking
    distinct = loss(z, z, rpsi, *common, session=torch.arange(n)).ranking
    assert float(same) > 0.0, "violations inside one recording must be penalised"
    assert float(distinct) == pytest.approx(0.0), "no same-recording pairs => no term"


def test_ranking_term_is_zero_when_ordering_is_correct():
    n = 4
    z = torch.nn.functional.normalize(torch.randn(n, 8), dim=1)
    loss = ContrastivePhysioLoss(LossConfig())
    rpsi = torch.tensor([[0.9], [0.1], [0.9], [0.1]])
    target = torch.tensor([0.9, 0.1, 0.9, 0.1])
    terms = loss(
        z,
        z,
        rpsi,
        target,
        torch.ones(n),
        torch.zeros(n),
        torch.zeros(n),
        torch.zeros(n),
        session=torch.zeros(n, dtype=torch.long),
    )
    assert float(terms.ranking) == pytest.approx(0.0)


def test_ranking_term_ignores_zero_weight_windows():
    n = 4
    z = torch.nn.functional.normalize(torch.randn(n, 8), dim=1)
    loss = ContrastivePhysioLoss(LossConfig())
    rpsi = torch.tensor([[0.1], [0.9], [0.1], [0.9]])
    target = torch.tensor([0.9, 0.1, 0.9, 0.1])
    terms = loss(
        z,
        z,
        rpsi,
        target,
        torch.zeros(n),
        torch.zeros(n),
        torch.zeros(n),
        torch.zeros(n),
        session=torch.zeros(n, dtype=torch.long),
    )
    assert float(terms.ranking) == pytest.approx(0.0)


def test_adversarial_term_acts_only_on_baseline_windows():
    n = 6
    z = torch.nn.functional.normalize(torch.randn(n, 8), dim=1)
    loss = ContrastivePhysioLoss(LossConfig())
    args = (torch.rand(n), torch.ones(n), torch.zeros(n), torch.zeros(n), torch.zeros(n))
    logit = torch.zeros(n, 1)
    is_stress = torch.tensor([1.0, 0, 1, 0, 1, 0])

    none_baseline = loss(
        z,
        z,
        torch.rand(n, 1),
        *args,
        adversary_logit=logit,
        is_baseline=torch.zeros(n),
        is_stress=is_stress,
    ).adversarial
    all_baseline = loss(
        z,
        z,
        torch.rand(n, 1),
        *args,
        adversary_logit=logit,
        is_baseline=torch.ones(n),
        is_stress=is_stress,
    ).adversarial
    assert float(none_baseline) == pytest.approx(0.0)
    assert float(all_baseline) == pytest.approx(np.log(2), abs=1e-4)  # chance logits


def test_gradient_reversal_flips_the_encoder_gradient():
    from rpsi.models.mcpinn import GradientReversal

    x = torch.ones(3, requires_grad=True)
    (GradientReversal(1.0)(x) * 2).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -2.0))


def test_tachogram_recovers_a_known_heart_rate():
    from rpsi.data.signals import tachogram

    fs, rate = 64.0, 1.25  # 75 bpm
    t = np.arange(0, 60, 1 / fs)
    rr = tachogram(np.sin(2 * np.pi * rate * t), fs)
    assert rr.shape == t.shape
    assert np.median(rr) == pytest.approx(1 / rate, rel=0.05)


def test_baseline_reference_centres_on_the_opening_period():
    from rpsi.data.signals import baseline_reference

    fs = 4.0
    x = np.concatenate(
        [
            np.full(int(120 * fs), 5.0) + np.random.default_rng(0).normal(0, 0.1, int(120 * fs)),
            np.full(int(120 * fs), 9.0),
        ]
    )
    z = baseline_reference(x, fs, baseline_s=120.0)
    assert abs(np.median(z[: int(120 * fs)])) < 0.5, "baseline period should sit near zero"
    assert np.median(z[int(120 * fs) :]) > 2.0, "later elevation must be expressed as a rise"


# --------------------------------------- the adversary sees the head's input --
def test_adversary_reads_every_input_the_head_reads():
    """No input path may reach the prediction without passing the adversary.

    The v0.2.0 model handed the head ``[joint, aux]`` but the adversary only
    ``joint``, leaving the five HRV/arousal scalars as an unpoliced route from
    recording identity to the output. Measured leakage through that route was
    AUROC 0.625 on pre-protocol windows.
    """
    model = MultimodalContrastivePINN(config=ModelConfig(latent_dim=16), n_aux=5)
    physio, acc = torch.randn(4, 2, 256), torch.randn(4, 3, 256)
    aux = torch.randn(4, 5)

    _, head_in = model._encode(physio, acc, aux)
    assert head_in.shape[1] == 16 * 2 + 5
    assert model.adversary[0].in_features == head_in.shape[1]

    _, logit = model.forward_with_adversary(physio, acc, aux)
    assert logit.shape == (4, 1)


def test_adversarial_gradient_reaches_the_auxiliary_path():
    """The aux projection is what makes the reversal act on the aux features.

    A gradient reversal applied to a raw input tensor is a no-op: a leaf with no
    parameters has nothing to update. Interposing a projection gives the
    adversary parameters it can push on, so this asserts the reversed gradient
    actually lands there.
    """
    model = MultimodalContrastivePINN(config=ModelConfig(latent_dim=16), n_aux=5)
    _, logit = model.forward_with_adversary(
        torch.randn(4, 2, 256), torch.randn(4, 3, 256), torch.randn(4, 5)
    )
    logit.sum().backward()
    grads = [p.grad for p in model.aux_proj.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)


def test_aux_projection_can_be_disabled_for_ablation():
    cfg = ModelConfig(latent_dim=16, aux_projection=False)
    model = MultimodalContrastivePINN(config=cfg, n_aux=5)
    assert not list(model.aux_proj.parameters())
    _, _, rpsi = model(torch.randn(2, 2, 256), torch.randn(2, 3, 256), torch.randn(2, 5))
    assert rpsi.shape == (2, 1)


# ------------------------------------------------- baseline-enriched sampler --
def _toy_manifest(n_stress_base, n_stress_task, n_ex_base, n_ex_work):
    import pandas as pd

    rows = (
        [("STRESS", "baseline")] * n_stress_base
        + [("STRESS", "stress_task")] * n_stress_task
        + [("AEROBIC", "baseline")] * n_ex_base
        + [("AEROBIC", "exercise_work")] * n_ex_work
    )
    return pd.DataFrame(rows, columns=["condition", "block_type"])


def test_sampler_enriches_baseline_windows_to_the_requested_share():
    from rpsi.data.dataset import sampler_weights

    manifest = _toy_manifest(40, 400, 60, 700)  # baseline is 8.3% of the corpus
    w = sampler_weights(manifest, balance_conditions=True, baseline_fraction=0.25)
    p = w / w.sum()
    is_base = (manifest["block_type"] == "baseline").to_numpy()
    assert p[is_base].sum() == pytest.approx(0.25, abs=1e-9)


def test_baseline_enrichment_does_not_unbalance_the_conditions():
    """Baseline windows are not split evenly across conditions.

    Boosting them after condition balancing would therefore reintroduce the
    imbalance the balancing exists to remove; the weights are assigned per
    (condition x baseline) cell so both constraints hold at once.
    """
    from rpsi.data.dataset import sampler_weights

    manifest = _toy_manifest(40, 400, 60, 700)
    w = sampler_weights(manifest, balance_conditions=True, baseline_fraction=0.25)
    p = w / w.sum()
    is_stress = (manifest["condition"] == "STRESS").to_numpy()
    assert p[is_stress].sum() == pytest.approx(0.5, abs=1e-9)


def test_sampler_without_enrichment_reproduces_condition_balance():
    from rpsi.data.dataset import _condition_balance_weights, sampler_weights

    manifest = _toy_manifest(40, 400, 60, 700)
    a = sampler_weights(manifest, balance_conditions=True, baseline_fraction=0.0)
    b = _condition_balance_weights(manifest)
    assert np.allclose(a / a.sum(), b / b.sum())


# ------------------------------------------ reference-span selection (item 5) --
def test_quiet_reference_start_skips_a_moving_opening():
    """The opening of a recording is instrumentation, not rest.

    Here the first two minutes move and the next two are still; the reference
    must land on the still span, not on the leading one.
    """
    from rpsi.data.signals import quiet_reference_start

    hop, win, base = 15.0, 60.0, 120.0
    motion = np.concatenate([np.full(8, 0.7), np.full(8, 0.02), np.full(8, 0.5)])
    start = quiet_reference_start(motion, hop, win, base, limit_s=8 * hop + base)
    assert start >= 120.0


def test_quiet_reference_start_never_looks_past_the_protocol():
    from rpsi.data.signals import quiet_reference_start

    motion = np.concatenate([np.full(20, 0.6), np.zeros(20)])  # quiet only after t=300
    start = quiet_reference_start(motion, 15.0, 60.0, 120.0, limit_s=300.0)
    assert start + 120.0 <= 300.0


def test_baseline_reference_honours_the_start_offset():
    from rpsi.data.signals import baseline_reference

    fs = 4.0
    x = np.concatenate([np.full(int(120 * fs), 0.0), np.full(int(120 * fs), 5.0)])
    z = baseline_reference(x, fs, baseline_s=120.0, start_s=120.0)
    assert np.median(z[int(120 * fs) :]) == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------- adversary schedule/scope --
def test_adversary_lambda_ramps_from_zero_to_one():
    from rpsi.train import adversary_lambda

    values = [adversary_lambda(e, 10, ramp=True) for e in range(10)]
    assert values[0] == pytest.approx(0.0, abs=1e-9)
    assert values[-1] > 0.99
    assert all(b >= a for a, b in zip(values, values[1:], strict=False))


def test_adversary_lambda_is_constant_when_the_ramp_is_off():
    from rpsi.train import adversary_lambda

    assert [adversary_lambda(e, 10, ramp=False) for e in range(3)] == [1.0, 1.0, 1.0]


# ------------------------------------------------- interchangeable encoders --
@pytest.mark.parametrize("arch", ["dilated", "tcn", "resnet"])
def test_every_encoder_returns_the_same_shape(arch):
    from rpsi.models.encoder import build_encoder

    cfg = ModelConfig(latent_dim=16, encoder=arch, tcn_channels=12, tcn_levels=4)
    enc = build_encoder(arch, 3, cfg)
    assert enc(torch.randn(2, 3, 512)).shape == (2, 16)


@pytest.mark.parametrize("arch", ["dilated", "tcn", "resnet"])
def test_the_full_model_runs_on_every_encoder(arch):
    cfg = ModelConfig(latent_dim=16, encoder=arch, tcn_channels=12, tcn_levels=4)
    model = MultimodalContrastivePINN(config=cfg, n_aux=5)
    z_p, z_k, rpsi = model(torch.randn(2, 2, 512), torch.randn(2, 3, 512), torch.randn(2, 5))
    assert z_p.shape == (2, 16) and z_k.shape == (2, 16)
    assert torch.all((rpsi >= 0) & (rpsi <= 1))


def test_unknown_encoder_raises():
    from rpsi.models.encoder import build_encoder

    with pytest.raises(ValueError, match="unknown encoder"):
        build_encoder("lstm", 3, ModelConfig())


def test_tcn_is_causal():
    """A TCN output may not depend on samples that come after it.

    This is the property that makes the body deployable on a stream, and it is
    easy to lose silently: symmetric padding on a dilated convolution lets the
    kernel read forward in time, and nothing about the loss would complain.
    """
    from rpsi.models.encoder import TCNEncoder1D

    enc = TCNEncoder1D(2, latent_dim=8, channels=8, levels=3, kernel_size=3, stem_stride=1).eval()
    x = torch.randn(1, 2, 256)
    with torch.no_grad():
        before = enc.blocks(x)
        x[0, :, 200:] += 10.0  # perturb the future only
        after = enc.blocks(x)
    assert torch.allclose(before[..., :200], after[..., :200], atol=1e-5)
    assert not torch.allclose(before[..., 200:], after[..., 200:], atol=1e-5)


def test_the_default_encoder_is_not_causal():
    """Stated as a contrast, so the difference is pinned rather than assumed."""
    from rpsi.models.encoder import SignalEncoder1D

    enc = SignalEncoder1D(2, latent_dim=8, channels=(8, 8), kernel_sizes=(5, 5), dilations=(1, 2))
    enc = enc.eval()
    x = torch.randn(1, 2, 256)
    with torch.no_grad():
        before = enc.blocks(x)
        x[0, :, 200:] += 10.0
        after = enc.blocks(x)

    # Outputs are strided, so locate the last one whose window starts before the
    # perturbation and check the future has reached backwards into it.
    stride = 256 / before.shape[-1]
    last_past = int(200 / stride) - 1
    assert not torch.allclose(before[..., last_past], after[..., last_past], atol=1e-5), (
        "same-padded convolutions should read forward in time"
    )


def test_receptive_fields_differ_by_an_order_of_magnitude():
    """The comparison only means something if the bodies really do differ.

    A 60 s window at 32 Hz is 1920 samples. The default body sees 3.5 s of it at
    once, the TCN the whole window, the ResNet about a fifth.
    """
    from rpsi.models.encoder import build_encoder, receptive_field_s

    fields = {
        arch: receptive_field_s(build_encoder(arch, 3, ModelConfig(encoder=arch)))
        for arch in ("dilated", "tcn", "resnet")
    }
    assert fields["dilated"] < 5.0
    assert fields["resnet"] > 2 * fields["dilated"]
    assert fields["tcn"] >= 60.0


def test_encoder_sizes_are_within_a_factor_of_two():
    """Otherwise the comparison would be measuring capacity, not architecture."""
    from rpsi.models.encoder import build_encoder

    sizes = [
        sum(p.numel() for p in build_encoder(a, 3, ModelConfig(encoder=a)).parameters())
        for a in ("dilated", "tcn", "resnet")
    ]
    assert max(sizes) / min(sizes) < 2.0


def test_tcn_stays_causal_through_the_strided_stem():
    """The stem shortens the sequence; it must not let the future leak backwards.

    The canonical TCN keeps full resolution and costs 37 minutes per epoch on
    this input. The stem is how that is made affordable, so it is exactly the
    kind of shortcut that could silently cost the property the body exists for.
    """
    from rpsi.models.encoder import TCNEncoder1D

    enc = TCNEncoder1D(2, latent_dim=8, channels=8, levels=3, kernel_size=3, stem_stride=4).eval()
    x = torch.randn(1, 2, 512)
    with torch.no_grad():
        before = enc.blocks(x)
        x[0, :, 256:] += 10.0
        after = enc.blocks(x)

    cut = 256 // 4  # the stem maps input sample t to output position t // stride
    assert torch.allclose(before[..., : cut - 1], after[..., : cut - 1], atol=1e-5)
    assert not torch.allclose(before[..., cut:], after[..., cut:], atol=1e-5)


def test_tcn_stem_preserves_full_window_context():
    from rpsi.config import ModelConfig
    from rpsi.models.encoder import TCNEncoder1D

    cfg = ModelConfig()
    enc = TCNEncoder1D(
        3,
        channels=cfg.tcn_channels,
        levels=cfg.tcn_levels,
        kernel_size=cfg.tcn_kernel_size,
        stem_stride=cfg.tcn_stem_stride,
    )
    assert enc.receptive_field >= 1920, "one output position must still see the whole window"
