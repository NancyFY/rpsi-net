"""Typed configuration objects for the RPSI pipeline.

Every knob that affects a scientific result lives here so that a run can be
reproduced from a single YAML file. ``Config.from_yaml`` is strict: unknown keys
raise, because a silently-ignored typo in a config is a reproducibility bug.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "SignalConfig",
    "WindowConfig",
    "PhysicsConfig",
    "LabelConfig",
    "ModelConfig",
    "LossConfig",
    "TrainConfig",
    "Config",
]


@dataclass
class SignalConfig:
    """Resampling / filtering of the raw Empatica E4 streams."""

    target_fs: float = 32.0
    """Common grid all signals are resampled onto, in Hz.

    32 Hz is the accelerometer's native rate and comfortably above the Nyquist
    requirement for the BVP band of interest (0.5-8 Hz), so BVP is decimated
    rather than the ACC being interpolated up.
    """

    bvp_band: tuple[float, float] = (0.5, 8.0)
    """Band-pass applied to BVP before windowing (Hz)."""

    eda_lowpass: float = 1.0
    """Low-pass applied to EDA before resampling (Hz)."""

    eda_phasic_highpass: float = 0.05
    """Cut-off separating the phasic (SCR) component of EDA from the tonic level."""

    physio_channels: tuple[str, ...] = ("bvp", "eda", "ibi")
    """Physiology channels fed to the encoder.

    ``ibi`` is an instantaneous inter-beat-interval trace derived from the BVP by
    peak detection. Without it the encoder would have to learn beat detection
    from scratch to access heart-rate variability, which is the single most
    informative cue for cognitive load in a motionless person.
    """
    kinematic_channels: tuple[str, ...] = ("acc_x", "acc_y", "acc_z")

    acc_counts_per_g: float = 64.0
    """The E4 stores acceleration in 1/64 g units (see the dataset Data_Dictionary)."""

    robust_scale: bool = True
    """Scale each channel rather than feeding raw units to the encoder.

    Per-window standardisation would destroy the amplitude information that
    distinguishes a resting window from an exercising one, so scaling is always
    computed over a whole session -- see ``scaling`` for the reference point.
    """

    scaling: str = "baseline"
    """``baseline`` or ``session``.

    ``session`` centres each channel on its whole-session median. That is
    invariant to which recording this is, but it cannot express "elevated
    relative to this person's resting state" -- and that relative quantity is
    what separates a stressed minute from a calm one *within* one session.

    ``baseline`` centres on the participant's own pre-protocol rest instead.
    Measured motivation: an arousal proxy built this way scores 0.717 on
    within-session task-vs-rest, while a model trained on session-centred inputs
    scored 0.566. See ``docs/MIGRATION.md``.
    """

    aux_features: bool = True
    """Supply per-window HRV and arousal scalars directly to the regression head.

    These are cheap, physiologically canonical, and were previously computed for
    the physics residuals but never shown to the model.
    """

    require_physio: bool = True
    """Skip sessions missing a configured physiology channel.

    Several folders in the release contain only a subset of the streams. Filling
    the gap with zeros lets such a session contribute windows that look
    physiologically flat, which silently biases every metric; refusing them is
    the safer default.
    """


@dataclass
class WindowConfig:
    """Sliding-window segmentation."""

    length_s: float = 60.0
    hop_s: float = 15.0
    min_coverage: float = 0.9
    """Reject windows where less than this fraction of samples are finite."""


@dataclass
class PhysicsConfig:
    """Parameters of the physical priors used by the PINN residuals.

    The governing idea is that observed autonomic strain has two additive
    drivers: metabolic demand created by mechanical work, and psychological
    arousal. Mechanical work is directly observable from the accelerometer;
    crucially its *metabolic consequence outlives the motion itself*, which is
    what ``work_tau_s`` models.
    """

    motion_scale_g: float = 0.25
    """Motion energy (std of acceleration, in g) that maps to ~63% saturation.

    Calibrated against the release rather than guessed. Measured per-window
    across-axis mean standard deviation, in g:

    ============  ======  ======  ======
    condition     p25     median  p75
    ============  ======  ======  ======
    stress        0.014   0.060   0.157
    aerobic       0.117   0.249   0.392
    anaerobic     0.120   0.319   0.421
    ============  ======  ======  ======

    A scale of 0.25 g places the resting median near 0.2 and the exercising
    median near 0.63. An earlier value of 0.05 g saturated every window to ~1
    and destroyed the physics priors, which depend on this quantity being
    informative rather than merely bounded.
    """

    work_tau_s: float = 180.0
    """Time constant of the exponential 'metabolic work debt' memory, in seconds.

    Without this term the physics prior would wrongly permit a high RPSI during
    post-exercise recovery, when motion has stopped but strain has not.
    """

    arousal_eda_weight: float = 1.0
    arousal_hr_weight: float = 1.0
    arousal_scale: float = 2.0
    """Divisor applied to the summed arousal z-scores before squashing."""

    baseline_s: float = 120.0
    """Length of the span used as that subject's within-session reference."""

    baseline_selection: str = "leading"
    """``leading`` or ``quietest``: how that span is chosen.

    ``leading`` takes the opening ``baseline_s`` of the recording. That is not
    rest: recordings start when the band is fitted, and the exercise sessions
    then contain a walk to the ergometer.

    ``quietest`` searches the pre-protocol region for the least-moving span of
    the same length instead. See
    :func:`rpsi.data.signals.quiet_reference_start`.

    It is *not* the default despite being the more defensible construction, and
    the reason is measured rather than assumed. It does cut leakage at the input
    -- the arousal proxy falls from 0.666 to 0.555 and the joint HRV read-out
    from 0.625 to 0.550 -- but a model trained on those inputs leaks more, not
    less (0.845 against 0.648 on fold 0). A clean rest reference makes the
    residual elevation from walking to the ergometer *more* visible, and the
    encoder reads the scaled channels directly rather than through the proxy.
    Kept as a documented ablation; see ``docs/MIGRATION.md`` section 10.4.
    """


@dataclass
class LabelConfig:
    """Construction of the RPSI regression target.

    See ``docs/LABELS.md`` for the derivation and for which parts of the mapping
    are authoritative (taken from the dataset's own notebook) versus inferred.
    """

    strategy: str = "protocol_selfreport"
    """``protocol_selfreport`` or ``session_type``."""

    subject_relative: bool = True
    """Normalise self-reports within subject before mapping them to RPSI."""

    sprint_max_s: float = 90.0
    """Inter-tag intervals shorter than this in an anaerobic session are sprints.

    Duration-based detection is used instead of a per-version index table because
    it is robust to the sessions with interrupted recordings and to the aerobic
    sessions with out-of-order button presses.
    """

    baseline_window_s: float = 180.0
    """How much of the span before the first button press counts as baseline.

    Recordings start when the wristband is fitted, not when the protocol does.
    In this release the gap is often ten minutes or more, during which the
    participant is being instrumented, walking to the ergometer and mounting it.
    Measured motion energy over that span averages 0.68-0.80 -- higher than
    during the early stages of cycling itself. Only the quiet interval
    immediately preceding the first press is treated as baseline; anything
    earlier is marked unknown and left unsupervised.
    """

    post_protocol_s: float = 240.0
    """How much of the span after the final button press counts as recovery.

    Symmetrically, the tail of a recording contains dismounting and removing the
    device. Keeping the whole tail would fill the recovery class -- the single
    most important class in this design -- with handling artefacts.
    """

    stress_floor: float = 0.5
    """Stress-session task windows are mapped into ``[stress_floor, 1.0]``.

    A window recorded during a cognitive task involves no mechanical work, so by
    construction none of its strain is exertional.
    """

    weight_exercise_work: float = 1.0
    weight_exercise_recovery: float = 1.0
    """Recovery windows carry full weight on purpose: motion is ~0 but the strain
    is still metabolic, so they are what stops the model collapsing to the
    trivial rule ``RPSI = 1 - motion``."""
    weight_stress_task: float = 1.0
    weight_stress_rest: float = 0.5
    weight_baseline: float = 0.0
    """Pre-protocol baseline windows are deliberately left unsupervised.

    A non-zero value here is a leakage source, not a mild one. Only the stress
    sessions have a ``Baseline`` self-report, so a positive weight supervises
    every stress baseline toward ~0.65 while every exercise baseline stays
    unlabelled -- which instructs the model, in the loss itself, to tell the two
    conditions apart *before either protocol has begun*. That is exactly the
    quantity ``pre_protocol_auroc`` exists to detect. Measured at 0.3, enriching
    baseline windows in the batch pushed fold-0 leakage from 0.626 to 0.767.

    The windows are still used: they anchor the adversary, the contrastive term
    and the physics residuals, and they define the reference level for the
    relative features. They just carry no target of their own.
    """
    weight_unknown: float = 0.0

    exclude_sessions: tuple[str, ...] = ("STRESS/f07", "STRESS/S02")
    """Sessions excluded by default on the strength of ``data_constraints.txt``.

    ``STRESS/f07`` was recorded with the wristband's protective dock still
    fitted, so its PPG and temperature channels are invalid. ``STRESS/S02``
    contains duplicated raw samples, which would place near-identical windows
    in both sides of a split. Set to ``[]`` to keep them.
    """


@dataclass
class ModelConfig:
    latent_dim: int = 64

    encoder: str = "dilated"
    """``dilated``, ``tcn`` or ``resnet``: which temporal body both encoders use.

    The pooling, the projection heads, the regression head and every loss term
    are identical across the three, so switching this changes the architecture
    under test and nothing else. See ``docs/ARCHITECTURES.md`` for the measured
    comparison; the short version is that the receptive fields differ by more
    than an order of magnitude (3.5 s, 63.8 s, 12.0 s respectively) and the
    scores do not.
    """

    channels: tuple[int, ...] = (32, 64, 128)
    kernel_sizes: tuple[int, ...] = (7, 5, 3)
    dilations: tuple[int, ...] = (1, 2, 4)
    """Shape of the ``dilated`` body: one entry per residual block."""

    tcn_channels: int = 48
    tcn_levels: int = 8
    tcn_kernel_size: int = 5
    tcn_stem_stride: int = 4
    """Shape of the ``tcn`` body. Dilation doubles per level, so the receptive
    field is ``stride * (1 + 2(k-1)(2^levels - 1))`` input samples -- far beyond
    the 1920-sample window at these settings, so one output position sees all of
    it.

    ``tcn_stem_stride`` shortens the sequence by a strided *causal* convolution
    before the dilated stack. The canonical TCN sets this to 1 and keeps full
    resolution throughout, which is what makes it expensive: measured at 37
    minutes per epoch on two CPU cores against 2.8 for the default body, or
    roughly 31 hours for a five-fold run. A stride of 4 brings that to about 10
    minutes per epoch while preserving both causality and full-window context.
    Set it to 1 to reproduce the canonical form."""

    resnet_channels: tuple[int, ...] = (24, 40, 64, 80)
    resnet_blocks_per_stage: int = 2
    resnet_kernel_size: int = 3
    """Shape of the ``resnet`` body: non-dilated, reaching its context through
    depth and stride instead."""

    dropout: float = 0.1
    pooling: str = "attention"
    """``attention``, ``stats`` or ``avg``. ``avg`` reproduces the original
    single-value global average pooling and is kept for ablation."""
    head_hidden: int = 64

    aux_projection: bool = True
    """Pass the auxiliary scalars through a learned projection before the head.

    Without it the aux vector is a raw input, and a gradient reversal placed on
    a raw input is a no-op -- there are no parameters between the adversary and
    the data for the reversed gradient to move. The projection is what lets the
    adversary strip recording identity out of the HRV/arousal path as well as
    out of the encoder path. Set to ``false`` to reproduce the v0.2.0 behaviour,
    where those five scalars reached the head unpoliced.
    """

    aux_hidden: int = 32
    """Width of the auxiliary projection's hidden layer."""


@dataclass
class LossConfig:
    temperature: float = 0.07
    w_supervised: float = 1.0
    w_contrastive: float = 0.1
    w_physics_cap: float = 0.5
    w_physics_floor: float = 0.25
    align_motion_threshold: float = 0.3
    """Only windows whose motion energy exceeds this act as contrastive anchors."""
    exclude_same_session_negatives: bool = True
    """Exclude windows from the same *recording* from the contrastive denominator.

    Session-level rather than subject-level. Overlapping windows within one
    recording are near-duplicates and make poor negatives, but a stress window
    and a cycling window from the same participant are a perfectly valid
    contrast -- and masking those was found to empty the denominator entirely
    whenever a batch was dominated by one participant.
    """
    huber_delta: float = 0.2

    w_ranking: float = 0.5
    """Weight of the within-recording pairwise ranking term.

    The supervised term is dominated by the stress-versus-exercise contrast
    (targets 0.0 against ~0.84), so loss is minimised by learning which protocol
    a recording belongs to. The ranking term only ever compares windows drawn
    from the *same* recording, where that shortcut is unavailable.
    """

    ranking_margin: float = 0.05
    """Minimum target gap for a within-recording pair to be used at all."""

    w_adversarial: float = 0.1
    """Weight of the gradient-reversed baseline-condition adversary.

    During pre-protocol baseline the two conditions are behaviourally identical,
    so an embedding that can still tell them apart is carrying recording
    identity. The adversary is trained to exploit that; the reversal trains the
    encoder to destroy it. Track ``pre_protocol_auroc`` to see whether it works.
    """

    adversary_scope: str = "baseline"
    """``baseline`` or ``pre_protocol``: which windows the adversary sees.

    ``baseline`` uses the labelled rest block immediately before the protocol --
    about 9% of the corpus. ``pre_protocol`` adds the unsupervised span earlier
    in the recording, which has the same guarantee (nothing condition-specific
    has happened yet) and several times the volume.
    """


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 0
    seed: int = 0
    n_folds: int = 5
    fold: int | None = None
    """If set, run only this fold. ``None`` runs every fold."""
    device: str = "auto"
    grad_clip: float = 5.0
    early_stopping_patience: int = 8
    balance_conditions: bool = True
    """Sample stress and exercise windows at equal rates within a batch."""

    adversary_ramp: bool = False
    """Ramp the gradient-reversal strength from 0 to 1 over training.

    The standard DANN schedule, ``2 / (1 + exp(-10 p)) - 1`` in training
    progress ``p``. Early in training the adversary is untrained, so a full-
    strength reversal propagates a gradient computed from an arbitrary decision
    boundary; ramping lets the representation form first and the scrubbing
    pressure arrive once the adversary is worth listening to.
    """

    baseline_fraction: float = 0.25
    """Target share of pre-protocol baseline windows in a training batch.

    Baseline windows are the only place the adversary acts, and they are just
    8.7% of the corpus -- about eleven windows in a batch of 128, split across
    two conditions. That is too few for a stable adversarial gradient, so the
    term contributes noise as much as pressure. Enriching them to a quarter of
    the batch gives roughly thirty-two per step. Set to ``0`` to sample them at
    their natural rate.
    """


@dataclass
class Config:
    raw_root: Path = Path("data/raw")
    cache_root: Path = Path("data/processed")
    output_root: Path = Path("runs/default")

    signal: SignalConfig = field(default_factory=SignalConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    label: LabelConfig = field(default_factory=LabelConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # ------------------------------------------------------------------ IO --
    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with open(path) as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        return _build(cls, raw, path="config")

    def to_dict(self) -> dict[str, Any]:
        return _unstructure(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    @property
    def window_length(self) -> int:
        """Window length in samples on the common grid."""
        return int(round(self.window.length_s * self.signal.target_fs))

    @property
    def window_hop(self) -> int:
        return int(round(self.window.hop_s * self.signal.target_fs))


# --------------------------------------------------------------------------- #
# strict structuring helpers
# --------------------------------------------------------------------------- #
#: ``from __future__ import annotations`` turns every annotation into a string,
#: so nested dataclasses are resolved through an explicit registry rather than
#: by introspecting ``field.type``.
_NESTED: dict[str, type] = {
    "signal": SignalConfig,
    "window": WindowConfig,
    "physics": PhysicsConfig,
    "label": LabelConfig,
    "model": ModelConfig,
    "loss": LossConfig,
    "train": TrainConfig,
}


def _build(cls, raw: Any, path: str):
    if not isinstance(raw, dict):
        raise TypeError(f"{path}: expected a mapping, got {type(raw).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(
            f"{path}: unknown option(s) {sorted(unknown)}; valid options are {sorted(known)}"
        )
    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        nested = _NESTED.get(name) if cls is Config else None
        if nested is not None and is_dataclass(nested):
            kwargs[name] = _build(nested, value, f"{path}.{name}")
        else:
            kwargs[name] = _coerce(known[name], value)
    return cls(**kwargs)


def _coerce(f, value):
    """Best-effort coercion for the handful of non-primitive annotations used."""
    ann = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", str(f.type))
    if "Path" in str(ann) and value is not None:
        return Path(value)
    if "tuple" in str(ann).lower() and isinstance(value, list):
        return tuple(value)
    return value


def _unstructure(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _unstructure(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, tuple):
        return list(obj)
    return obj
