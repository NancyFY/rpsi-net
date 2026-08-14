"""Training objective: weighted supervision + masked contrastive + physics residuals.

Each term is documented against the failure it prevents. ``docs/MIGRATION.md``
records what the original prototype did and why each change was necessary.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LossConfig

__all__ = ["ContrastivePhysioLoss", "LossTerms"]


class LossTerms(NamedTuple):
    total: torch.Tensor
    supervised: torch.Tensor
    contrastive: torch.Tensor
    physics_cap: torch.Tensor
    physics_floor: torch.Tensor
    ranking: torch.Tensor
    """Within-recording pairwise ordering term."""
    adversarial: torch.Tensor
    """Gradient-reversed baseline-condition term."""
    n_anchors: torch.Tensor
    """How many windows in the batch qualified as contrastive anchors."""


class ContrastivePhysioLoss(nn.Module):
    """Multi-task loss separating psychological stress from physical work.

    Parameters
    ----------
    config:
        Weights, temperature and thresholds. See :class:`rpsi.config.LossConfig`.
    """

    def __init__(self, config: LossConfig | None = None, **overrides):
        super().__init__()
        cfg = config or LossConfig()
        for key, value in overrides.items():
            if not hasattr(cfg, key):
                raise TypeError(f"unknown loss option {key!r}")
            setattr(cfg, key, value)
        self.cfg = cfg

    # ------------------------------------------------------------------ #
    def forward(
        self,
        z_p: torch.Tensor,
        z_k: torch.Tensor,
        rpsi_pred: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor,
        motion: torch.Tensor,
        work_debt: torch.Tensor,
        arousal: torch.Tensor,
        session: torch.Tensor | None = None,
        adversary_logit: torch.Tensor | None = None,
        is_baseline: torch.Tensor | None = None,
        is_stress: torch.Tensor | None = None,
    ) -> LossTerms:
        """
        Parameters
        ----------
        z_p, z_k:
            L2-normalised projections, ``(batch, dim)``.
        rpsi_pred:
            Predictions in ``[0, 1]``, ``(batch, 1)`` or ``(batch,)``.
        target, weight:
            RPSI supervision and per-window confidence; ``weight = 0`` removes a
            window from the supervised term while leaving it in the others.
        motion, work_debt, arousal:
            Label-free physical observables in ``[0, 1]``, from
            :mod:`rpsi.data.signals`.
        session:
            Integer recording ids used to mask false negatives in the
            contrastive term.
        """
        rpsi = rpsi_pred.reshape(-1)
        target = target.reshape(-1)
        weight = weight.reshape(-1)
        motion = motion.reshape(-1)
        work_debt = work_debt.reshape(-1)
        arousal = arousal.reshape(-1)

        supervised = self._supervised(rpsi, target, weight)
        ranking = self._ranking(rpsi, target, weight, session)
        adversarial = self._adversarial(adversary_logit, is_baseline, is_stress, rpsi)
        contrastive, n_anchors = self._contrastive(z_p, z_k, motion, session)
        cap = self._physics_cap(rpsi, work_debt)
        floor = self._physics_floor(rpsi, work_debt, arousal)

        total = (
            self.cfg.w_supervised * supervised
            + self.cfg.w_contrastive * contrastive
            + self.cfg.w_physics_cap * cap
            + self.cfg.w_physics_floor * floor
            + self.cfg.w_ranking * ranking
            + self.cfg.w_adversarial * adversarial
        )
        return LossTerms(
            total, supervised, contrastive, cap, floor, ranking, adversarial, n_anchors
        )

    # ------------------------------------------------------------------ #
    def _ranking(self, rpsi, target, weight, session) -> torch.Tensor:
        """Pairwise ordering, restricted to pairs from the *same* recording.

        The supervised term is dominated by the stress-versus-exercise contrast:
        those targets differ by ~0.84, while a cognitive task and the rest period
        beside it differ by ~0.27. Total loss is therefore minimised by learning
        which protocol a recording belongs to -- and a model that does only that
        scored 0.566 on within-session task-versus-rest, barely above chance,
        while a hand-built arousal feature scored 0.717.

        Comparing only windows that share a recording removes every session-level
        cue by construction: same participant, same device fit, same afternoon.
        The margin filter skips pairs whose targets are too close to carry a
        reliable ordering.
        """
        zero = rpsi.sum() * 0.0
        if session is None or rpsi.shape[0] < 2:
            return zero

        same = session.reshape(-1, 1) == session.reshape(1, -1)
        gap = target.reshape(-1, 1) - target.reshape(1, -1)
        usable = weight.reshape(-1, 1) * weight.reshape(1, -1) > 0
        valid = same & usable & (gap > self.cfg.ranking_margin)
        n = valid.sum()
        if n < 1:
            return zero

        delta = rpsi.reshape(-1, 1) - rpsi.reshape(1, -1)
        # hinge: the higher-target window must exceed the other by the margin
        violation = F.relu(self.cfg.ranking_margin - delta)
        return (violation * valid).sum() / n

    # ------------------------------------------------------------------ #
    def _adversarial(self, logit, is_baseline, is_stress, rpsi) -> torch.Tensor:
        """Make pre-protocol baseline windows of the two conditions inseparable.

        During baseline the participant is sitting quietly and neither protocol
        has begun, so nothing about their state distinguishes the conditions. Any
        representation that still separates them is carrying recording identity
        -- visit day, device fit, resting autonomic level -- which is exactly the
        confound that inflates the pooled metric.

        The adversary is trained to exploit that separability; because its input
        passes through a gradient reversal, the encoder is simultaneously trained
        to destroy it. ``pre_protocol_auroc`` is the metric that says whether it
        worked.
        """
        zero = rpsi.sum() * 0.0
        if logit is None or is_baseline is None or is_stress is None:
            return zero
        mask = is_baseline.reshape(-1) > 0.5
        if mask.sum() < 2:
            return zero
        return F.binary_cross_entropy_with_logits(
            logit.reshape(-1)[mask], is_stress.reshape(-1)[mask]
        )

    # ------------------------------------------------------------------ #
    def _supervised(
        self, rpsi: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        """Per-window weighted Huber regression.

        Huber rather than plain squared error because the targets built from
        self-reports are noisy: a participant who rates a rest period higher than
        the task that preceded it should nudge the model, not dominate the epoch.

        The weights encode label confidence -- full for protocol-determined
        windows, reduced for those resting spans that were inferred rather than
        read from the dataset notebook, zero for windows with no usable label.
        """
        if weight.sum() <= 0:
            return rpsi.sum() * 0.0

        per_sample = F.huber_loss(rpsi, target, reduction="none", delta=self.cfg.huber_delta)
        return (per_sample * weight).sum() / weight.sum().clamp_min(1e-8)

    # ------------------------------------------------------------------ #
    def _contrastive(
        self,
        z_p: torch.Tensor,
        z_k: torch.Tensor,
        motion: torch.Tensor,
        session: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Masked, symmetric InfoNCE between physiology and kinematics.

        The premise is that physiology is predictable from movement *only while
        movement is what is driving physiology*. During a cognitive stressor the
        participant is sitting still: there is no mechanical signal to align to,
        and forcing agreement would teach the encoders to agree about noise.

        Two corrections to the naive formulation:

        **Anchor masking.** Only windows whose motion energy exceeds
        ``align_motion_threshold`` contribute a positive pair. If a batch happens
        to contain no such window the term returns zero rather than a spurious
        gradient.

        **False-negative masking.** The naive loss treats every other column as a
        negative. With a 75%-overlapping window schedule, the columns adjacent to
        the anchor share most of their samples with it, so the objective would be
        pushing apart two views that ought to match. Columns from the same
        *recording* are excluded from the denominator.

        Masking at recording level rather than participant level is deliberate.
        Participant-level masking empties the denominator whenever a batch is
        dominated by one person -- which happens routinely with a few dozen
        participants and a balanced sampler -- silently switching the term off.
        Windows from the same participant's *other* sessions remain valid
        negatives, and are in fact the most informative ones available.
        """
        batch = z_p.shape[0]
        zero = z_p.sum() * 0.0
        if batch < 2:
            return zero, torch.tensor(0.0, device=z_p.device)

        anchors = motion > self.cfg.align_motion_threshold
        n_anchors = anchors.sum()
        if n_anchors < 1:
            return zero, n_anchors.float()

        logits = (z_p @ z_k.T) / self.cfg.temperature
        eye = torch.eye(batch, dtype=torch.bool, device=z_p.device)

        invalid = torch.zeros_like(eye)
        if self.cfg.exclude_same_session_negatives and session is not None:
            invalid = session.reshape(-1, 1) == session.reshape(1, -1)
        invalid = invalid & ~eye  # never mask the positive itself

        masked = logits.masked_fill(invalid, float("-inf"))
        labels = torch.arange(batch, device=z_p.device)

        # Symmetric: physiology retrieving kinematics and the reverse.
        loss_pk = F.cross_entropy(masked, labels, reduction="none")
        loss_kp = F.cross_entropy(masked.T, labels, reduction="none")
        per_sample = 0.5 * (loss_pk + loss_kp)

        return per_sample[anchors].mean(), n_anchors.float()

    # ------------------------------------------------------------------ #
    def _physics_cap(self, rpsi: torch.Tensor, work_debt: torch.Tensor) -> torch.Tensor:
        """Mechanical work bounds how much strain can be psychological.

        If the accelerometer says the participant is working -- or worked
        recently enough that the metabolic cost is still being paid -- then a
        large share of the observed strain has a mechanical explanation and RPSI
        cannot be near 1. Expressed as a one-sided soft constraint:

            penalty = mean( relu( rpsi - (1 - work_debt) )^2 )

        Note this uses ``work_debt``, not instantaneous motion. Using motion
        alone would release the constraint the instant a participant stopped
        pedalling, which is when it is most needed.

        The residual is label-free and bounded in ``[0, 1]``, so it cannot
        overwhelm the supervised term regardless of the units of the raw
        accelerometer stream.
        """
        ceiling = 1.0 - work_debt
        return F.relu(rpsi - ceiling).pow(2).mean()

    def _physics_floor(
        self, rpsi: torch.Tensor, work_debt: torch.Tensor, arousal: torch.Tensor
    ) -> torch.Tensor:
        """Arousal without mechanical explanation must be attributed to stress.

            penalty = mean( relu( arousal * (1 - work_debt) - rpsi )^2 )

        The ``(1 - work_debt)`` gate is what keeps this honest. A participant two
        minutes into recovery from a Wingate sprint is highly aroused and
        completely still; without the gate this term would demand a high RPSI for
        them, which is the exact error the model is being built to avoid. The
        gate suppresses the floor until the work debt has decayed.
        """
        floor = arousal * (1.0 - work_debt)
        return F.relu(floor - rpsi).pow(2).mean()
