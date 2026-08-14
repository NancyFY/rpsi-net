"""Construction of the Relative Physiological Strain Index (RPSI) target.

What RPSI means
---------------
RPSI is the share of a person's *currently elevated* autonomic strain that is
attributable to psychological stress rather than to mechanical work:

    RPSI = 0  strain is entirely exertional
    RPSI = 1  strain is entirely psychological

The PhysioNet release ships no such column, so it is constructed from the
protocol structure and the per-stage self-reports. The four cases that matter:

======================  ========  =========  ==================================
block                   motion    strain     target
======================  ========  =========  ==================================
exercise work           high      high       0.0
exercise recovery       ~zero     high       0.0   <- the discriminative case
stress task             ~zero     elevated   0.5 + 0.5 * (scaled self-report)
stress baseline/rest    ~zero     low        same mapping, reduced weight
======================  ========  =========  ==================================

The recovery row is what makes this a real learning problem. Without it, a model
could score perfectly with the trivial rule ``RPSI = 1 - motion``: every
non-moving window would be "stress". Post-exercise recovery windows have no
motion and no psychological stressor, so separating them from cognitive-task
windows forces the model to use BVP and EDA morphology rather than the
accelerometer alone. :func:`rpsi.metrics.low_motion_auroc` reports performance
on exactly this subset.

Stress task windows are floored at ``stress_floor`` (0.5 by default) because a
seated cognitive task involves no mechanical work: whatever strain is present
cannot be exertional. The self-report modulates *how far above* that floor the
target sits.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import LabelConfig
from .protocol import Block, BlockType

__all__ = ["SelfReports", "LabelAssignment", "load_self_reports", "assign_label"]


@dataclass
class SelfReports:
    """Per-subject, per-stage self-reported stress on the 0-10 scale."""

    table: pd.DataFrame

    def get(self, subject: str, stage: str) -> float | None:
        if subject not in self.table.index or stage not in self.table.columns:
            return None
        value = self.table.loc[subject, stage]
        if isinstance(value, pd.Series):  # duplicated index row
            value = value.iloc[0]
        return None if pd.isna(value) else float(value)

    def subject_range(self, subject: str) -> tuple[float, float] | None:
        """``(min, max)`` self-report for one subject, for within-subject scaling."""
        if subject not in self.table.index:
            return None
        row = self.table.loc[subject]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        values = pd.to_numeric(row, errors="coerce").dropna().to_numpy()
        if values.size == 0:
            return None
        return float(values.min()), float(values.max())


def load_self_reports(root: str | Path) -> SelfReports:
    """Load and concatenate ``Stress_Level_v1.csv`` and ``Stress_Level_v2.csv``.

    The two protocol versions share most stage names but order them differently
    and V2 has no Stroop test; concatenating on the union of columns leaves NaN
    wherever a stage does not exist for that cohort.
    """
    root = Path(root)
    frames = []
    for name in ("Stress_Level_v1.csv", "Stress_Level_v2.csv"):
        fp = root / name
        if fp.exists():
            frame = pd.read_csv(fp, index_col=0)
            frame.index = [str(i).strip() for i in frame.index]
            frame.columns = [str(c).strip() for c in frame.columns]
            frames.append(frame)
    if not frames:
        return SelfReports(pd.DataFrame())
    return SelfReports(pd.concat(frames, axis=0))


@dataclass
class LabelAssignment:
    """Target and confidence weight for one window."""

    target: float
    """RPSI in ``[0, 1]``, or NaN when the window carries no usable supervision."""
    weight: float
    """Relative weight in the supervised loss; 0 excludes the window from it.

    Weight-0 windows are still kept: they contribute to the label-free
    contrastive and physics terms.
    """
    stage: str
    block_type: BlockType


def _scaled_report(
    reports: SelfReports, subject: str, stage: str, cfg: LabelConfig
) -> float | None:
    """Map a raw 0-10 self-report onto ``[0, 1]``.

    With ``subject_relative`` the value is rescaled within that participant's own
    observed range. Participants differ substantially in how they use the scale
    -- in this release one participant never reports above 3 while another never
    reports below 4 -- so an absolute mapping would confound reporting style
    with physiology.
    """
    raw = reports.get(subject, stage)
    if raw is None:
        return None

    if not cfg.subject_relative:
        return float(np.clip(raw / 10.0, 0.0, 1.0))

    rng = reports.subject_range(subject)
    if rng is None:
        return float(np.clip(raw / 10.0, 0.0, 1.0))
    lo, hi = rng
    if hi - lo < 1e-6:
        return 0.5
    return float(np.clip((raw - lo) / (hi - lo), 0.0, 1.0))


def assign_label(
    block: Block,
    subject: str,
    reports: SelfReports,
    cfg: LabelConfig,
    condition: str = "STRESS",
) -> LabelAssignment:
    """Derive the RPSI target and weight for a window falling in ``block``.

    ``condition`` matters for baseline blocks. Every condition has a pre-protocol
    baseline, but ``Stress_Level_v*.csv`` only describes the *stress* session's
    baseline. Looking a subject's baseline self-report up while labelling their
    aerobic session would attach a stress-derived target to a window recorded on
    an exercise bike, so exercise baselines are left unsupervised instead.
    """
    bt = block.block_type
    condition = condition.upper()

    if cfg.strategy == "session_type":
        return _session_type_label(block, cfg)
    if cfg.strategy != "protocol_selfreport":
        raise ValueError(f"unknown label strategy {cfg.strategy!r}")

    if bt is BlockType.EXERCISE_WORK:
        return LabelAssignment(0.0, cfg.weight_exercise_work, block.stage, bt)

    if bt is BlockType.EXERCISE_RECOVERY:
        return LabelAssignment(0.0, cfg.weight_exercise_recovery, block.stage, bt)

    if bt is BlockType.STRESS_TASK:
        scaled = _scaled_report(reports, subject, block.stage, cfg)
        if scaled is None:
            # No self-report for this subject/stage: the window is still known
            # to be a seated cognitive task, so supervise it at the floor with
            # reduced confidence rather than discarding it.
            return LabelAssignment(cfg.stress_floor, cfg.weight_stress_rest, block.stage, bt)
        target = cfg.stress_floor + (1.0 - cfg.stress_floor) * scaled
        return LabelAssignment(target, cfg.weight_stress_task, block.stage, bt)

    if bt is BlockType.STRESS_REST:
        scaled = _scaled_report(reports, subject, block.stage, cfg)
        if scaled is None:
            return LabelAssignment(float("nan"), 0.0, block.stage, bt)
        target = cfg.stress_floor + (1.0 - cfg.stress_floor) * scaled
        return LabelAssignment(target, cfg.weight_stress_rest, block.stage, bt)

    if bt is BlockType.BASELINE:
        if condition != "STRESS":
            # Quiet sitting before an exercise session: no mechanical work yet
            # and no stressor either, so the ratio is undefined. Left to the
            # label-free terms rather than guessed at.
            return LabelAssignment(float("nan"), 0.0, block.stage, bt)
        # A pre-protocol baseline is low-strain by construction, so the share it
        # represents is poorly determined. It is supervised weakly, and mainly
        # earns its keep as the reference level for the arousal features.
        scaled = _scaled_report(reports, subject, "Baseline", cfg)
        if scaled is None:
            return LabelAssignment(float("nan"), 0.0, block.stage, bt)
        target = cfg.stress_floor + (1.0 - cfg.stress_floor) * scaled
        return LabelAssignment(target, cfg.weight_baseline, block.stage, bt)

    return LabelAssignment(float("nan"), cfg.weight_unknown, block.stage, bt)


def _session_type_label(block: Block, cfg: LabelConfig) -> LabelAssignment:
    """Ablation baseline: every stress window is 1, every exercise window is 0."""
    bt = block.block_type
    if bt in (BlockType.EXERCISE_WORK, BlockType.EXERCISE_RECOVERY):
        return LabelAssignment(0.0, 1.0, block.stage, bt)
    if bt in (BlockType.STRESS_TASK, BlockType.STRESS_REST):
        return LabelAssignment(1.0, 1.0, block.stage, bt)
    return LabelAssignment(float("nan"), 0.0, block.stage, bt)
