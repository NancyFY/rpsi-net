"""Tests for protocol segmentation and RPSI label construction.

The awkward cases here are taken from the real release rather than invented:
out-of-order button presses (``AEROBIC/f07``), interrupted recordings
(``S11_a``/``S11_b``), empty tag files (``STRESS/f14_a``) and participants who
stopped the protocol early (``S03``, ``S06``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rpsi.config import LabelConfig
from rpsi.data.labels import SelfReports, assign_label
from rpsi.data.protocol import Block, BlockType, block_at, segment_session


# --------------------------------------------------------------- anaerobic --
def test_anaerobic_v1_recovers_three_sprints():
    """V1 tag timings (~30 s sprint, ~4 min recovery) must yield exactly 3 sprints."""
    tags = np.array([0, 32, 276, 308, 550, 581, 821], dtype=float)
    blocks = segment_session("ANAEROBIC", "V1", tags, duration_s=900)
    sprints = [b for b in blocks if b.block_type is BlockType.EXERCISE_WORK]
    assert len(sprints) == 3
    assert all(b.duration_s <= 90 for b in sprints)


def test_anaerobic_v2_recovers_four_sprints():
    """V2 interleaves the presses differently but the duration rule still holds."""
    tags = np.cumsum([100, 196, 37, 210, 36, 202, 28, 188, 31, 196, 146]).astype(float)
    blocks = segment_session("ANAEROBIC", "V2", tags, duration_s=float(tags[-1] + 60))
    sprints = [b for b in blocks if b.block_type is BlockType.EXERCISE_WORK]
    assert len(sprints) == 4


def test_anaerobic_recovery_blocks_are_labelled_recovery():
    tags = np.array([0, 32, 276, 308, 550], dtype=float)
    blocks = segment_session("ANAEROBIC", "V1", tags, duration_s=700)
    recoveries = [b for b in blocks if b.block_type is BlockType.EXERCISE_RECOVERY]
    assert recoveries, "between-sprint spans must be recovery, not work"
    assert any(b.duration_s > 90 for b in recoveries)


# ----------------------------------------------------------------- aerobic --
def test_aerobic_out_of_order_tags_never_produce_negative_blocks():
    """AEROBIC/f07 contains a press recorded before the one preceding it."""
    tags = np.array([100, 184, 270, 395, 1089, 1077, 1187], dtype=float)
    blocks = segment_session("AEROBIC", "V2", tags, duration_s=1400)
    assert blocks
    assert all(b.duration_s > 0 for b in blocks)
    starts = [b.start_s for b in blocks]
    assert starts == sorted(starts)


def test_aerobic_last_span_is_cooldown():
    tags = np.array([100, 280, 460, 640, 820], dtype=float)
    blocks = segment_session("AEROBIC", "V1", tags, duration_s=1000)
    work = [b for b in blocks if b.block_type is BlockType.EXERCISE_WORK]
    assert len(work) == 3
    assert any(b.stage == "cooldown" for b in blocks)


# ------------------------------------------------------------------ stress --
def test_stress_v1_task_spans_match_dataset_notebook():
    """Indices are transcribed from Wearable_Dataset.ipynb; index 0 is t=0."""
    tags = np.arange(1, 14, dtype=float) * 100
    blocks = segment_session("STRESS", "V1", tags, duration_s=1500)
    tasks = {b.stage: (b.start_s, b.end_s) for b in blocks if b.block_type is BlockType.STRESS_TASK}
    prefixed = np.concatenate([[0.0], tags])
    assert tasks["Stroop"] == (prefixed[3], prefixed[4])
    assert tasks["TMCT"] == (prefixed[5], prefixed[6])
    assert tasks["Subtract"] == (prefixed[11], prefixed[12])


def test_stress_v2_has_no_stroop():
    tags = np.arange(1, 10, dtype=float) * 100
    blocks = segment_session("STRESS", "V2", tags, duration_s=1200)
    stages = {b.stage for b in blocks}
    assert "Stroop" not in stages
    assert {"TMCT", "Real Opinion", "Opposite Opinion", "Subtract"} <= stages


def test_empty_tags_still_yields_a_block():
    """STRESS/f14_a has a zero-byte tags.csv but usable signal."""
    blocks = segment_session("STRESS", "V2", np.zeros(0), duration_s=600)
    assert len(blocks) == 1
    assert blocks[0].block_type is BlockType.UNKNOWN


def test_tags_beyond_recording_are_dropped():
    tags = np.array([100, 200, 99999], dtype=float)
    blocks = segment_session("AEROBIC", "V1", tags, duration_s=300)
    assert all(b.end_s <= 300 + 1e-6 for b in blocks)


# ------------------------------------------------------------------ labels --
@pytest.fixture
def reports():
    return SelfReports(
        pd.DataFrame(
            {"Baseline": [2.0], "TMCT": [8.0], "First Rest": [3.0], "Subtract": [5.0]},
            index=["f01"],
        )
    )


def test_exercise_recovery_is_supervised_at_zero_with_full_weight(reports):
    """The whole design rests on this: still, but exertional."""
    cfg = LabelConfig()
    block = Block(0, 60, BlockType.EXERCISE_RECOVERY, "recovery_1", inferred=True)
    la = assign_label(block, "f01", reports, cfg)
    assert la.target == 0.0
    assert la.weight == cfg.weight_exercise_recovery == 1.0


def test_stress_task_target_sits_above_the_floor(reports):
    cfg = LabelConfig()
    block = Block(0, 60, BlockType.STRESS_TASK, "TMCT")
    la = assign_label(block, "f01", reports, cfg)
    assert la.target >= cfg.stress_floor
    assert la.target == pytest.approx(1.0)  # TMCT is this subject's maximum report


def test_subject_relative_scaling_uses_the_subjects_own_range(reports):
    cfg = LabelConfig(subject_relative=True)
    low = assign_label(Block(0, 60, BlockType.STRESS_TASK, "Subtract"), "f01", reports, cfg)
    high = assign_label(Block(0, 60, BlockType.STRESS_TASK, "TMCT"), "f01", reports, cfg)
    assert low.target < high.target


def test_missing_self_report_falls_back_to_floor_not_to_discard(reports):
    cfg = LabelConfig()
    la = assign_label(Block(0, 60, BlockType.STRESS_TASK, "Stroop"), "f01", reports, cfg)
    assert la.target == cfg.stress_floor
    assert la.weight > 0


def test_unknown_block_carries_zero_weight(reports):
    la = assign_label(Block(0, 60, BlockType.UNKNOWN, "unknown"), "f01", reports, LabelConfig())
    assert la.weight == 0.0


def test_session_type_strategy_is_binary(reports):
    cfg = LabelConfig(strategy="session_type")
    assert (
        assign_label(Block(0, 1, BlockType.STRESS_TASK, "TMCT"), "f01", reports, cfg).target == 1.0
    )
    assert (
        assign_label(Block(0, 1, BlockType.EXERCISE_RECOVERY, "r"), "f01", reports, cfg).target
        == 0.0
    )


def test_unknown_strategy_raises(reports):
    with pytest.raises(ValueError):
        assign_label(
            Block(0, 1, BlockType.STRESS_TASK, "TMCT"), "f01", reports, LabelConfig(strategy="nope")
        )


# ------------------------------------------------------------------ window --
def test_block_at_assigns_by_majority_overlap():
    blocks = [
        Block(0, 100, BlockType.EXERCISE_WORK, "stage_1"),
        Block(100, 200, BlockType.EXERCISE_RECOVERY, "recovery_1"),
    ]
    assert block_at(blocks, 80, 140).stage == "recovery_1"
    assert block_at(blocks, 60, 110).stage == "stage_1"
    assert block_at(blocks, 500, 560) is None


def test_pre_protocol_baselines_are_unsupervised_by_default(reports):
    """Only the stress sessions carry a Baseline self-report.

    Supervising baselines therefore attaches a target to one condition's
    pre-protocol rest and nothing to the other's, which teaches the model to
    separate the conditions before either protocol has started -- the exact
    confound ``pre_protocol_auroc`` measures.
    """
    from rpsi.config import LabelConfig
    from rpsi.data.protocol import Block, BlockType

    cfg = LabelConfig()
    block = Block(0.0, 180.0, BlockType.BASELINE, "Baseline", inferred=True)
    for condition in ("STRESS", "AEROBIC", "ANAEROBIC"):
        assignment = assign_label(block, "S01", reports, cfg, condition)
        assert assignment.weight == 0.0, condition
