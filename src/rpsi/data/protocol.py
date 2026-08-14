"""Turning ``tags.csv`` button presses into labelled protocol blocks.

Provenance of the mapping
-------------------------
The release's README documents the *file format* of ``tags.csv`` but not what
each press means. Two independent sources are used here, and the code is
explicit about which is which:

**Authoritative (stress sessions).** ``Wearable_Dataset.ipynb``, shipped with the
dataset, shades the cognitive-task spans by tag index. Its loader prepends the
session start time to the tag vector, so index 0 is the start of the recording
and index *k* is the *k*-th button press. Reproduced from that notebook:

===========  ====================================================
version      task spans (indices into the start-prefixed vector)
===========  ====================================================
V1 (``Sxx``) stroop 3-4, TMCT 5-6, real opinion 7-8,
             opposite opinion 9-10, subtraction 11-12
V2 (``fxx``) TMCT 2-3, real opinion 4-5, opposite opinion 6-7,
             subtraction 8-9
===========  ====================================================

**Inferred (rest spans and exercise sessions).** The notebook shades no spans
for the exercise protocols, so those are derived from the tag *timing* rather
than from an index table. This is deliberate: an index table would break on the
sessions with interrupted recordings (``S11_a``/``S11_b``, ``S16_a``/``S16_b``,
``f14_a``/``f14_b``), on the participants who stopped early (``S03``, ``S06``,
``S07``), and on ``AEROBIC/f07`` whose button presses are out of order. Blocks
derived this way are marked ``inferred=True`` and are down-weighted by
:mod:`rpsi.data.labels`.

The duration rule for anaerobic sessions was validated against all 32 anaerobic
sessions in the release: intervals below ``sprint_max_s`` recover exactly the 3
maximal sprints of protocol V1 and the 4 of protocol V2.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

__all__ = ["BlockType", "Block", "segment_session", "STRESS_TASK_SPANS"]


class BlockType(str, Enum):
    """What the participant was doing during a span of a recording."""

    BASELINE = "baseline"
    """Seated rest before the protocol started."""
    STRESS_TASK = "stress_task"
    """A cognitive or emotional stressor. No mechanical work."""
    STRESS_REST = "stress_rest"
    """A scheduled recovery period inside the stress protocol."""
    EXERCISE_WORK = "exercise_work"
    """An aerobic stage or an anaerobic sprint."""
    EXERCISE_RECOVERY = "exercise_recovery"
    """Between-sprint or post-exercise recovery: motion stops, strain does not."""
    UNKNOWN = "unknown"


@dataclass
class Block:
    start_s: float
    end_s: float
    block_type: BlockType
    stage: str
    """Human-readable stage name; matches a column of ``Stress_Level_v*.csv``
    when one exists, otherwise a descriptive label such as ``sprint_2``."""
    inferred: bool = False
    """True when the span comes from the timing heuristic rather than the
    dataset notebook's index table."""

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


#: Task spans transcribed from ``Wearable_Dataset.ipynb``. Indices address the
#: tag vector *after* the session start time has been prepended at index 0.
STRESS_TASK_SPANS: dict[str, list[tuple[int, int, str]]] = {
    "V1": [
        (3, 4, "Stroop"),
        (5, 6, "TMCT"),
        (7, 8, "Real Opinion"),
        (9, 10, "Opposite Opinion"),
        (11, 12, "Subtract"),
    ],
    "V2": [
        (2, 3, "TMCT"),
        (4, 5, "Real Opinion"),
        (6, 7, "Opposite Opinion"),
        (8, 9, "Subtract"),
    ],
}

#: Rest spans that sit between the task spans above. Inferred from the ordering
#: of the columns in ``Stress_Level_v1.csv`` / ``Stress_Level_v2.csv``.
STRESS_REST_SPANS: dict[str, list[tuple[int, int, str]]] = {
    "V1": [(4, 5, "First Rest"), (6, 7, "Second Rest")],
    "V2": [(3, 4, "First Rest"), (7, 8, "Second Rest")],
}


def _prefixed_tags(tags: np.ndarray) -> np.ndarray:
    """Prepend the session start (t=0) exactly as the dataset notebook does."""
    if tags.size and tags[0] == 0.0:
        return tags
    return np.concatenate([[0.0], tags])


def _span(vec: np.ndarray, i: int, j: int) -> tuple[float, float] | None:
    """Return ``(vec[i], vec[j])`` when both indices exist and the span is positive."""
    if i >= len(vec) or j >= len(vec):
        return None
    a, b = float(vec[i]), float(vec[j])
    if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
        return None
    return a, b


def _leading_baseline(first_tag_s: float, window_s: float) -> Block:
    """Baseline block covering at most ``window_s`` before the first press.

    Anything earlier is left uncovered, so :func:`block_at` returns ``None`` for
    it and the window is marked unknown rather than being supervised as rest.
    """
    return Block(
        max(0.0, first_tag_s - window_s),
        first_tag_s,
        BlockType.BASELINE,
        "Baseline",
        inferred=True,
    )


def _segment_stress(
    tags: np.ndarray, version: str, duration_s: float, baseline_window_s: float
) -> list[Block]:
    vec = _prefixed_tags(tags)
    blocks: list[Block] = []

    task_spans = STRESS_TASK_SPANS.get(version, [])
    rest_spans = STRESS_REST_SPANS.get(version, [])

    # Baseline is the quiet interval immediately before the first press, not the
    # whole span since the recording began (see _leading_baseline).
    first = _span(vec, 0, 1)
    if first is not None:
        blocks.append(_leading_baseline(first[1], baseline_window_s))

    for i, j, stage in task_spans:
        span = _span(vec, i, j)
        if span is not None:
            blocks.append(Block(span[0], span[1], BlockType.STRESS_TASK, stage, inferred=False))

    for i, j, stage in rest_spans:
        span = _span(vec, i, j)
        if span is not None:
            blocks.append(Block(span[0], span[1], BlockType.STRESS_REST, stage, inferred=True))

    if not blocks and duration_s > 0:
        # Sessions with no usable tags (e.g. the empty tags file of f14_a) still
        # carry signal that the self-supervised terms can use.
        blocks.append(Block(0.0, duration_s, BlockType.UNKNOWN, "unknown", inferred=True))
    return blocks


def _segment_anaerobic(
    tags: np.ndarray,
    sprint_max_s: float,
    duration_s: float,
    baseline_window_s: float,
    post_protocol_s: float,
) -> list[Block]:
    """Sprints are the short inter-tag intervals; everything else is recovery."""
    blocks: list[Block] = []
    if tags.size < 2:
        return [Block(0.0, duration_s, BlockType.UNKNOWN, "unknown", inferred=True)]

    if tags[0] > 0:
        blocks.append(_leading_baseline(float(tags[0]), baseline_window_s))

    sprint_n = 0
    recovery_n = 0
    for a, b in zip(tags[:-1], tags[1:], strict=False):
        a, b = float(a), float(b)
        if b <= a:
            continue
        if (b - a) <= sprint_max_s:
            sprint_n += 1
            blocks.append(Block(a, b, BlockType.EXERCISE_WORK, f"sprint_{sprint_n}", inferred=True))
        else:
            recovery_n += 1
            blocks.append(
                Block(a, b, BlockType.EXERCISE_RECOVERY, f"recovery_{recovery_n}", inferred=True)
            )

    if duration_s > tags[-1]:
        blocks.append(
            Block(
                float(tags[-1]),
                min(duration_s, float(tags[-1]) + post_protocol_s),
                BlockType.EXERCISE_RECOVERY,
                "final_recovery",
                True,
            )
        )
    return blocks


def _segment_aerobic(
    tags: np.ndarray, duration_s: float, baseline_window_s: float, post_protocol_s: float
) -> list[Block]:
    """Graded stages between presses; the final span is treated as cooldown."""
    blocks: list[Block] = []
    if tags.size < 2:
        return [Block(0.0, duration_s, BlockType.UNKNOWN, "unknown", inferred=True)]

    if tags[0] > 0:
        blocks.append(_leading_baseline(float(tags[0]), baseline_window_s))

    spans = [(float(a), float(b)) for a, b in zip(tags[:-1], tags[1:], strict=False) if b > a]
    for k, (a, b) in enumerate(spans):
        is_last = k == len(spans) - 1
        blocks.append(
            Block(
                a,
                b,
                BlockType.EXERCISE_RECOVERY if is_last else BlockType.EXERCISE_WORK,
                "cooldown" if is_last else f"stage_{k + 1}",
                inferred=True,
            )
        )

    if duration_s > tags[-1]:
        blocks.append(
            Block(
                float(tags[-1]),
                min(duration_s, float(tags[-1]) + post_protocol_s),
                BlockType.EXERCISE_RECOVERY,
                "final_rest",
                True,
            )
        )
    return blocks


def segment_session(
    condition: str,
    protocol_version: str,
    tags: np.ndarray,
    duration_s: float,
    sprint_max_s: float = 90.0,
    baseline_window_s: float = 180.0,
    post_protocol_s: float = 240.0,
) -> list[Block]:
    """Segment one session into labelled protocol blocks.

    Parameters
    ----------
    condition:
        ``STRESS``, ``AEROBIC`` or ``ANAEROBIC``.
    protocol_version:
        ``V1`` or ``V2``; only consulted for stress sessions.
    tags:
        Button-press times in seconds from the session start, sorted.
    duration_s:
        Length of the recording, used to close the final block.
    sprint_max_s:
        Longest inter-tag interval still considered a maximal sprint.
    baseline_window_s:
        How much of the span before the first press counts as baseline.
    post_protocol_s:
        How much of the span after the last press counts as recovery.
    """
    condition = condition.upper()
    tags = np.asarray(tags, dtype=np.float64)
    tags = tags[np.isfinite(tags)]
    tags = np.unique(np.sort(tags))
    tags = tags[(tags >= 0) & (tags <= duration_s)]

    if condition == "STRESS":
        blocks = _segment_stress(tags, protocol_version, duration_s, baseline_window_s)
    elif condition == "ANAEROBIC":
        blocks = _segment_anaerobic(
            tags, sprint_max_s, duration_s, baseline_window_s, post_protocol_s
        )
    elif condition == "AEROBIC":
        blocks = _segment_aerobic(tags, duration_s, baseline_window_s, post_protocol_s)
    else:
        raise ValueError(f"unknown condition {condition!r}")

    return [b for b in blocks if b.duration_s > 0]


def block_at(blocks: list[Block], t_start: float, t_end: float) -> Block | None:
    """The block covering the majority of ``[t_start, t_end)``, if any.

    Windows straddling a protocol boundary are assigned to whichever block
    covers most of them, which keeps transition windows in the dataset instead
    of silently dropping them.
    """
    best: Block | None = None
    best_overlap = 0.0
    for b in blocks:
        overlap = min(t_end, b.end_s) - max(t_start, b.start_s)
        if overlap > best_overlap:
            best_overlap, best = overlap, b
    if best is None or best_overlap <= 0:
        return None
    return best
