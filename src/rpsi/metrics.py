"""Evaluation metrics for RPSI, including the confuser-subset headline metric."""

from __future__ import annotations

import numpy as np

__all__ = [
    "regression_metrics",
    "auroc",
    "low_motion_auroc",
    "within_session_auroc",
    "pre_protocol_auroc",
    "evaluate_predictions",
]


def _finite_pair(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None):
    y = np.asarray(y, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    mask = np.isfinite(y) & np.isfinite(p)
    if w is not None:
        w = np.asarray(w, dtype=np.float64).ravel()
        mask &= np.isfinite(w) & (w > 0)
        return y[mask], p[mask], w[mask]
    return y[mask], p[mask], None


def regression_metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> dict:
    """MAE, RMSE and correlations between target and prediction."""
    y, p, w = _finite_pair(y, p, w)
    if y.size == 0:
        return {
            "n": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "pearson_r": float("nan"),
            "spearman_r": float("nan"),
        }

    weights = np.ones_like(y) if w is None else w
    weights = weights / weights.sum()

    err = p - y
    mae = float(np.sum(weights * np.abs(err)))
    rmse = float(np.sqrt(np.sum(weights * err**2)))

    return {
        "n": int(y.size),
        "mae": mae,
        "rmse": rmse,
        "pearson_r": _corr(y, p),
        "spearman_r": _corr(_rank(y), _rank(p)),
    }


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum identity, with tie handling."""
    labels = np.asarray(labels).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    mask = np.isfinite(labels) & np.isfinite(scores)
    labels, scores = labels[mask], scores[mask]

    pos = labels > 0.5
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)

    # average ranks within tied groups
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1

    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def low_motion_auroc(
    is_stress: np.ndarray,
    scores: np.ndarray,
    motion: np.ndarray,
    threshold: float = 0.2,
) -> dict:
    """The metric that actually matters: stress vs exercise when nobody is moving.

    Restricting to low-motion windows removes every case a wrist accelerometer
    could have solved on its own. What remains is cognitive stress on one side
    and post-exercise metabolic recovery on the other -- both stationary, both
    with elevated heart rate. A model that scores well here has learned
    something about autonomic physiology; one that scores near 0.5 has only
    learned to detect movement, however good its aggregate error looks.
    """
    is_stress = np.asarray(is_stress).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    motion = np.asarray(motion, dtype=np.float64).ravel()

    mask = motion <= threshold
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "auroc": float("nan"), "threshold": threshold}
    return {
        "n": n,
        "n_stress": int((is_stress[mask] > 0.5).sum()),
        "n_exercise": int((is_stress[mask] <= 0.5).sum()),
        "auroc": auroc(is_stress[mask], scores[mask]),
        "threshold": threshold,
    }


def within_session_auroc(block_type: np.ndarray, scores: np.ndarray) -> dict:
    """Cognitive task vs scheduled rest, *inside* stress sessions only.

    This is the momentary-discrimination metric, and it is much harder than the
    headline one. Because the RPSI target is a property of the *recording* --
    every window of a stress session is positive -- a model can score near 1.0 on
    the pooled metric by identifying which protocol the recording belongs to,
    using any cue that is constant across the session. Restricting to a single
    session type removes every such cue: both classes come from the same
    recording, the same participant, the same device fit, the same afternoon.
    What is left is whether the model can tell *this minute* from *that minute*.

    Read it alongside :func:`pre_protocol_auroc`. If the headline metric is high
    and this one is near 0.5, the model is a session classifier.
    """
    block_type = np.asarray(block_type).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()

    mask = np.isin(block_type, ["stress_task", "stress_rest"])
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "auroc": float("nan")}
    labels = (block_type[mask] == "stress_task").astype(float)
    return {
        "n": n,
        "n_task": int(labels.sum()),
        "n_rest": int((1 - labels).sum()),
        "auroc": auroc(labels, scores[mask]),
    }


def pre_protocol_auroc(is_stress: np.ndarray, scores: np.ndarray, block_type: np.ndarray) -> dict:
    """Leakage probe: can the two conditions be told apart *before either starts*?

    Scored on pre-protocol baseline windows only -- quiet sitting, before the
    first cognitive task and before the first pedal stroke. At that moment the
    two conditions are behaviourally identical, so a well-behaved momentary
    index should be near 0.5 here.

    A high value does not indicate overfitting in the train/test sense; it
    indicates that the recordings carry a session-level signature (visit day,
    device fit, resting autonomic level) which the model can exploit instead of
    the physiology of interest. Report it next to the headline number.
    """
    block_type = np.asarray(block_type).ravel()
    mask = block_type == "baseline"
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "auroc": float("nan")}
    y = np.asarray(is_stress).ravel()[mask]
    return {
        "n": n,
        "n_stress": int((y > 0.5).sum()),
        "n_exercise": int((y <= 0.5).sum()),
        "auroc": auroc(y, np.asarray(scores, dtype=np.float64).ravel()[mask]),
    }


def evaluate_predictions(
    target: np.ndarray,
    pred: np.ndarray,
    weight: np.ndarray,
    is_stress: np.ndarray,
    motion: np.ndarray,
    low_motion_threshold: float = 0.2,
    block_type: np.ndarray | None = None,
) -> dict:
    """Full metric bundle for one fold.

    ``block_type`` is optional only for backwards compatibility; without it the
    two validity metrics cannot be computed, and the headline number should not
    be quoted on its own.
    """
    out = {"regression": regression_metrics(target, pred, weight)}
    out["auroc_all"] = auroc(is_stress, pred)
    out["low_motion"] = low_motion_auroc(is_stress, pred, motion, low_motion_threshold)
    if block_type is not None:
        out["within_session"] = within_session_auroc(block_type, pred)
        out["pre_protocol"] = pre_protocol_auroc(is_stress, pred, block_type)
    # A motion-energy-only detector, scored identically. Any model that cannot
    # beat this on the low-motion subset has not earned its complexity.
    out["motion_baseline_auroc_all"] = auroc(is_stress, 1.0 - np.asarray(motion, dtype=np.float64))
    out["motion_baseline_low_motion"] = low_motion_auroc(
        is_stress, 1.0 - np.asarray(motion, dtype=np.float64), motion, low_motion_threshold
    )
    return out
