"""Reference models the deep pipeline has to beat to justify itself.

Two are provided:

``motion_threshold``
    Predicts ``1 - motion_energy``. Requires no learning at all. On a corpus
    where stress sessions are stationary and exercise sessions are not, this is
    a deceptively strong aggregate baseline -- which is the point.

``gbdt``
    Gradient-boosted trees over classical hand-crafted window features: the
    static window-based approach this project sets out to improve on. Requires
    ``scikit-learn`` (``pip install rpsi-net[baselines]``).

Both are scored with the same subject-wise folds and the same metrics as the
network, so the comparison in the README is like for like.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data.dataset import subject_folds
from .metrics import evaluate_predictions

log = logging.getLogger(__name__)

__all__ = ["motion_baseline", "gbdt_baseline", "window_features"]


def motion_baseline(manifest: pd.DataFrame) -> dict:
    """Score the movement-only rule under the same protocol as the model."""
    pred = 1.0 - manifest["motion"].to_numpy(dtype=np.float64)
    return evaluate_predictions(
        manifest["target"].to_numpy(dtype=np.float64),
        pred,
        manifest["weight"].to_numpy(dtype=np.float64),
        (manifest["condition"].str.upper() == "STRESS").to_numpy(dtype=np.float64),
        manifest["motion"].to_numpy(dtype=np.float64),
        block_type=manifest["block_type"].to_numpy(),
    )


def window_features(shard: dict[str, np.ndarray], index: int) -> np.ndarray:
    """Classical descriptors of one window: level, spread and band structure."""
    physio = np.asarray(shard["physio"][index], dtype=np.float64)
    kin = np.asarray(shard["kinematic"][index], dtype=np.float64)

    feats: list[float] = []
    for channel in np.vstack([physio, kin]):
        channel = channel[np.isfinite(channel)]
        if channel.size == 0:
            feats.extend([0.0] * 7)
            continue
        diff = np.diff(channel)
        spectrum = np.abs(np.fft.rfft(channel - channel.mean())) ** 2
        total = spectrum.sum() + 1e-12
        third = max(len(spectrum) // 3, 1)
        feats.extend(
            [
                float(channel.mean()),
                float(channel.std()),
                float(np.percentile(channel, 95) - np.percentile(channel, 5)),
                float(np.mean(np.abs(diff))) if diff.size else 0.0,
                float(spectrum[:third].sum() / total),
                float(spectrum[third : 2 * third].sum() / total),
                float(spectrum[2 * third :].sum() / total),
            ]
        )
    return np.asarray(feats, dtype=np.float64)


def _build_feature_matrix(manifest: pd.DataFrame, cache_root: Path) -> np.ndarray:
    cache: dict[str, dict[str, np.ndarray]] = {}
    rows = []
    for _, row in manifest.iterrows():
        name = row["shard"]
        if name not in cache:
            with np.load(cache_root / name, allow_pickle=False) as data:
                cache[name] = {"physio": data["physio"], "kinematic": data["kinematic"]}
        rows.append(window_features(cache[name], int(row["index"])))
    extra = manifest[["motion", "work_debt", "arousal"]].to_numpy(dtype=np.float64)
    return np.hstack([np.vstack(rows), extra])


def gbdt_baseline(cfg: Config, manifest: pd.DataFrame | None = None) -> dict:
    """Subject-wise cross-validated gradient-boosted regression on window features."""
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "the gbdt baseline needs scikit-learn: pip install 'rpsi-net[baselines]'"
        ) from exc

    cache_root = Path(cfg.cache_root)
    if manifest is None:
        manifest = pd.read_csv(cache_root / "manifest.csv")

    log.info("building features for %d windows", len(manifest))
    X = _build_feature_matrix(manifest, cache_root)
    y = manifest["target"].to_numpy(dtype=np.float64)
    w = manifest["weight"].to_numpy(dtype=np.float64)
    is_stress = (manifest["condition"].str.upper() == "STRESS").to_numpy(dtype=np.float64)
    motion = manifest["motion"].to_numpy(dtype=np.float64)
    block_type = manifest["block_type"].to_numpy()

    per_fold = []
    for fold, (train_idx, test_idx) in enumerate(
        subject_folds(manifest, cfg.train.n_folds, cfg.train.seed)
    ):
        fit_mask = np.isfinite(y[train_idx]) & (w[train_idx] > 0)
        if fit_mask.sum() < 10:
            continue
        model = HistGradientBoostingRegressor(max_iter=300, random_state=cfg.train.seed)
        model.fit(
            X[train_idx][fit_mask], y[train_idx][fit_mask], sample_weight=w[train_idx][fit_mask]
        )
        pred = np.clip(model.predict(X[test_idx]), 0.0, 1.0)
        per_fold.append(
            {
                "fold": fold,
                "metrics": evaluate_predictions(
                    y[test_idx],
                    pred,
                    w[test_idx],
                    is_stress[test_idx],
                    motion[test_idx],
                    block_type=block_type[test_idx],
                ),
            }
        )
    return {"folds": per_fold}
