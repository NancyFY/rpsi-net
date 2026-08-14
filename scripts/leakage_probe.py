#!/usr/bin/env python
"""Decompose pre-protocol leakage: which inputs still carry recording identity?

The validity probe ``pre_protocol_auroc`` asks a single question -- on windows
recorded *before* either protocol begins, can the condition still be told apart?
Its ideal value is 0.5, because at that point the two groups differ only in what
is about to happen to them.

When the answer is above chance, the useful follow-up is *through which input*.
This script answers that by scoring, on pre-protocol baseline windows only:

* the trained model's own prediction;
* each hand-computed physics observable on its own (motion, work debt, arousal);
* the auxiliary HRV/arousal vector jointly, via a subject-wise cross-validated
  logistic regression -- the strongest linear read-out of those five scalars.

A path that scores well above 0.5 is a route from recording identity to the
prediction, and any debiasing that does not cover it is incomplete.

    python scripts/leakage_probe.py --run runs/default --cache data/processed

``--run`` is optional: omitting it scores the inputs alone, which means a
preprocessing change can be evaluated before spending anything on training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rpsi.metrics import auroc


def _undirected(value: float) -> float:
    """Fold a single-feature AUROC onto [0.5, 1].

    A raw AUROC of 0.30 is exactly as much leakage as 0.70 -- the sign only says
    which condition happens to score higher. The fitted probes below choose
    their own sign, so single features are folded to keep the column comparable.
    """
    return float(max(value, 1.0 - value)) if np.isfinite(value) else value


def _load_predictions(run: Path) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(run.glob("fold_*/predictions.csv"))]
    if not frames:
        raise SystemExit(f"no fold_*/predictions.csv under {run}")
    return pd.concat(frames, ignore_index=True)


def _load_aux(cache: Path, manifest: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Gather the auxiliary matrix for the manifest rows, shard by shard."""
    names: list[str] = []
    out = None
    for shard, group in manifest.groupby("shard"):
        with np.load(cache / shard, allow_pickle=False) as data:
            if "aux" not in data:
                raise SystemExit("cache has no aux matrix; preprocess with aux_features: true")
            if not names:
                names = [str(x) for x in data["aux_names"]]
            block = np.asarray(data["aux"])[group["index"].to_numpy()]
        if out is None:
            out = np.zeros((len(manifest), block.shape[1]), dtype=np.float64)
        out[manifest.index.get_indexer(group.index)] = block
    return (out if out is not None else np.zeros((0, 0))), names


def _grouped_logistic_auroc(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Out-of-fold AUROC of a logistic read-out, holding out whole subjects.

    Subject-wise folds matter even for a five-feature probe: HRV scalars are
    strongly person-specific, and a window-level split would let the probe
    memorise individuals rather than measure a shared leak.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    if len(np.unique(y)) < 2 or len(np.unique(groups)) < 3:
        return float("nan")
    n_splits = min(5, len(np.unique(groups)))
    pred = np.zeros(len(y))
    for train, test in GroupKFold(n_splits=n_splits).split(x, y, groups):
        if len(np.unique(y[train])) < 2:
            pred[test] = 0.5
            continue
        scaler = StandardScaler().fit(x[train])
        model = LogisticRegression(max_iter=1000).fit(scaler.transform(x[train]), y[train])
        pred[test] = model.predict_proba(scaler.transform(x[test]))[:, 1]
    return auroc(y.astype(bool), pred)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, help="omit to score the inputs alone, with no model")
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="write the table as JSON here")
    args = ap.parse_args()

    manifest = pd.read_csv(args.cache / "manifest.csv")
    manifest = manifest[manifest["block_type"] == "baseline"]
    key = ["subject", "session_id", "condition", "t_start"]

    if args.run is not None:
        preds = _load_predictions(args.run)
        preds = preds[preds["block_type"] == "baseline"].reset_index(drop=True)
        if preds.empty:
            raise SystemExit("no pre-protocol baseline windows in the predictions")
        merged = preds.merge(manifest[[*key, "shard", "index"]], on=key, how="inner")
    else:
        merged = manifest
    merged = merged.reset_index(drop=True)

    y = (merged["condition"].str.upper() == "STRESS").to_numpy()
    groups = merged["subject"].to_numpy()

    table: dict[str, float | int] = {
        "n_windows": int(len(merged)),
        "n_subjects": int(len(np.unique(groups))),
    }
    if "pred" in merged:
        table["model"] = auroc(y, merged["pred"].to_numpy())
    for column in ("arousal", "motion", "work_debt"):
        table[column] = _undirected(auroc(y, merged[column].to_numpy()))

    aux, names = _load_aux(args.cache, merged[["shard", "index"]].copy())
    if aux.size:
        table["aux_joint"] = _grouped_logistic_auroc(aux, y, groups)
        for j, name in enumerate(names):
            table[f"aux::{name}"] = _undirected(auroc(y, aux[:, j]))

    width = max(len(k) for k in table)
    label = args.run if args.run is not None else f"{args.cache} (inputs only)"
    print(f"pre-protocol leakage, {label} (0.500 = no recording identity)\n")
    for k, v in table.items():
        print(f"  {k:<{width}}  {v:.3f}" if isinstance(v, float) else f"  {k:<{width}}  {v}")

    if args.out:
        args.out.write_text(json.dumps(table, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
