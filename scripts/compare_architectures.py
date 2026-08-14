#!/usr/bin/env python
"""Compare encoder architectures on accuracy, validity and cost.

Every run compared here shares its preprocessing, targets, loss terms, sampler,
folds and seed; only ``model.encoder`` differs. That is what makes the table
readable as an architecture comparison rather than a comparison of pipelines.

Four accuracy/validity columns are reported, and two cost columns, because on
this dataset the cheap ones are decisive: an encoder that scores well on the
pooled metric while also scoring well on the leakage probe has learned the
recording, not the state.

    python scripts/compare_architectures.py \\
        dilated=runs/dilated tcn=runs/tcn resnet=runs/resnet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rpsi.config import ModelConfig
from rpsi.models.encoder import build_encoder, receptive_field_s

FIELDS = {
    "low_motion_auroc": "pooled LM",
    "pre_protocol_auroc": "leakage",
    "within_session_auroc": "within-session",
    "mae": "MAE",
}


def _run_row(run: Path) -> dict:
    summary = json.loads((run / "summary.json").read_text())["aggregate"]
    row = {}
    for key, label in FIELDS.items():
        node = summary.get(key, {})
        row[label] = (node.get("mean", float("nan")), node.get("std", float("nan")))

    seconds = [
        pd.read_csv(p)["seconds"].mean()
        for p in sorted(run.glob("fold_*/history.csv"))
        if p.exists()
    ]
    row["epoch_s"] = float(np.mean(seconds)) if seconds else float("nan")
    return row


def _static_row(arch: str) -> dict:
    """Parameter count and measured receptive field, independent of any run."""
    cfg = ModelConfig(encoder=arch)
    encoder = build_encoder(arch, 3, cfg)
    return {
        "params": sum(p.numel() for p in encoder.parameters()),
        "rf_s": receptive_field_s(encoder),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="arch=path/to/run, e.g. tcn=runs/tcn")
    ap.add_argument("--out", type=Path, help="write the table as JSON here")
    args = ap.parse_args()

    table = {}
    for item in args.runs:
        arch, _, path = item.partition("=")
        run = Path(path)
        if not (run / "summary.json").exists():
            print(f"  (skipping {arch}: {run}/summary.json not written yet)")
            continue
        table[arch] = {**_static_row(arch), **_run_row(run)}

    if not table:
        raise SystemExit("no completed runs given")

    header = f"{'encoder':10}{'params':>9}{'field':>8}{'s/epoch':>9}" + "".join(
        f"{label:>17}" for label in FIELDS.values()
    )
    print(header)
    print("-" * len(header))
    for arch, row in table.items():
        line = f"{arch:10}{row['params']:9,d}{row['rf_s']:7.1f}s{row['epoch_s']:9.0f}"
        for label in FIELDS.values():
            mean, std = row[label]
            line += f"{mean:11.3f} ±{std:4.3f}"
        print(line)

    if args.out:
        args.out.write_text(json.dumps(table, indent=2, default=float))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
