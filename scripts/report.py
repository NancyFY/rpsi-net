#!/usr/bin/env python3
"""Render a finished run's ``summary.json`` as a markdown table.

With ``--inject`` the table replaces the ``<!-- RESULTS -->`` marker in README.md,
so the published numbers always come from a real run rather than being typed in
by hand.

    python scripts/report.py runs/default --inject
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MARKER = "<!-- RESULTS -->"

ROWS = [
    ("MAE", ["regression", "mae"], "lower is better"),
    ("RMSE", ["regression", "rmse"], "lower is better"),
    ("Pearson r", ["regression", "pearson_r"], "target vs prediction"),
    ("AUROC (all windows)", ["auroc_all"], "stress vs exercise"),
    ("**AUROC (low-motion only)**", ["low_motion", "auroc"], "**the headline metric**"),
    ("— motion-only baseline, low-motion", ["motion_baseline_low_motion", "auroc"], "competitor"),
    (
        "AUROC (pre-protocol baseline only)",
        ["pre_protocol", "auroc"],
        "leakage probe — should be ~0.5",
    ),
    (
        "**AUROC (within stress session)**",
        ["within_session", "auroc"],
        "**momentary discrimination**",
    ),
    ("— motion-only baseline, all windows", ["motion_baseline_auroc_all"], "competitor"),
]


def dig(node, path):
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node if isinstance(node, (int, float)) else None


def render(summary: dict) -> str:
    folds = summary.get("folds", [])
    n_folds = len(folds)

    lines = [
        f"| metric | mean ± sd over {n_folds} folds | |",
        "|---|---|---|",
    ]
    for label, path, note in ROWS:
        values = [v for v in (dig(f["metrics"], path) for f in folds) if v is not None]
        if not values:
            continue
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / len(values)
        lines.append(f"| {label} | {mean:.3f} ± {var**0.5:.3f} | {note} |")

    lm = [f["metrics"].get("low_motion", {}) for f in folds]
    n_lm = sum(int(d.get("n", 0)) for d in lm)
    n_stress = sum(int(d.get("n_stress", 0)) for d in lm)
    subjects = sorted({s for f in folds for s in f.get("test_subjects", [])})

    lines += [
        "",
        f"Held-out participants: `{'`, `'.join(subjects)}`. "
        f"Low-motion subset: {n_lm} windows ({n_stress} stress, {n_lm - n_stress} exercise).",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="run directory containing summary.json")
    ap.add_argument("--inject", action="store_true", help="write the table into README.md")
    ap.add_argument("--readme", type=Path, default=Path("README.md"))
    args = ap.parse_args()

    with open(args.run / "summary.json") as fh:
        summary = json.load(fh)
    table = render(summary)
    print(table)

    if args.inject:
        text = args.readme.read_text()
        if MARKER not in text:
            raise SystemExit(f"{args.readme}: marker {MARKER} not found")
        head, _, tail = text.partition(MARKER)
        args.readme.write_text(head + table + tail)
        print(f"\ninjected into {args.readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
