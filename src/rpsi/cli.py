"""Command line interface: ``rpsi preprocess | train | evaluate | baseline | inspect``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

__all__ = ["main", "build_parser"]


def _configure_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity < 0 else logging.INFO if verbosity == 0 else logging.DEBUG
    logging.basicConfig(
        level=level, format="%(asctime)s %(levelname)-7s %(name)s | %(message)s", datefmt="%H:%M:%S"
    )


def _load_config(args) -> Config:
    cfg = Config.from_yaml(args.config) if args.config else Config()
    for attr in ("raw_root", "cache_root", "output_root"):
        value = getattr(args, attr, None)
        if value:
            setattr(cfg, attr, Path(value))
    for attr in ("epochs", "batch_size", "n_folds", "fold", "device", "seed"):
        value = getattr(args, attr, None)
        if value is not None:
            setattr(cfg.train, attr, value)
    return cfg


def cmd_preprocess(args) -> int:
    from .data.preprocess import preprocess_dataset, summarise

    cfg = _load_config(args)
    manifest = preprocess_dataset(
        cfg, limit=args.limit, conditions=tuple(args.conditions) if args.conditions else None
    )
    if manifest.empty:
        print("no windows produced", file=sys.stderr)
        return 1

    # Count condition/session pairs: a session_id such as "f01" recurs once per
    # condition, so counting unique ids alone under-reports recordings threefold.
    n_recordings = manifest.groupby(["condition", "session_id"]).ngroups
    print(
        f"\n{len(manifest)} windows from {n_recordings} recordings "
        f"({manifest['subject'].nunique()} participants)\n"
    )
    print(summarise(manifest).to_string(index=False))
    print(f"\ncache: {cfg.cache_root}")
    return 0


def cmd_train(args) -> int:
    from .train import run_cv

    cfg = _load_config(args)
    summary = run_cv(cfg)
    print(json.dumps(summary["aggregate"], indent=2))
    print(f"\nartifacts: {cfg.output_root}")
    return 0


def cmd_evaluate(args) -> int:
    cfg = _load_config(args)
    path = Path(cfg.output_root) / "summary.json"
    if not path.exists():
        print(f"{path} not found; run `rpsi train` first", file=sys.stderr)
        return 1
    with open(path) as fh:
        summary = json.load(fh)

    agg = summary.get("aggregate", {})
    print(f"{'metric':<34}{'mean':>10}{'std':>10}")
    print("-" * 54)
    for name, stats in agg.items():
        print(f"{name:<34}{stats['mean']:>10.4f}{stats['std']:>10.4f}")
    return 0


def cmd_baseline(args) -> int:
    from .baselines import gbdt_baseline, motion_baseline

    cfg = _load_config(args)
    manifest = pd.read_csv(Path(cfg.cache_root) / "manifest.csv")

    out = {"motion_threshold": motion_baseline(manifest)}
    if args.gbdt:
        folds = gbdt_baseline(cfg, manifest)["folds"]
        lm = [f["metrics"]["low_motion"]["auroc"] for f in folds]
        lm = [v for v in lm if np.isfinite(v)]
        out["gbdt"] = {
            "n_folds": len(folds),
            "low_motion_auroc_mean": float(np.mean(lm)) if lm else float("nan"),
            "mae_mean": float(np.mean([f["metrics"]["regression"]["mae"] for f in folds])),
            "folds": folds,
        }

    # Written next to the model's own results so the figure script can plot both
    # from the same run directory.
    out_root = Path(cfg.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "baselines.json", "w") as fh:
        json.dump(out, fh, indent=2)

    summary = {k: v for k, v in out.items()}
    if "gbdt" in summary:
        summary["gbdt"] = {k: v for k, v in summary["gbdt"].items() if k != "folds"}
    print(json.dumps(summary, indent=2))
    print(f"\nwritten: {out_root / 'baselines.json'}")
    return 0


def cmd_inspect(args) -> int:
    """Print the protocol segmentation of one session, for sanity-checking labels."""
    from .data.empatica import load_session
    from .data.protocol import segment_session

    cfg = _load_config(args)
    folder = Path(args.session)
    condition = args.condition or folder.parent.name

    session = load_session(folder, condition)
    blocks = segment_session(
        session.condition,
        session.protocol_version,
        session.tags,
        session.duration_s,
        cfg.label.sprint_max_s,
        cfg.label.baseline_window_s,
        cfg.label.post_protocol_s,
    )
    print(
        f"{session.session_id}  subject={session.subject}  {session.condition} "
        f"{session.protocol_version}  {session.duration_s:.0f}s  {len(session.tags)} tags\n"
    )
    print(f"{'start':>8}{'end':>9}{'dur':>7}  {'type':<20}{'stage':<20}inferred")
    print("-" * 76)
    for b in blocks:
        print(
            f"{b.start_s:>8.1f}{b.end_s:>9.1f}{b.duration_s:>7.1f}  "
            f"{b.block_type.value:<20}{b.stage:<20}{b.inferred}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rpsi", description=__doc__)
    parser.add_argument("-v", "--verbose", action="count", default=0)
    parser.add_argument("-q", "--quiet", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, *, training: bool = False):
        p.add_argument("--config", type=str, help="path to a YAML config")
        p.add_argument("--raw-root", dest="raw_root", type=str)
        p.add_argument("--cache-root", dest="cache_root", type=str)
        p.add_argument("--output-root", dest="output_root", type=str)
        if training:
            p.add_argument("--epochs", type=int)
            p.add_argument("--batch-size", dest="batch_size", type=int)
            p.add_argument("--n-folds", dest="n_folds", type=int)
            p.add_argument("--fold", type=int, help="run a single fold only")
            p.add_argument("--device", type=str)
            p.add_argument("--seed", type=int)

    p = sub.add_parser("preprocess", help="window the raw release into the cache")
    common(p)
    p.add_argument("--limit", type=int, help="process only the first N sessions")
    p.add_argument("--conditions", nargs="+", choices=["STRESS", "AEROBIC", "ANAEROBIC"])
    p.set_defaults(func=cmd_preprocess)

    p = sub.add_parser("train", help="subject-wise cross-validated training")
    common(p, training=True)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="print the aggregated results of a finished run")
    common(p)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("baseline", help="score the reference models")
    common(p, training=True)
    p.add_argument("--gbdt", action="store_true", help="also fit the tree baseline")
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("inspect", help="show the protocol segmentation of one session")
    common(p)
    p.add_argument("session", type=str, help="path to a participant folder")
    p.add_argument("--condition", type=str, choices=["STRESS", "AEROBIC", "ANAEROBIC"])
    p.set_defaults(func=cmd_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _configure_logging(-1 if args.quiet else args.verbose)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
