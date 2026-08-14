#!/usr/bin/env python3
"""Regenerate every figure in ``docs/figures/`` from a finished run.

    python scripts/make_figures.py --run runs/default --cache data/processed

Each figure is written twice — ``<name>.png`` and ``<name>-dark.png`` — so the
README can serve the right one through a ``<picture>`` element on GitHub's light
and dark themes. The dark variants are stepped for the dark surface rather than
being an inverted copy of the light ones.

Nothing here invents data: every number comes from ``manifest.csv``, the fold
``predictions.csv`` files, ``summary.json`` and ``baselines.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# --------------------------------------------------------------------------- #
# Palette. Categorical slots 1-3 of a validated eight-hue set; the first three
# clear the all-pairs colour-vision-deficiency and normal-vision floors in both
# modes. Every figure additionally direct-labels its series, so identity is
# never carried by hue alone.
# --------------------------------------------------------------------------- #
THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "s1": "#2a78d6",  # blue
        "s2": "#eb6834",  # orange
        "s3": "#1baf7a",  # aqua
        "band": "#0b0b0b",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
        "band": "#ffffff",
    },
}

LOW_MOTION = 0.2
FONT = ["DejaVu Sans", "sans-serif"]


def style(t: dict) -> None:
    plt.rcParams.update(
        {
            "font.family": FONT,
            "font.size": 10,
            "figure.facecolor": t["surface"],
            "axes.facecolor": t["surface"],
            "savefig.facecolor": t["surface"],
            "text.color": t["ink"],
            "axes.labelcolor": t["ink2"],
            "axes.edgecolor": t["axis"],
            "xtick.color": t["muted"],
            "ytick.color": t["muted"],
            "grid.color": t["grid"],
            "axes.grid": True,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "figure.dpi": 160,
        }
    )


def finish(fig, path: Path, t: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=t["surface"])
    plt.close(fig)
    print(f"  {path}")


def title(ax, text: str, sub: str | None, t: dict) -> None:
    """Left-aligned title with an optional subtitle stacked beneath it.

    Drawn as free text rather than ``set_title`` so the two lines can be spaced
    independently; a subtitle placed via ``set_title`` padding overlaps the
    title once it wraps.
    """
    ax.text(
        0,
        1.19 if sub else 1.05,
        text,
        transform=ax.transAxes,
        fontsize=11.5,
        color=t["ink"],
        va="bottom",
        ha="left",
    )
    if sub:
        ax.text(
            0,
            1.045,
            sub,
            transform=ax.transAxes,
            fontsize=8.8,
            color=t["muted"],
            va="bottom",
            ha="left",
        )


# --------------------------------------------------------------------------- #
# 1. the confuser: why this problem is hard, and that the model solves it
# --------------------------------------------------------------------------- #
def fig_confuser(manifest: pd.DataFrame, preds: pd.DataFrame, t: dict, out: Path) -> None:
    style(t)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.1))

    stress = manifest[manifest.block_type == "stress_task"].motion.to_numpy()
    recov = manifest[manifest.block_type == "exercise_recovery"].motion.to_numpy()
    bins = np.linspace(0, 1, 34)

    for data, colour, label in (
        (stress, t["s1"], "Cognitive stress"),
        (recov, t["s2"], "Exercise recovery"),
    ):
        ax1.hist(data, bins=bins, density=True, color=colour, alpha=0.55, linewidth=0)
        ax1.hist(
            data, bins=bins, density=True, histtype="step", color=colour, linewidth=2, label=label
        )

    ax1.axvspan(0, LOW_MOTION, color=t["band"], alpha=0.06, linewidth=0, zorder=0)
    ax1.axvline(LOW_MOTION, color=t["muted"], linewidth=1, linestyle=(0, (4, 3)))
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.18)
    ax1.text(
        LOW_MOTION + 0.02,
        ax1.get_ylim()[1] * 0.62,
        f"low-motion band (≤ {LOW_MOTION})\nscored separately",
        fontsize=8.5,
        color=t["muted"],
        va="top",
    )
    ax1.set_xlabel("motion energy  (0 = still, 1 = vigorous)")
    ax1.set_ylabel("density of windows")
    ax1.set_xlim(0, 1)
    ax1.legend(loc="upper right", fontsize=9)
    title(ax1, "The two classes overlap where it counts", "movement alone cannot separate them", t)

    lm = preds[preds.motion <= LOW_MOTION]
    s_pred = lm[lm.is_stress > 0.5].pred.to_numpy()
    e_pred = lm[lm.is_stress <= 0.5].pred.to_numpy()
    pbins = np.linspace(0, 1, 30)
    for data, colour, label in (
        (s_pred, t["s1"], "Cognitive stress"),
        (e_pred, t["s2"], "Exercise recovery"),
    ):
        ax2.hist(data, bins=pbins, density=True, color=colour, alpha=0.55, linewidth=0)
        ax2.hist(
            data, bins=pbins, density=True, histtype="step", color=colour, linewidth=2, label=label
        )

    ax2.set_xlabel("predicted RPSI  (held-out participants)")
    ax2.set_ylabel("density of windows")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.12)
    ax2.legend(loc="upper right", fontsize=9)
    title(
        ax2,
        "The model separates them anyway",
        f"{len(lm)} low-motion windows · {len(s_pred)} stress / {len(e_pred)} recovery",
        t,
    )

    fig.tight_layout()
    finish(fig, out, t)


# --------------------------------------------------------------------------- #
# 2. work debt: the physics prior that outlives the motion
# --------------------------------------------------------------------------- #
def fig_work_debt(manifest: pd.DataFrame, t: dict, out: Path) -> None:
    style(t)
    sess = manifest[manifest.condition == "ANAEROBIC"]
    # Choose the session with the largest measured debt-over-motion gap, i.e. the
    # clearest instance of the effect. The selection rule is stated in the
    # caption so the choice is not mistaken for a typical session.
    gaps = (sess.work_debt - sess.motion).groupby(sess.session_id).max()
    sid = gaps.idxmax()
    d = sess[sess.session_id == sid].sort_values("t_start")

    fig, ax = plt.subplots(figsize=(11, 3.9))
    mins = d.t_start / 60.0

    sprint = d.block_type == "exercise_work"
    shaded = False
    for _, row in d[sprint].iterrows():
        ax.axvspan(
            row.t_start / 60,
            (row.t_start + 60) / 60,
            color=t["muted"],
            alpha=0.16,
            linewidth=0,
            zorder=0,
            label=None if shaded else "_",
        )
        shaded = True

    ax.plot(mins, d.motion, color=t["s1"], linewidth=2, label="motion energy (measured)")
    ax.plot(mins, d.work_debt, color=t["s2"], linewidth=2, label="work debt (τ = 180 s)")
    ax.fill_between(
        mins,
        d.motion,
        d.work_debt,
        where=(d.work_debt >= d.motion),
        color=t["s2"],
        alpha=0.13,
        linewidth=0,
    )

    ax.set_xlabel(f"time into session (minutes) — anaerobic, participant {sid}")
    ax.set_ylabel("normalised [0, 1]")
    ax.set_ylim(0, 1.05)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor=t["muted"], alpha=0.16, label="maximal sprint"))
    labels.append("maximal sprint")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=9, ncol=3)
    title(
        ax,
        "Metabolic cost outlives the movement that caused it",
        "shaded gap = strain the accelerometer can no longer see · without it a recovering "
        "athlete reads as 'stressed' · session with the largest such gap",
        t,
    )
    fig.tight_layout()
    finish(fig, out, t)


# --------------------------------------------------------------------------- #
# 3. per-session behaviour on held-out participants
# --------------------------------------------------------------------------- #
def fig_timeline(preds: pd.DataFrame, t: dict, out: Path) -> None:
    """Two conditions from the *same* held-out participant, stacked.

    Using one participant makes the comparison within-person: the difference
    between the panels cannot be explained by physiology differing between two
    people.
    """
    style(t)

    wanted = ["STRESS", "ANAEROBIC"]
    candidates = (
        preds[preds.condition.isin(wanted)]
        .groupby("subject")
        .condition.nunique()
        .pipe(lambda s: s[s == len(wanted)])
    )
    if candidates.empty:
        return
    counts = preds[preds.subject.isin(candidates.index)].groupby("subject").size()
    subject = counts.idxmax()

    picks = []
    for cond in wanted:
        d = preds[(preds.subject == subject) & (preds.condition == cond)]
        if len(d):
            picks.append((cond, d.sort_values("t_start")))
    if not picks:
        return

    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 3.1 * len(picks)))
    axes = np.atleast_1d(axes)

    for ax, (cond, d) in zip(axes, picks, strict=False):
        mins = d.t_start / 60.0
        highlight = "stress_task" if cond == "STRESS" else "exercise_work"
        note = "cognitive task" if cond == "STRESS" else "maximal sprint"
        for _, row in d[d.block_type == highlight].iterrows():
            ax.axvspan(
                row.t_start / 60,
                (row.t_start + 60) / 60,
                color=t["muted"],
                alpha=0.18,
                linewidth=0,
                zorder=0,
            )

        sup = d[d.weight > 0]
        ax.plot(
            sup.t_start / 60,
            sup.target,
            color=t["s2"],
            linewidth=2,
            drawstyle="steps-post",
            label="RPSI target",
        )
        ax.plot(mins, d.pred, color=t["s1"], linewidth=2, label="RPSI predicted")

        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel("RPSI")
        ax.set_xlabel(f"time into session (minutes) — {cond.lower()}")
        handles, labels = ax.get_legend_handles_labels()
        handles.append(Patch(facecolor=t["muted"], alpha=0.18))
        labels.append(note)
        ax.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=9, ncol=3
        )

    title(
        axes[0],
        f"Both sessions of one held-out participant ({subject})",
        "trained on 36 participants, the prediction now rises during individual cognitive "
        "tasks — and stays low through every anaerobic recovery",
        t,
    )
    fig.tight_layout(h_pad=3.2)
    finish(fig, out, t)


# --------------------------------------------------------------------------- #
# 4. model comparison on the metric that matters
# --------------------------------------------------------------------------- #
def fig_results(summary: dict, baselines: dict, t: dict, out: Path) -> None:
    style(t)
    folds = summary.get("folds", [])

    model_lm = [f["metrics"]["low_motion"]["auroc"] for f in folds]
    motion_lm = [f["metrics"]["motion_baseline_low_motion"]["auroc"] for f in folds]
    gbdt_lm = [
        f["metrics"]["low_motion"]["auroc"] for f in baselines.get("gbdt", {}).get("folds", [])
    ]

    rows = [
        ("Motion-only rule", motion_lm, t["s3"]),
        ("Gradient-boosted trees", gbdt_lm, t["s2"]),
        ("Contrastive PINN", model_lm, t["s1"]),
    ]
    rows = [(n, [v for v in vals if np.isfinite(v)], c) for n, vals, c in rows if vals]

    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    for i, (_name, vals, colour) in enumerate(rows):
        mean = float(np.mean(vals))
        ax.plot(
            vals, [i] * len(vals), "o", color=colour, markersize=8, alpha=0.45, markeredgewidth=0
        )
        ax.plot(
            [mean],
            [i],
            "o",
            color=colour,
            markersize=14,
            markeredgecolor=t["surface"],
            markeredgewidth=2,
        )
        ax.text(mean, i + 0.30, f"{mean:.3f}", ha="center", fontsize=10, color=t["ink"])

    ax.axvline(0.5, color=t["muted"], linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.504, -0.5, "chance", fontsize=8.5, color=t["muted"], va="bottom")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _, _ in rows], color=t["ink"])
    ax.set_ylim(-0.6, len(rows) - 0.35)
    ax.set_xlim(0.45, 1.02)
    ax.set_xlabel("AUROC on low-motion windows  (small dots = individual folds)")
    ax.grid(axis="y", visible=False)
    title(
        ax,
        "Stress vs exercise when nobody is moving",
        "36 participants · subject-wise 5-fold cross-validation · larger dot = mean",
        t,
    )
    fig.tight_layout()
    finish(fig, out, t)


# --------------------------------------------------------------------------- #
# 4b. what the headline metric is actually measuring
# --------------------------------------------------------------------------- #
def fig_validity(summary: dict, t: dict, out: Path) -> None:
    """Three evaluations of the *same* predictions, hardest last.

    One hue throughout: these are not competing models, they are one model
    scored on three test sets. Colour would imply otherwise.
    """
    style(t)
    agg = summary.get("aggregate", {})

    rows = [
        ("Pooled, low-motion windows\n(the headline metric)", "low_motion_auroc"),
        ("Pre-protocol baseline only\n(before anything has happened)", "pre_protocol_auroc"),
        ("Within a stress session\ntask vs scheduled rest", "within_session_auroc"),
    ]
    rows = [(lab, agg[k]["mean"], agg[k]["std"]) for lab, k in rows if k in agg]
    if not rows:
        return

    fig, ax = plt.subplots(figsize=(9.8, 3.4))
    for i, (_, mean, sd) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot(
            [mean - sd, mean + sd],
            [y, y],
            color=t["s1"],
            linewidth=2,
            alpha=0.35,
            solid_capstyle="round",
        )
        ax.plot(
            [mean],
            [y],
            "o",
            color=t["s1"],
            markersize=13,
            markeredgecolor=t["surface"],
            markeredgewidth=2,
        )
        ax.text(mean, y + 0.26, f"{mean:.3f}", ha="center", fontsize=10.5, color=t["ink"])

    ax.axvline(0.5, color=t["muted"], linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.507, -0.62, "chance", fontsize=8.5, color=t["muted"], va="bottom")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for lab, _, _ in rows][::-1], color=t["ink"], fontsize=9.5)
    ax.set_ylim(-0.75, len(rows) - 0.45)
    ax.set_xlim(0.44, 1.03)
    ax.set_xlabel("AUROC  (bar = ± 1 sd across the 5 folds)")
    ax.grid(axis="y", visible=False)
    title(
        ax,
        "What the headline number is actually measuring",
        "the same model and the same predictions, scored three ways — "
        "the separation is already there before the protocol starts",
        t,
    )
    fig.tight_layout()
    finish(fig, out, t)


# --------------------------------------------------------------------------- #
# 5. calibration — reported because it is the weak point
# --------------------------------------------------------------------------- #
def fig_calibration(preds: pd.DataFrame, t: dict, out: Path) -> None:
    style(t)
    order = [
        ("exercise_work", "Exercise\nwork"),
        ("exercise_recovery", "Exercise\nrecovery"),
        ("stress_rest", "Stress\nrest"),
        ("stress_task", "Stress\ntask"),
    ]
    present = [(k, lab) for k, lab in order if (preds.block_type == k).sum() > 0]

    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    rng = np.random.default_rng(0)

    for i, (key, _) in enumerate(present):
        d = preds[preds.block_type == key]
        colour = t["s2"] if key.startswith("exercise") else t["s1"]
        jitter = rng.uniform(-0.16, 0.16, len(d))
        ax.plot(
            i + jitter, d.pred, "o", markersize=2.6, color=colour, alpha=0.20, markeredgewidth=0
        )
        med = float(d.pred.median())
        ax.plot([i - 0.30, i + 0.30], [med, med], color=colour, linewidth=3, solid_capstyle="round")

        sup = d[d.weight > 0]
        if len(sup):
            tgt = float(sup.target.mean())
            ax.plot(
                [i - 0.30, i + 0.30],
                [tgt, tgt],
                color=t["ink"],
                linewidth=1.6,
                linestyle=(0, (3, 2)),
            )

    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([lab for _, lab in present], color=t["ink"])
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("predicted RPSI")
    ax.grid(axis="x", visible=False)
    ax.legend(
        handles=[
            plt.Line2D([], [], color=t["s1"], linewidth=3, label="median prediction"),
            plt.Line2D(
                [], [], color=t["ink"], linewidth=1.6, linestyle=(0, (3, 2)), label="mean target"
            ),
        ],
        loc="upper left",
        fontsize=9,
        ncol=2,
    )
    title(
        ax,
        "Ranking is good; absolute calibration is not",
        "predictions compress toward the middle — an open item, not a solved one",
        t,
    )
    fig.tight_layout()
    finish(fig, out, t)


# --------------------------------------------------------------------------- #
def load_predictions(run: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(run.glob("fold_*/predictions.csv")):
        frame = pd.read_csv(path)
        frame["fold"] = int(path.parent.name.split("_")[1])
        frames.append(frame)
    if not frames:
        raise SystemExit(f"no predictions found under {run}; run `rpsi train` first")
    out = pd.concat(frames, ignore_index=True)
    if "block_type" not in out.columns:
        raise SystemExit(
            "predictions.csv predates the identity join; re-run `rpsi train` to regenerate"
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("runs/default"))
    ap.add_argument("--cache", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = ap.parse_args()

    manifest = pd.read_csv(args.cache / "manifest.csv")
    preds = load_predictions(args.run)
    with open(args.run / "summary.json") as fh:
        summary = json.load(fh)
    baselines = {}
    if (args.run / "baselines.json").exists():
        with open(args.run / "baselines.json") as fh:
            baselines = json.load(fh)

    for mode, theme in THEMES.items():
        suffix = "" if mode == "light" else "-dark"
        print(f"{mode}:")
        fig_confuser(manifest, preds, theme, args.out / f"confuser{suffix}.png")
        fig_work_debt(manifest, theme, args.out / f"work-debt{suffix}.png")
        fig_timeline(preds, theme, args.out / f"timeline{suffix}.png")
        fig_results(summary, baselines, theme, args.out / f"results{suffix}.png")
        fig_validity(summary, theme, args.out / f"validity{suffix}.png")
        fig_calibration(preds, theme, args.out / f"calibration{suffix}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
