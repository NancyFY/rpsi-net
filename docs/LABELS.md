# Deriving the RPSI target

The PhysioNet release contains no strain index. This document explains how one
is constructed, and — just as importantly — which parts of the construction are
read off authoritative sources and which are inferred.

## Definition

RPSI is the share of a person's currently elevated autonomic strain that is
attributable to psychological stress rather than to mechanical work.

```
RPSI = 0   strain is entirely exertional
RPSI = 1   strain is entirely psychological
```

## Why this is not simply a session classifier

The naive target — 1 for every window of a stress session, 0 for every window of
an exercise session — is learnable by a rule that needs no physiology at all:

```
RPSI ≈ 1 - motion_energy
```

Stress sessions are seated and exercise sessions are not, so a wrist
accelerometer alone scores well. Such a model is useless in deployment, where
the interesting question is always asked of someone who is sitting still.

What breaks the shortcut is **post-exercise recovery**. Between Wingate sprints
and after the aerobic ramp, participants sit still with heart rates well above
resting while oxygen debt is repaid. Those windows have near-zero motion and a
target of 0. A model can only separate them from cognitive-task windows by
reading the BVP and EDA morphology.

The four cases:

| block | motion | strain | target | weight |
|---|---|---|---|---|
| exercise work | high | high | 0.0 | 1.0 |
| **exercise recovery** | **~zero** | **high** | **0.0** | **1.0** |
| stress task | ~zero | elevated | 0.5 + 0.5·s | 1.0 |
| stress rest | ~zero | low | 0.5 + 0.5·s | 0.5 |
| stress baseline | ~zero | low | 0.5 + 0.5·s | 0.3 |
| exercise baseline / unsegmented | — | — | — | 0.0 |

`rpsi.metrics.low_motion_auroc` scores the model on the low-motion subset alone,
which is the honest measure of whether it learned physiology or movement.

## The stress floor

Stress-task windows are mapped into `[0.5, 1.0]` rather than `[0, 1]`. A seated
cognitive task involves no mechanical work, so by construction none of the
strain present can be exertional; the share is at least a half regardless of how
intense the participant found it. The self-report determines how far above the
floor the target sits, not whether it is above it.

## Self-report scaling

`s` is the participant's 0–10 rating for that protocol stage, rescaled within
that participant's own observed range (`label.subject_relative`, default true).

Participants use the scale very differently. In this release one never reports
above 3 across the entire protocol while another never reports below 4. An
absolute `r / 10` mapping would encode reporting style as physiology. Set
`subject_relative: false` for the absolute mapping.

## Provenance of the protocol segmentation

### Authoritative: stress task spans

`Wearable_Dataset.ipynb`, shipped with the release, shades the cognitive-task
spans by tag index. Its loader prepends the session start time to the tag
vector, so index 0 is the start of the recording and index *k* is the *k*-th
button press. Transcribed directly:

| version | task spans |
|---|---|
| V1 (`Sxx`) | Stroop 3–4, TMCT 5–6, Real Opinion 7–8, Opposite Opinion 9–10, Subtract 11–12 |
| V2 (`fxx`) | TMCT 2–3, Real Opinion 4–5, Opposite Opinion 6–7, Subtract 8–9 |

### Inferred: rest spans

The gaps between the task spans, matched to the column order of
`Stress_Level_v1.csv` / `Stress_Level_v2.csv`. Marked `inferred=True` and
weighted at 0.5.

### Inferred: exercise segmentation

The notebook shades no spans for the exercise protocols, so these come from tag
*timing* rather than an index table:

* **Anaerobic** — inter-tag intervals shorter than `sprint_max_s` (90 s) are
  maximal sprints; longer ones are recovery. Validated against all 32 anaerobic
  sessions in the release: the rule recovers exactly the 3 sprints of protocol
  V1 (measured 28–42 s, separated by 200–296 s recoveries) and the 4 of V2.
* **Aerobic** — each inter-tag interval is a graded stage; the last is cooldown.

A timing rule was chosen over an index table because an index table breaks on
the sessions the release actually contains: interrupted recordings split across
two folders (`S11_a`/`S11_b`, `S16_a`/`S16_b`, `f14_a`/`f14_b`), participants
who stopped early (`S03`, `S06`, `S07`), an empty tag file (`f14_a`), and
`AEROBIC/f07`, whose button presses are recorded out of chronological order.

## Protocol edges

Recordings begin when the wristband is fitted, not when the protocol starts.
Measured motion energy over the pre-first-tag span averages 0.68–0.80 — higher
than during the early stages of cycling — because it contains instrumentation,
walking to the ergometer and mounting it. The post-last-tag span is dismounting
and doffing.

Only `baseline_window_s` (180 s) before the first press counts as baseline, and
only `post_protocol_s` (240 s) after the last press counts as recovery. The rest
is left unsupervised. Without this bound the recovery class — the class the whole
design depends on — fills with device-handling artefacts.

## Excluded sessions

From `data_constraints.txt`, excluded by default via `label.exclude_sessions`:

* `STRESS/f07` — recorded with the protective dock still fitted; PPG and
  temperature invalid.
* `STRESS/S02` — duplicated raw samples, which would place near-identical
  windows on both sides of a split.

Other constraints in that file (early termination, split recordings) are handled
by the timing-based segmentation and need no exclusion.

## Ablation

`label.strategy: session_type` reverts to the naive binary target. Comparing the
two under `low_motion_auroc` shows how much of a model's apparent performance
came from the shortcut.
