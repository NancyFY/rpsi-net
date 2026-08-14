# rpsi-net

**Telling stress apart from exertion on a wrist, when the wrist isn't moving.**

A multimodal contrastive + physics-informed pipeline that estimates a **Relative
Physiological Strain Index (RPSI)** — the share of a person's elevated autonomic
strain attributable to psychological stress rather than to physical work — from
Empatica E4 recordings.

Built on the [Wearable Device Dataset from Induced Stress and Structured
Exercise Sessions](https://physionet.org/content/wearable-device-dataset/1.0.1/)
(PhysioNet, 100 sessions, 36 participants, stress / aerobic / anaerobic
protocols). Results below cover **the full cohort**: 36 participants, 98
recordings, 13 145 windows, subject-wise 5-fold cross-validation.

[![CI](https://github.com/NancyFY/rpsi-net/actions/workflows/ci.yml/badge.svg)](https://github.com/NancyFY/rpsi-net/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Dataset: PhysioNet](https://img.shields.io/badge/data-PhysioNet-b31b1b.svg)](https://physionet.org/content/wearable-device-dataset/1.0.1/)

```
RPSI = 0.0   strain is entirely exertional
RPSI = 1.0   strain is entirely psychological
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/architecture-dark.svg">
  <img src="docs/figures/architecture.svg" alt="Architecture: two 1-D encoders over physiology and kinematics feed a contrastive coupling and an RPSI head, with label-free physics residuals derived from raw acceleration." width="100%">
</picture>

---

## The problem worth solving

A wrist wearable that flags "high stress" whenever heart rate rises is measuring
exercise. The clinically and practically useful question is narrower and much
harder:

> This person is sitting still with a heart rate of 140. Are they anxious, or
> did they just get off a bike?

Both look identical to an accelerometer. Both look similar to a heart-rate
monitor. Separating them requires reading autonomic dynamics — and it requires a
training objective that does not let the model cheat.

**The cheat is real and it is easy.** Stress sessions in this dataset are seated;
exercise sessions are not. So the rule

```
RPSI ≈ 1 - motion_energy
```

scores well on aggregate metrics while having learned nothing about physiology.
Any honest evaluation on this dataset has to defeat that shortcut first.

Two design decisions do it:

1. **Post-exercise recovery windows are labelled RPSI = 0 at full weight.** They
   have near-zero motion and elevated strain, so they are indistinguishable from
   stress windows to a movement detector.
2. **The headline metric is AUROC restricted to low-motion windows only**
   (`motion_energy <= 0.2`). Every window a wrist accelerometer could have
   classified on its own is removed before scoring.

That removes the *movement* shortcut. It does not remove the *session-identity*
shortcut, which turns out to matter more — see Results, where two further probes
measure it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/confuser-dark.png">
  <img src="docs/figures/confuser.png" alt="Left: motion-energy distributions for cognitive-stress and exercise-recovery windows overlap heavily, including inside the low-motion band. Right: within that band the model's predicted RPSI separates the two classes." width="100%">
</picture>

*Left — the two classes overlap across the whole motion range, so movement alone
cannot separate them. Right — inside the low-motion band, where the
accelerometer has nothing left to say, the model's predictions still separate
them.*

---

## Results

**Full cohort: all 36 participants, 98 recordings, 13 145 windows.** Subject-wise
5-fold cross-validation — every participant is held out exactly once, and the two
sessions flagged in `data_constraints.txt` are excluded automatically.

<!-- RESULTS -->
| metric | mean ± sd over 5 folds | |
|---|---|---|
| MAE | 0.186 ± 0.025 | lower is better |
| RMSE | 0.243 ± 0.019 | lower is better |
| Pearson r | 0.725 ± 0.049 | target vs prediction |
| AUROC (all windows) | 0.899 ± 0.025 | stress vs exercise |
| **AUROC (low-motion only)** | 0.815 ± 0.047 | **the headline metric** |
| — motion-only baseline, low-motion | 0.848 ± 0.053 | competitor |
| AUROC (pre-protocol baseline only) | 0.732 ± 0.115 | leakage probe — should be ~0.5 |
| **AUROC (within stress session)** | 0.638 ± 0.041 | **momentary discrimination** |
| — motion-only baseline, all windows | 0.670 ± 0.053 | competitor |

Held-out participants: `S01`, `S02`, `S03`, `S04`, `S05`, `S06`, `S07`, `S08`, `S09`, `S10`, `S11`, `S12`, `S13`, `S14`, `S15`, `S16`, `S17`, `S18`, `f01`, `f02`, `f03`, `f04`, `f05`, `f06`, `f07`, `f08`, `f09`, `f10`, `f11`, `f12`, `f13`, `f14`, `f15`, `f16`, `f17`, `f18`. Low-motion subset: 4542 windows (2830 stress, 1712 exercise).

### The honest result: performance on this dataset tracks leakage

The RPSI target is a property of the *recording* — every window of a stress
session is positive — so any cue constant across a session (visit day, device
fit, resting autonomic level) is enough to score well. This repository measures
that directly rather than leaving it to the reader.

Two probes, computed on every run and printed by `rpsi evaluate`:

* **`pre_protocol_auroc`** — scored on pre-protocol baseline windows only, before
  the first cognitive task and before the first pedal stroke. Both conditions are
  people sitting quietly; there is nothing yet to detect. **Ideal is 0.5.**
* **`within_session_auroc`** — cognitive task versus scheduled rest *inside* one
  stress session. Same participant, same recording, same device fit, minutes
  apart. Every session-level cue is removed by construction. This is the
  momentary-discrimination number.

| model | pooled low-motion | pre-protocol leak | **within-session** | MAE |
|---|---|---|---|---|
| Motion-only rule | 0.852 | 0.510 | 0.451 | 0.512 |
| Gradient-boosted trees | 0.979 | 0.952 | 0.602 | 0.089 |
| Contrastive PINN — no debiasing (v1) | 0.988 | 0.976 | 0.566 | 0.162 |
| Contrastive PINN — debiasing round 1 | 0.813 | 0.769 ± 0.075 | 0.616 ± 0.086 | 0.197 |
| Contrastive PINN — **round 2 (default)** | 0.815 | **0.732 ± 0.115** | **0.638 ± 0.041** | 0.186 |
| *single arousal feature, no learning* | *0.768* | — | ***0.717*** | — |
| *ideal* | — | *0.500* | *0.879 (label ceiling)* | — |

The v1 row is from an earlier environment and is kept for the shape of the
story; every other learned row was produced tonight from one code state, one
cache and one seed, so those rows are comparable with each other. Round 1 and
round 2 differ only in the three changes described in `docs/MIGRATION.md`
section 10.

**Read the first two columns together.** Every model that scores above 0.95 on
the pooled metric also scores above 0.95 on the leakage probe. The motion-only
rule *cannot* leak — it sees only movement — and it tops out at 0.852, which is
the honest ceiling available from movement alone.

**The debiased model is the one to use, and its headline number is worse.**
Adding a gradient-reversed adversary on baseline windows drove leakage from 0.976
to the 0.73–0.77 range and the pooled metric fell from 0.988 to 0.815 — the
expected result if the old number was mostly shortcut, and the clearest evidence
that it was.

**The second round of debiasing moved both probes the right way, but not by
enough to call it established.** Leakage 0.769 → 0.732 and within-session
0.616 → 0.638, against fold-to-fold standard deviations of 0.08–0.12. The
direction is consistent and the mechanism is understood — see
`docs/MIGRATION.md` section 10, where the largest single fix turned out to be a
label asymmetry rather than anything in the model — but an effect that small
against that spread is a hypothesis supported by one seed, not a result. Five
folds at one seed is what this repository can afford on CPU; a fair test needs
several seeds.

**Every learned model lands at 0.60–0.65 on the only unconfounded metric, and a
single hand-built arousal feature beats all of them at 0.717.** That is the
finding, and three encoder architectures spanning receptive fields from 3.5 s to
the whole 60 s window do not change it (`docs/ARCHITECTURES.md`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/validity-dark.png">
  <img src="docs/figures/validity.png" alt="The debiased model scored three ways: pooled low-motion, pre-protocol baseline only, and within a stress session." width="100%">
</picture>

**None of this is overfitting in the train/test sense.** Folds are
subject-disjoint, per-participant AUROC is consistent, and a bootstrap resampling
*participants* rather than windows gave [0.958, 0.997] for v1. The models
generalise to unseen people — they generalise at recording identification.

**What can honestly be claimed:** the pipeline separates stress-protocol from
exercise-protocol recordings in held-out participants, and the debiased variant
does so with most of the session shortcut removed. **What cannot be claimed:**
that it detects moment-to-moment psychological stress. On the only test that
isolates that question, no configuration exceeds 0.65 — across eight objective
variants and three encoder architectures.

**What would actually fix it.** The confound is a property of the *dataset
design*: conditions were recorded as separate sessions, so condition and session
are inseparable. Training purely on within-session contrasts, or validating on a
corpus where stress and exercise occur inside one recording, is the way out.
Better features are not — the arousal-feature result suggests the ceiling here is
set by the data, not the encoder.

### Reproducing both rows

The debiased configuration is the default. To reproduce the leaky v1 numbers as
an ablation:

```yaml
signal: { scaling: session, physio_channels: [bvp, eda], aux_features: false }
label:  { weight_baseline: 0.3 }
loss:   { w_ranking: 0.0, w_adversarial: 0.0 }
train:  { baseline_fraction: 0.0 }
model:  { aux_projection: false }
```

The last three lines alone reproduce debiasing round 1, which is the row above
the default in the table.

Two further switches exist for screened-but-rejected variants, both reported in
`docs/MIGRATION.md` section 10.4: `train.adversary_ramp` (a DANN schedule on the
reversal strength) and `physics.baseline_selection: quietest` (a motion-selected
reference span, which cuts leakage in the *inputs* and raises it in the trained
model).

---

## What is novel here

**A physics prior with memory.** Metabolic strain outlives the motion that caused
it. A physics-informed penalty keyed to instantaneous acceleration sees a still,
highly aroused person and concludes "stress" — inverting the model's behaviour on
precisely the case it exists to handle. The prior here is driven by a causal,
exponentially-decaying **work debt** (`tau = 180 s`) standing in for the oxygen
debt still being repaid:

```
d[k] = max( m[k],  a·d[k-1] + (1-a)·m[k] ),   a = exp(-hop / tau)
```

Two bounded, **label-free** residuals follow, both computable at inference time:

```
cap   = mean( relu( rpsi - (1 - work_debt) )² )       mechanical work bounds
                                                       the psychological share
floor = mean( relu( arousal·(1 - work_debt) - rpsi )² ) unexplained arousal must
                                                       be attributed to stress
```

The `(1 - work_debt)` gate on the floor term is what keeps the model from
labelling a recovering athlete as stressed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/work-debt-dark.png">
  <img src="docs/figures/work-debt.png" alt="Motion energy and work debt across one anaerobic session. When motion collapses after the sprints, work debt decays slowly, leaving a large shaded gap between the two traces." width="100%">
</picture>

*Measured on a real anaerobic session. Around minute 18 the participant stops
moving and motion energy collapses; the work debt decays over minutes instead.
The shaded gap is strain the accelerometer can no longer see — and is exactly
where an instantaneous-motion prior would start calling recovery "stress".*

**Contrastive alignment that knows when to stay quiet.** Physiology is
predictable from movement only while movement is what drives physiology. During a
cognitive stressor there is no mechanical signal to align to, so only windows
above a motion threshold act as contrastive anchors — the term switches itself
off on exactly the windows where it would otherwise teach the encoders to agree
about noise.

**Supervision weighted by label provenance.** Some targets come from the dataset
notebook's own protocol annotations, some from noisy 0–10 self-reports, and some
windows have no defensible label at all. Weights encode that; zero-weight windows
still contribute to the label-free terms.

---

## Install

```bash
git clone https://github.com/<you>/rpsi-net
cd rpsi-net
pip install -e '.[baselines,dev]'
```

Download and extract the release from
[PhysioNet](https://physionet.org/content/wearable-device-dataset/1.0.1/)
(registration required). Point `--raw-root` at either the release root or the
`Wearable_Dataset/` directory inside it.

## Use

```bash
# window the release into shards + manifest
rpsi preprocess --raw-root data/raw --cache-root data/processed

# check the protocol segmentation of a single session before trusting labels
rpsi inspect data/raw/Wearable_Dataset/ANAEROBIC/f01

# reference models: movement-only rule, and gradient-boosted trees on
# hand-crafted window features
rpsi baseline --cache-root data/processed --output-root runs/default --gbdt

# subject-wise cross-validated training
rpsi train --cache-root data/processed --output-root runs/default

rpsi evaluate --output-root runs/default
```

```python
import torch
from rpsi import MultimodalContrastivePINN

model = MultimodalContrastivePINN(latent_dim=64)
z_p, z_k, rpsi = model(physio, acc)          # (B,2,1920), (B,3,1920)
rpsi = model.predict(physio, acc)            # (B,) in [0, 1]
```

---

## How it works

The architecture diagram is at the top of this page. The pipeline around it:

| stage | what happens |
|---|---|
| **Read** | Two-line E4 preamble; ACC converted from 1/64 g to g |
| **Condition** | BVP band-passed 0.5–8 Hz, EDA low-passed, all resampled to 32 Hz; scaling is session-level so amplitude survives |
| **Window** | 60 s windows, 15 s hop |
| **Segment** | `tags.csv` → protocol blocks (see `docs/LABELS.md`) |
| **Label** | RPSI target + confidence weight per window |
| **Observe** | `motion_energy`, `work_debt`, `arousal` — label-free, in [0, 1] |
| **Train** | weighted Huber + masked InfoNCE + two physics residuals |
| **Evaluate** | subject-wise folds; headline metric on low-motion windows |

### What it looks like on a held-out participant

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/timeline-dark.png">
  <img src="docs/figures/timeline.png" alt="Predicted and target RPSI across a stress session and an anaerobic session from the same held-out participant. In the stress session the prediction rises during each shaded cognitive task; in the anaerobic session it stays near 0.15 throughout, including the recovery periods between sprints." width="100%">
</picture>

*Both sessions belong to the same held-out participant, so the difference between
the panels cannot be explained by physiology differing between two people. The
gap between the panels is large and reliable — but see the validity section: most
of it is recording-level, not momentary.*

***Do not generalise from this panel.** Across all 36 participants,
task-versus-rest discrimination inside stress sessions is 0.638 — well short of
the 0.879 the labels allow. This recording was chosen because it has the most
windows, not because it is representative.*

### Encoders

Three interchangeable bodies are available through `model.encoder`, and the
comparison between them is in `docs/ARCHITECTURES.md`. Everything outside the
body — pooling, projections, heads, loss, sampler, folds, seed — is held fixed,
so the difference is attributable to the architecture.

| encoder | params | receptive field | s/epoch | pooled LM | leakage | within-session |
|---|---|---|---|---|---|---|
| `dilated` (default) | 157k | 3.5 s | 170 | 0.815 ± 0.047 | 0.732 ± 0.115 | 0.638 ± 0.041 |
| `resnet` | 174k | 13.0 s | **59** | 0.797 ± 0.074 | 0.698 ± 0.101 | 0.644 ± 0.057 |
| `tcn` | 200k | 60.0 s, causal | 227 | 0.809 ± 0.076 | 0.698 ± 0.115 | 0.628 ± 0.072 |

**All three are indistinguishable**: every pairwise difference in those three
columns is smaller than one fold standard deviation. The ResNet-1D matches the
default while training **2.9× faster**. The TCN sees the entire window — 17×
the default body's field — and is a fraction of a standard deviation *behind* it
on within-session discrimination, with the worst MAE of the three (0.221).

Three architectures spanning an order of magnitude of temporal context, at
matched parameter count, landing in the same place is about as direct a
demonstration as this repository can offer that the ceiling is in the dataset
design, not the encoder.

The TCN is the only causal body, so it is the only one that could score a stream
in real time rather than a completed 60 s window. It is also, at matched
parameter count, **4× more expensive than the default and 18× more expensive
than the ResNet** in its canonical form, because it never downsamples: all
sixteen of its convolutions run at the full 1920 samples. That is 31 hours for a
five-fold run here, so the arm reported in `docs/ARCHITECTURES.md` adds a
stride-4 causal stem — a deviation documented there, which preserves both
causality and full-window context. The common claim that a TCN is the fast choice is
a comparison against recurrent networks, and it does not survive contact with an
input this long.

The default body uses dilated residual 1-D convolutions with attention pooling
that returns a learned weighted mean *and* standard deviation. Global average pooling — which the
original prototype used — collapses each channel to one number, discarding the
heart-rate variability that most cleanly separates arousal from metabolic load.
`pooling: avg` restores the original for ablation.

---

## Repository layout

```
src/rpsi/
  config.py            typed, strict YAML configuration
  losses.py            supervised + contrastive + physics residuals
  metrics.py           regression, AUROC, low-motion AUROC
  train.py             subject-wise cross-validation
  baselines.py         motion-only rule and gradient-boosted trees
  cli.py               rpsi preprocess | train | evaluate | baseline | inspect
  data/
    empatica.py        raw E4 readers
    protocol.py        tags.csv → protocol blocks
    labels.py          RPSI target construction
    signals.py         filtering + the physical observables
    preprocess.py      windowing to disk
    dataset.py         torch Dataset, subject-wise folds
  models/
    encoder.py         SignalEncoder1D
    mcpinn.py          MultimodalContrastivePINN
docs/
  LABELS.md            how the target is derived, and its provenance
  MIGRATION.md         what changed from the original prototype, and why
  LEAKAGE.md           where the remaining leakage lives, and what to try next
  figures/             generated — never hand-edited
scripts/
  quickstart.sh        preprocess → baseline → train → evaluate
  report.py            results table, injected into this README
  leakage_probe.py     which input each remaining leak flows through
  compare_architectures.py  encoder comparison: accuracy, validity and cost
  make_figures.py      every figure below, light and dark
  make_architecture.py the architecture diagram
configs/default.yaml   every knob that can change a result
tests/                 82 tests, including the dataset's real edge cases
```

Figures and the results table are generated from a finished run, not written by
hand:

```bash
python scripts/report.py runs/default --inject
python scripts/make_figures.py --run runs/default --cache data/processed
python scripts/make_architecture.py
```

---

## Working with this dataset

Things that cost time, documented so they don't cost yours:

* **`tags.csv` has no legend.** The dataset's own `Wearable_Dataset.ipynb` shades
  the stress-task spans by tag index, and its loader *prepends the session start
  time* to the tag vector — so index 0 is the recording start, not the first
  button press. Those indices are transcribed in `docs/LABELS.md`. The exercise
  protocols are not annotated at all; segmentation there is derived from tag
  timing, which is more robust anyway.
* **Anaerobic sprints are detectable by duration.** Inter-tag intervals under
  90 s are the maximal sprints — 3 in protocol V1, 4 in V2. Verified across all
  32 anaerobic sessions.
* **Recordings do not start when the protocol does.** The pre-first-tag span
  averages *higher* motion energy (0.68–0.80) than early-stage cycling, because
  it contains instrumentation and mounting the ergometer. Treating it as
  "baseline rest" poisons the labels.
* **Stationary cycling barely moves the wrist.** Early aerobic stages measure
  ~0.16–0.20 motion energy, *below* the pre-protocol handling period. Motion is a
  weaker cue than it sounds.
* **`AEROBIC/f07` has out-of-order button presses**, producing a negative-length
  block if tags are not sorted.
* **`data_constraints.txt` matters.** `STRESS/f07` was recorded with the
  protective dock still fitted (PPG invalid); `STRESS/S02` has duplicated
  samples. Both excluded by default.
* **Split recordings** (`S11_a`/`S11_b`, `S16_a`/`S16_b`, `f14_a`/`f14_b`) are
  one participant each and are collapsed for cross-validation, or they leak.

---

## Limitations

* **The headline metric is confounded with recording identity.** Even after
  adversarial debiasing the model separates the two conditions during
  pre-protocol baseline at 0.732, when nothing has happened yet, and reaches only
  0.638 on within-session task-vs-rest. Treat it as a recording-level condition
  classifier, not a momentary stress detector, until it is validated on data
  where both states occur within one recording.
* **The debiased model no longer beats the motion-only rule on the pooled
  metric** (0.815 against 0.852). That is honest rather than alarming — the rule
  cannot exploit session identity and the debiased model largely cannot either —
  but it means the pooled number should not be quoted as a headline at all.
* The network's predictions are compressed toward the middle of the range. It
  ranks windows well and scores them conservatively (MAE 0.186, against 0.089
  for gradient-boosted trees). If you need calibrated absolute
  values rather than a ranking, that gap is unresolved.
* Results come from a single 5-fold run at one seed, trained for 10 epochs on
  CPU. Seed-to-seed variance is unmeasured; a proper study would repeat across
  seeds and report the spread.
* RPSI targets are *constructed*, not measured. No ground-truth strain index
  exists for this dataset; `docs/LABELS.md` sets out the reasoning and its
  assumptions, and `label.strategy: session_type` provides a naive ablation.
* Self-reports are per protocol stage, not per window, so within-stage variation
  is unmodelled.
* Participants are healthy and aged 18–30. Nothing here is validated clinically.
* Stress was laboratory-induced. Ecological validity is untested.

## Citing the data

> Hongn, A., Bosch, F., Prado, L., & Bonomini, P. (2025). *Wearable Device
> Dataset from Induced Stress and Structured Exercise Sessions* (version 1.0.1).
> PhysioNet. https://doi.org/10.13026/he0v-tf17

Associated paper:

> Hongn, A., Bosch, F., Prado, L. E., Ferrández, J. M., & Bonomini, M. P. (2025).
> Wearable Physiological Signals under Acute Stress and Exercise Conditions.
> *Scientific Data*, 12(1). https://doi.org/10.1038/s41597-025-04845-9

Citation metadata for this repository is in `CITATION.cff` — GitHub renders a
"Cite this repository" button from it. Replace the placeholder author with your
own name before publishing.

## Contributing

See `CONTRIBUTING.md`. The short version: changes to the objective, the labels or
the physics priors need a test that would fail without them — this project exists
because a plausible-looking loss function was wrong in four places and nothing
crashed.

## License

MIT — see `LICENSE`. The dataset carries its own licence; see the PhysioNet page.
