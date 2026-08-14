# What changed from the original prototype, and why

This package grew out of a single-file prototype. The architecture it proposed
— two modality-specific 1-D encoders, a contrastive coupling between them, a
physics penalty and an RPSI regression head — is preserved. What changed is the
mathematics of the objective, several of which were quietly training the model
to do the wrong thing.

Each entry states the original behaviour, the failure it produced, and the fix.
The regression tests named in the last column fail if a change is reverted.

---

## 1. The contrastive term aligned physiology to movement on every window

**Original**

```python
similarity_matrix = torch.matmul(z_p, z_k.T) / self.temperature
labels_contrast = torch.arange(batch_size).to(z_p.device)
loss_contrast = F.cross_entropy(similarity_matrix, labels_contrast)
```

The comment above it read *"Pairs should align closely ONLY during structured
physical exercise"* — but nothing in the code implemented that restriction.

**Failure.** During a cognitive stressor the participant sits still. There is no
mechanical signal for the physiology to align to, so the objective pushed the
two encoders to agree about accelerometer noise. Since stress windows are where
the index has to be accurate, the term was actively harmful on exactly the
subset that matters.

**Fix.** Only windows whose measured motion energy exceeds a threshold act as
contrastive anchors; the term returns zero when a batch contains none.

*Test:* `test_contrastive_is_inactive_when_nobody_is_moving`

---

## 2. Every other window in the batch was treated as a negative

**Original.** The standard `arange` labels make column *j ≠ i* a negative for
anchor *i*.

**Failure.** Windows are emitted every 15 s with a 60 s length, so consecutive
windows share 75% of their samples. The loss was pushing apart pairs that are
near-identical by construction, injecting gradient noise proportional to how
many windows of one recording happened to land in a batch.

**Fix.** Windows from the same recording are masked out of the denominator.

Two iterations were needed here. Masking by *participant* was tried first and
found to be too aggressive: with a balanced sampler over a few dozen
participants, batches are routinely dominated by one person, and masking every
same-participant column emptied the denominator and silently drove the term to
zero. It is masked by *recording* instead — a participant's stress windows and
their cycling windows are a valid and highly informative contrast.

*Test:* `test_same_session_columns_are_excluded_from_negatives`

---

## 3. The physics penalty consulted the labels

**Original**

```python
motion_energy = torch.std(acc_raw, dim=2).sum(dim=1, keepdim=True)
pinn_penalty = torch.mean(rpsi_pred * motion_energy * (1.0 - labels))
```

**Failure.** Three separate problems.

* It multiplies by `(1.0 - labels)`, so it is not a physics prior at all — it is
  a second supervised term. A physics-informed residual has to be computable at
  inference time, when no label exists. This one could not be.
* `acc_raw` is in the E4's native 1/64 g counts. Window standard deviations
  summed over three axes reach the tens, so the penalty could exceed the
  supervised loss by two orders of magnitude and dominate the gradient. Its
  scale depended on the sensor's unit convention.
* It is one-sided in the wrong direction only. It penalises high RPSI during
  motion but says nothing about arousal in the absence of motion.

**Fix.** Two bounded, label-free residuals over quantities normalised to [0, 1]:

```
cap   = mean( relu( rpsi - (1 - work_debt) )^2 )
floor = mean( relu( arousal * (1 - work_debt) - rpsi )^2 )
```

*Tests:* `test_physics_cap_is_bounded_and_label_free`,
`test_physics_cap_penalises_high_rpsi_during_work`

---

## 4. The physics prior had no memory, so it was wrong during recovery

**Original.** The penalty used instantaneous motion only.

**Failure.** This is the most consequential error, because it inverts the
model's behaviour on the single most important case in the dataset. When a
participant stops pedalling after a Wingate sprint, motion drops to zero within
one window while heart rate, ventilation and skin conductance stay elevated for
minutes. An instantaneous-motion prior sees a still, highly aroused person and
concludes they must be psychologically stressed. Post-exercise recovery would be
scored as stress — the exact confusion the project exists to eliminate.

**Fix.** A causal exponentially-decaying *work debt*, `tau = 180 s`, standing in
for the metabolic cost still being repaid:

```
d[k] = max( m[k], a * d[k-1] + (1 - a) * m[k] ),   a = exp(-hop / tau)
```

Both residuals use `work_debt` rather than `motion`. The floor term is gated by
`(1 - work_debt)` so it stays silent until the debt has decayed.

*Tests:* `test_work_debt_decays_after_motion_stops`, `test_work_debt_is_causal`,
`test_physics_floor_is_suppressed_during_recovery`

---

## 5. Global average pooling discarded the discriminative information

**Original**

```python
nn.AdaptiveAvgPool1d(1)
```

**Failure.** Collapsing time to one mean per channel makes two windows with the
same average activation but different dynamics identical to the network. Heart
*rate variability* — the structure that most cleanly separates psychological
arousal from metabolic load — lives entirely in that discarded variation. The
two stride-2 convolutions also gave a receptive field of roughly 20 samples,
which at 32 Hz is under a second: too short to represent a respiratory cycle.

**Fix.** A dilated residual stack for a receptive field of several seconds, then
attention pooling returning a learned weighted mean *and* standard deviation.
`pooling="avg"` reproduces the original for ablation.

*Test:* `test_attention_pooling_distinguishes_signals_average_pooling_cannot`

---

## 6. Contrastive normalisation was applied to the features the head reads

**Original.** `z_p_norm`/`z_k_norm` were returned for the contrastive loss while
the head read the unnormalised `z_p`/`z_k` — correct, but with no projection
head, so a single representation had to serve both objectives.

**Failure.** L2 normalisation makes the contrastive objective blind to
magnitude. Absolute amplitude is precisely what separates a resting window from
an exercising one, so contrastive pressure applied directly to the shared
representation erodes information the regression head needs.

**Fix.** Separate two-layer projection heads for the contrastive term. The
regression head continues to read the unnormalised representations.

---

## 7. Unweighted MSE over targets of very unequal reliability

**Original.** `nn.MSELoss()` over all samples equally.

**Failure.** Targets in this dataset are not equally trustworthy. Some come from
the protocol structure, some from noisy 0–10 self-reports, and some windows have
no defensible label at all. Weighting them equally lets the least reliable
labels dominate, and squared error amplifies the disagreements.

**Fix.** Per-window weighted Huber loss, with weights encoding label provenance
and zero-weight windows excluded from the supervised term while still
contributing to the label-free terms.

*Test:* `test_zero_weight_windows_do_not_affect_the_supervised_term`

---

## 8. Corrections that came from running against the real release

These were not visible in the code — only by executing the pipeline on the
PhysioNet data.

**Motion scale.** The squash constant was initially 0.05 g, which saturated
every window to ~1.0 and flattened the physics priors into constants. Measured
per-window across-axis standard deviations are 0.06 g median at rest and
0.25–0.32 g during exercise, so the constant is now 0.25 g.

**Protocol edges are not rest.** The span before the first button press was
being labelled "baseline" and the span after the last one "recovery". In the
release these spans run to ten minutes or more and contain instrumentation,
walking to the ergometer, mounting, dismounting and removing the device.
Measured motion energy over them averages 0.68–0.80 — *higher* than the early
stages of cycling itself. Labelling them as rest was filling the recovery class
with handling artefacts. Both edges are now bounded to a configurable window
around the protocol, and the remainder is left unsupervised.

**Baseline self-reports were leaking across conditions.** `Stress_Level_v*.csv`
describes the stress session only, but the baseline label path looked a
subject's report up regardless of condition, attaching a stress-derived target
to windows recorded on an exercise bike. Exercise baselines are now
unsupervised.

**Sessions with missing streams.** Some folders contain only a subset of the
signals. The original stack filled gaps with zeros; a session with no
physiology at all then contributed windows that looked physiologically flat.
Such sessions are now skipped by default (`signal.require_physio`).

**Known-bad sessions.** `data_constraints.txt` documents that `STRESS/f07` was
recorded with the protective dock still fitted (PPG and temperature invalid) and
that `STRESS/S02` contains duplicated raw samples. Both are excluded by default.

---

## Retained deliberately

* The two-encoder architecture and the `(z_p, z_k, rpsi)` return signature —
  `MultimodalContrastivePINN` still unpacks as a three-tuple.
* `SignalEncoder1D(in_channels, latent_dim)` construction.
* `ContrastivePhysioLoss` as the single loss object.
* Sigmoid output bounding RPSI to [0, 1].
* The names `physio_encoder`, `kin_encoder` and `rpsi_head`.


---

## 9. Debiasing round: what the validity probes forced

Running the full 36-participant cohort produced a low-motion AUROC of 0.988. That
number was investigated rather than published, and the investigation changed the
pipeline again.

**The diagnosis.** The RPSI target is a property of the recording, so any
session-constant cue suffices. Three measurements established that this was what
the model had learned: 0.976 on pre-protocol baseline windows (before either
protocol begins), 0.998 at recording level, and 0.566 on within-session task
versus rest. A crude arousal feature — EDA phasic activity plus heart-rate
elevation against the session's own opening two minutes — scored 0.717 on that
last test, beating the network that had access to the raw signals.

**Four changes followed.**

* **Baseline-referenced scaling** (`signal.scaling: baseline`). Session-median
  centring is invariant to *which* recording this is but cannot express "elevated
  relative to this person's rest" — which is the quantity that separates a
  stressed minute from a calm one inside one session.
* **An inter-beat-interval channel.** Beats are detected on the band-passed BVP
  and turned into an instantaneous IBI trace. Previously the encoder would have
  had to learn beat detection from scratch to reach heart-rate variability, the
  canonical marker of acute cognitive load. `IBI.csv` from the release is not
  used: it is empty for at least one session and depends on a proprietary
  detector.
* **Per-window HRV and arousal at the head** (`signal.aux_features`). RMSSD,
  SDNN, pNN50 and the arousal proxy were already computed for the physics
  residuals and had never been shown to the model.
* **A within-recording ranking loss and a gradient-reversed adversary.** The
  ranking term compares only windows sharing a recording; the adversary is
  trained to identify the condition from baseline windows, and the reversal
  trains the encoder to make that impossible.

**Outcome, on all 36 participants.** Leakage fell from 0.976 to 0.688 and the
pooled metric fell with it, 0.988 to 0.813 — the expected signature if the
original number was largely shortcut. Within-session discrimination rose only
0.566 to 0.602.

**The honest reading.** The confound was real and is now largely removed; the
underlying task did not get much easier. No learned configuration exceeds 0.61 on
the unconfounded metric, and the three-line arousal feature still leads at 0.717.
The ceiling here looks like a property of the dataset design — conditions
recorded as separate sessions — rather than of the encoder.

*Tests:* `test_ranking_term_only_compares_windows_from_the_same_recording`,
`test_adversarial_term_acts_only_on_baseline_windows`,
`test_gradient_reversal_flips_the_encoder_gradient`,
`test_tachogram_recovers_a_known_heart_rate`,
`test_baseline_reference_centres_on_the_opening_period`

---

## 10. Second debiasing round: closing the paths the first one left open

Round one moved leakage from 0.976 to the 0.77 region without moving
within-session discrimination much. Round two asked where the rest of it flows
and closed the routes that could be closed. `scripts/leakage_probe.py` is the
instrument: it scores the model *and each individual input* on pre-protocol
baseline windows, so a route can be found before a model is trained on it.

Measured on the inputs themselves, that decomposition reads:

| path | pre-protocol AUROC |
|---|---|
| arousal proxy alone | 0.666 |
| HRV/arousal vector jointly (subject-wise logistic probe) | 0.625 |
| work debt | 0.542 |
| motion | 0.510 |

### 10.1 The adversary could not see half of the model's input

The head read `[joint, aux]`; the adversary read only `joint`. The five
HRV/arousal scalars were therefore an unpoliced path from recording identity to
the prediction, and the probe above priced it at 0.625.

Pointing the adversary at the head's input is necessary but not sufficient: a
gradient reversal applied to a *raw input* is a no-op, because a leaf tensor
with no parameters has nothing to update. The scalars now pass through a small
learned projection (`model.aux_projection`), which is what gives the reversal
something to act on.

*Tests:* `test_adversary_reads_every_input_the_head_reads`,
`test_adversarial_gradient_reaches_the_auxiliary_path`

### 10.2 The adversary saw eleven windows per step

Baseline windows are 8.7% of the corpus, so a batch of 128 carried about eleven
of them split across two conditions -- too few for a stable adversarial
gradient. `train.baseline_fraction` enriches them to a quarter of the batch.
The weights are assigned per (condition x is-baseline) cell rather than applied
in sequence, because baseline windows are not distributed evenly across the
conditions and a sequential boost would quietly undo the condition balance.

*Tests:* `test_sampler_enriches_baseline_windows_to_the_requested_share`,
`test_baseline_enrichment_does_not_unbalance_the_conditions`

### 10.3 The bug that pair exposed: the labels were leaking

Applied on their own, those two changes made leakage *worse*.

The cause was in the labels, not the model. Only the stress sessions have a
`Baseline` self-report, so `weight_baseline: 0.3` supervised every stress
baseline toward roughly 0.65 while leaving every exercise baseline unlabelled.
The objective was instructing the model to separate the conditions *before
either protocol had begun* -- the precise quantity `pre_protocol_auroc` exists
to detect. Enriching baseline windows in the batch amplified it.

Pre-protocol baselines are now unsupervised (`weight_baseline: 0.0`). They are
still used by the adversary, the contrastive term and the physics residuals, and
they still define the reference level for the relative features; they simply
carry no target of their own.

*Test:* `test_pre_protocol_baselines_are_unsupervised_by_default`

### 10.4 Three further levers, screened and rejected

Each was screened against the configuration from 10.3 and none was adopted.

* **A ramped gradient reversal** (`train.adversary_ramp`, the standard DANN
  schedule). On one fold it reached 0.692 on within-session discrimination, the
  best number this project has produced. Across five folds the gain vanished
  entirely and the leakage cost did not. It is the clearest illustration in this
  repository of why single-fold screening is not evidence.
* **A wider adversary scope** (`loss.adversary_scope: pre_protocol`), using all
  2761 windows before the first button press rather than the 1150 labelled
  baseline windows. Bought a little leakage, cost more discrimination.
* **A motion-selected reference span** (`physics.baseline_selection: quietest`).
  This one inverts, and the inversion is informative. A per-subject reference is
  only meaningful if measured at rest, and the opening two minutes of these
  recordings are not rest -- the band is fitted first and the exercise
  participants then walk to the ergometer. Choosing the quietest pre-protocol
  span instead cuts leakage *at the input*, with no model involved:

  | input | leading reference | quietest reference |
  |---|---|---|
  | arousal proxy | 0.666 | **0.555** |
  | HRV/arousal jointly | 0.625 | **0.550** |

  and yet the trained model leaks *more*. The reading that fits both
  observations: a clean rest reference makes the residual elevation left over
  from walking to the equipment more visible, not less, and the encoder reads the
  scaled channels directly rather than through the arousal proxy. The artefact
  was never in the reference alone.

### 10.5 What round two is actually worth

Round 1 and round 2 differ only in 10.1--10.3. Run on identical code, cache,
folds and seed:

| configuration (36 participants, 5 folds) | MAE | pooled LM | within-session | leakage |
|---|---|---|---|---|
| round 1 | 0.197 | 0.813 | 0.616 ± 0.086 | 0.769 ± 0.075 |
| **round 2 (default)** | 0.186 | 0.815 | **0.638 ± 0.041** | **0.732 ± 0.115** |

Both probes moved the right way and the pooled metric did not inflate, which is
the signature a debiasing change should have. But the movements are 0.037 and
0.022 against fold standard deviations of 0.08--0.12. **This is a hypothesis
supported by one seed, not a demonstrated effect.** The mechanism in 10.3 is
sound and the direction is consistent across every probe, which is why it is the
default; a fair test needs several seeds, and five folds at one seed is what
this repository can afford on CPU.

### 10.6 A note on reproducibility, learned the hard way

An earlier execution of this same round reported leakage 0.627 and within-session
0.627. Those artifacts were lost to an environment rollback, and the re-run
above -- same code, same seed -- lands at 0.732 and 0.638 instead. Training
itself is deterministic: an identical repeat of one fold reproduced its history
to four decimals at every epoch. So the discrepancy is a difference between two
code states, and the earlier one no longer exists to be inspected.

The numbers in this document and in the README are the ones whose run
directories exist. The lesson is recorded here rather than quietly fixed: a
result you cannot re-derive from artifacts on disk is not a result, and the
five-fold aggregate is the smallest unit worth quoting.
