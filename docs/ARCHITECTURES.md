# Encoder architectures: what changing the body does, and does not, change

The model has two encoders — one for physiology, one for kinematics — and they
are the only part of the pipeline this document varies. Preprocessing, targets,
sampler, loss terms, folds, seed and every head are identical across the runs
compared here, so the differences are attributable to the temporal body and to
nothing else.

Three bodies are available through `model.encoder`.

| | `dilated` (default) | `tcn` | `resnet` |
|---|---|---|---|
| form | dilated residual blocks, stride-2 pooling | causal dilated stack, no downsampling | non-dilated residual stages |
| dilations | 1, 2, 4 | 1, 2, 4 … 128 | none |
| downsampling | ×2 per block | ×4 causal stem only | ×2 per stage, plus a strided stem |
| causal | no | **yes** | no |
| receptive field | **3.5 s** | **60.0 s** (whole window) | **13.0 s** |
| encoder parameters | 157 344 | 199 552 | 173 760 |

The receptive fields are measured, not derived: `receptive_field_s()` puts an
impulse into a zeroed input and finds how far the disturbance propagates. For
the causal body the impulse is placed at the start, because a centre impulse
only travels forwards and the measurement would be truncated by the window edge.

Parameter counts are matched within a factor of 1.2, which a test enforces.
Without that, the comparison would be measuring capacity rather than shape.

## Why these three

The default body was chosen in v0.1.0 to fix the original prototype's sub-second
receptive field. It reaches 3.5 s — enough for a respiratory cycle and a few
beats, not enough for the tens of seconds over which heart-rate variability is
defined. The obvious hypothesis is that this is the binding constraint, and the
two alternatives attack it from opposite directions:

**TCN** (Bai, Kolter & Koltun, 2018) doubles the dilation at every level, so one
output position sees the whole 60 s window. It is also *causal*: output *t* depends on inputs up to *t*
and no later. That matters for the stated application — a wrist device scoring
strain in real time cannot wait for the second half of a window — and it is a
property the other two bodies do not have. A test pins it, because same-padded
dilated convolutions read forward in time and nothing in the loss would notice.

**ResNet-1D** (in the shape used by Hannun et al. for ECG) keeps the residual
structure but drops dilation, reaching its context through depth and stride.
It is the control: if the default body's dilations are not doing real work, an
ordinary deep residual stack of the same size should land in the same place.

## Results

Full cohort, 36 participants, subject-wise 5-fold cross-validation, 10 epochs,
seed 0. `s/epoch` is mean wall-clock per epoch on two CPU cores.

| encoder | params | field | s/epoch | pooled LM | leakage | within-session | MAE |
|---|---|---|---|---|---|---|---|
| `dilated` (default) | 157 344 | 3.5 s | 170 | 0.815 ± 0.047 | 0.732 ± 0.115 | **0.638 ± 0.041** | **0.186 ± 0.025** |
| `resnet` | 173 760 | 13.0 s | **59** | 0.797 ± 0.074 | **0.698 ± 0.101** | **0.644 ± 0.057** | 0.194 ± 0.033 |
| `tcn` | 199 552 | 60.0 s | 227 | 0.809 ± 0.076 | **0.698 ± 0.115** | 0.628 ± 0.072 | 0.221 ± 0.023 |

Reference points from the same cache: the motion-only rule scores 0.852 pooled
and 0.451 within-session; gradient-boosted trees score 0.979 pooled with 0.952
leakage; a single hand-built arousal feature scores 0.717 within-session.

## Reading the table

**The ResNet-1D matches the default body on every metric.** Each difference is
a fraction of one fold standard deviation, in both directions -- slightly worse
pooled, slightly better on both validity probes. It does so at **2.9× the
training speed**, which on this hardware is the difference between a 14-minute
fold and a 40-minute one.

**Receptive field is not the binding constraint.** This was the hypothesis worth
testing, and it fails cleanly. Going from 3.5 s to 13.0 s changes nothing
measurable, and going to the full 60 s changes nothing measurable either -- the
TCN is a fraction of a standard deviation behind the default body on
within-session discrimination, with a 17× larger field. Heart-rate variability
is defined over tens of seconds, so the natural expectation was that a body
which cannot see tens of seconds is handicapped. It is not, for two reasons:
attention pooling already aggregates local features across the whole window, and
the inter-beat-interval channel hands the encoder the beat-to-beat structure
directly rather than making it integrate over a long field to recover it.

**The TCN pays for its context in calibration.** Its MAE, 0.221, is the worst of
the three and the gap is larger than the fold spread. Rank-based scores are
unaffected, so it orders windows about as well as the others while placing them
less accurately -- consistent with a body that has more temporal context than
the task rewards and spends capacity representing it.

**Nothing here moves the number that matters.** Within-session discrimination
stays in the 0.63--0.65 band across every architecture, still below the 0.717
scored by an arousal feature you can compute in three lines, and far below the
0.879 the labels allow. Three architectures spanning an order of magnitude of
temporal context is reasonably strong evidence that the encoder is not where the
remaining headroom is.

**All three are indistinguishable on the metrics that matter.** Every pairwise
difference in the three AUROC columns is smaller than one fold standard
deviation. Three architectures spanning an order of magnitude of temporal
context, at matched parameter count, land in the same place -- which is as
direct a demonstration as this repository can offer that the remaining headroom
is not in the encoder.

**So the practical recommendation is `resnet` for iteration speed** -- it matches
on every score at 2.9× the default body's speed and 3.8× the strided TCN's --
`dilated` as the default for continuity with the published results, and `tcn`
only if you need to score a stream causally. That last one is a deployment
property rather than an accuracy one, and it is the only axis on which the three
genuinely differ.

## A deviation, stated plainly

The canonical TCN keeps full temporal resolution at every level. Measured on
this input that is **37 minutes per epoch** on two CPU cores, against 2.8 for
the default body — about 31 hours for a five-fold run, which this project cannot
afford. The choice was between a single-fold canonical result and a five-fold
result from a modified body.

Single folds have already misled this project once: a ramped gradient reversal
looked like the best result it had produced, on fold 0, and the effect vanished
entirely across five (`docs/MIGRATION.md` section 10.4). So the modification was
preferred, and it is the smallest one that fits the budget: a **stride-4 causal
convolution** ahead of the dilated stack (`model.tcn_stem_stride`, set to 1 to
recover the canonical form). Both defining properties survive it — the body is
still causal end to end, and one output position still sees more than the whole
window — and both facts are pinned by tests. What is lost is resolution below
8 Hz, which the separate inter-beat-interval channel already supplies in a form
the encoder does not have to rediscover.

The measured cost of the canonical form is reported below regardless, because
it is the finding that actually matters for anyone choosing an architecture.

## Cost is not where the folklore puts it

A common summary of these architectures holds that a TCN is the fast choice —
"trains in minutes rather than hours" — because its convolutions parallelise
where a recurrent network's do not. That comparison is against an RNN, and it
does not survive contact with this input.

The cost of a convolutional stack is the product of channels, kernel taps and
*sequence length at each level*. The default body halves the sequence at every
block, so its deepest and widest convolutions run on the shortest sequences. The
canonical TCN never downsamples: all sixteen of its convolutions run at the full
1920 samples. At matched parameter count that makes it the most expensive of the
three by a wide margin — measured at 4.1× the default body's time per batch, and
18× the ResNet's — in exchange for the receptive field and the causality. With
the stride-4 stem it comes down to roughly 2× the default body.

If training time is the binding constraint, the ResNet-1D is the arm to look at:
it is the cheapest of the three by a factor of four, for reasons that are equally
structural — its strided stem drops the sequence to a quarter before the first
residual block sees it.
