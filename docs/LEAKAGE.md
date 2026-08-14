# Where the remaining leakage lives, and what to try next

`pre_protocol_auroc` asks whether the two conditions can still be told apart on
windows recorded *before either protocol begins*, when both groups are people
sitting quietly waiting. Its ideal value is 0.5. After two rounds of debiasing
the trained model sits at **0.732 ± 0.115**.

This note records where that remaining signal comes from, measured rather than
guessed, and what is worth trying next. Nothing here has been implemented.

## What the inputs leak

Scored on the 1150 pre-protocol baseline windows from all 36 participants, with
subject-wise 5-fold logistic read-outs so the probe cannot memorise individuals:

| probe | leakage |
|---|---|
| trained model (for reference) | 0.732 |
| all five aux features | 0.625 |
| aux minus `mean_rr` | 0.546 |
| HRV variability only (`sdnn`, `rmssd`, `pnn50`) | **0.512** |
| `mean_rr` alone (absolute heart-rate level) | 0.611 |
| `arousal` alone | 0.577 |
| physio channels as the encoder receives them | **0.790** |
| — per-channel **means** only (level) | 0.784 |
| — per-channel **standard deviations** only (dynamics) | 0.619 |

## The diagnosis

**Recording identity is carried by signal level, not by signal dynamics.** The
encoder's input leaks 0.790, of which 0.784 is available from per-channel means
alone. Removing level and keeping only variation drops the linear read-out to
0.619. The same pattern holds in the auxiliary vector: absolute heart-rate level
(`mean_rr`) is worth 0.611 by itself, and a variability-only vector is
essentially clean at 0.512.

Two things follow.

First, **the encoder input leaks more than the trained model does** (0.790
against 0.732), so the gradient-reversed adversary is removing something real.
It is not, however, removing much, and there is a great deal still available to
it.

Second, and less comfortably: **baseline-referenced scaling was supposed to have
handled exactly this.** Every channel is already centred on the recording's own
opening two minutes. It did not work, and the reason is visible elsewhere in
this project -- the reference period is contaminated. Recordings start when the
wristband is fitted, and in the exercise conditions the participant then walks to
the ergometer and mounts it. The residual level during the baseline block still
differs by condition, so centring on a moving reference leaves the artefact in
place. Selecting a quieter reference span was tried (`baseline_selection:
quietest`) and made the *input* cleaner while making the trained model worse;
see `MIGRATION.md` section 10.4.

## What to try, in order of expected value

**1. Remove level from the encoder path.** Subtract the per-window mean from
each physiology channel so the body sees only dynamics. The proxy above puts
this at 0.79 -> 0.62 on the input side. It is a small change and the cheapest
real test available.

*Cost:* the absolute amplitude that distinguishes a resting window from an
exercising one is discarded. That matters less than it sounds, because the
physics priors take their mechanical signal from the accelerometer, which this
change does not touch. The pooled low-motion metric would be expected to fall;
within-session discrimination is the number to watch.

**2. Drop `mean_rr`, or express it as a within-recording delta.** Measured at
0.625 -> 0.546 for the aux vector. Two lines in `preprocess.py`. Heart-rate
*level* is person- and session-specific; heart-rate *variability* is the marker
of acute cognitive load, and it is already present in the other three columns.

**3. Baseline-differenced embeddings.** Subtract the recording's own baseline
embedding from each window embedding before the regression head reads it.
Session-constant information then cancels by construction rather than by
adversarial pressure, which is a far stronger guarantee than a gradient reversal
provides. It is also realistic at deployment: a wrist device has its wearer's
resting data.

*Warning:* **this invalidates the probe.** If windows are differenced against
the baseline, then on baseline windows the head's input is approximately zero
for both conditions, and `pre_protocol_auroc` reads 0.5 by construction rather
than by learning. A different probe is needed before this is attempted --
held-out early-protocol windows, for instance. Do not skip this step; the
measurement would otherwise report success for a change that had merely hidden
the evidence.

**4. Replace the gradient reversal with something better behaved.** An HSIC or
MMD independence penalty between the representation and the condition label, or
a multi-class *recording*-identity adversary rather than a binary condition one.
Gradient reversal is unstable, and this project has already seen it behave that
way: a DANN schedule produced the best single-fold result the project ever
recorded and nothing at all across five folds (`MIGRATION.md` section 10.4).

## The ceiling this cannot cross

Every option above buys some of the distance between 0.73 and 0.5. None can
close it, and it is worth being explicit about why.

Condition and session are the same variable in this dataset. Stress and exercise
were recorded as separate sessions, so any cue constant within a recording is
sufficient to identify the condition, and any method that fully removes session
identity removes the label along with it. The remaining leak is not an artefact
of a particular feature or a particular loss term -- it is the experimental
design, showing through.

The fix that actually works is different data: a corpus where both states occur
inside a single recording. Failing that, cross-dataset validation would at least
establish that the representation transfers rather than memorising these 36
people. Both are larger undertakings than anything in the list above, and both
are more likely to move the number.

## Reproducing the table

`scripts/leakage_probe.py` covers the model and the standard input probes. The
level-versus-dynamics decomposition was computed ad hoc; the script below
reproduces it against any cache.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from rpsi.metrics import auroc

cache = "data/processed"
m = pd.read_csv(f"{cache}/manifest.csv")
m = m[m.block_type == "baseline"].reset_index(drop=True)
y = (m.condition.str.upper() == "STRESS").to_numpy()
g = m.subject.to_numpy()

aux = names = C = None
for shard, grp in m.groupby("shard"):
    d = np.load(f"{cache}/{shard}", allow_pickle=False)
    names = names or [str(x) for x in d["aux_names"]]
    idx, pos = grp["index"].to_numpy(), m.index.get_indexer(grp.index)
    a = d["aux"][idx]
    if aux is None:
        aux = np.zeros((len(m), a.shape[1]))
    aux[pos] = a
    p = d["physio"][idx]                       # (n_windows, channels, time)
    stats = np.concatenate([p.mean(-1), p.std(-1)], axis=1)
    if C is None:
        C = np.zeros((len(m), stats.shape[1]))
    C[pos] = stats

def probe(X):
    """Out-of-fold AUROC of a logistic read-out, holding out whole subjects."""
    X = np.nan_to_num(X.reshape(len(y), -1))
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        sc = StandardScaler().fit(X[tr])
        model = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        pred[te] = model.predict_proba(sc.transform(X[te]))[:, 1]
    return auroc(y, pred)

n = C.shape[1] // 2
print("channels, all      ", round(probe(C), 3))
print("channel means only ", round(probe(C[:, :n]), 3))
print("channel sds only   ", round(probe(C[:, n:]), 3))
```

## Provenance

Computed on the full 36-participant cache with baseline-referenced scaling and
the default channel set (`bvp`, `eda`, `ibi`), 1150 pre-protocol baseline
windows. The model figure of 0.732 is the five-fold mean from the run reported
in `README.md`.

These are *linear* read-outs. A nonlinear encoder may recover more than a
logistic regression can, so treat every number here as a lower bound on what is
available.
