# Contributing

## Setup

```bash
pip install -e '.[baselines,dev]'
pytest tests -q          # 82 tests, no dataset required
ruff check src tests scripts
ruff format --check src tests scripts
```

The test suite builds a synthetic release in the exact on-disk format PhysioNet
ships — two-line preambles, 1/64 g accelerometer counts, UTC tag files — so the
whole pipeline is exercised without credentials or a download.

## The one rule that matters here

**Changes to the objective, the labels, or the physics priors need a test that
would fail without them.**

This repository grew out of a prototype whose loss function looked reasonable and
was quietly wrong in several ways: it aligned physiology to movement on windows
where nobody was moving, and its "physics" penalty read the labels. Neither
produced an error or an obviously bad loss curve. The tests in
`tests/test_losses_and_model.py` exist so those specific failures cannot come
back, and each one names the failure it pins:

```python
def test_physics_floor_is_suppressed_during_recovery(batch):
    """A still, highly aroused participant recovering from a sprint must not be
    pushed towards a high RPSI."""
```

Write yours the same way. If you cannot express the change as a property that
distinguishes right from wrong behaviour, that is worth knowing before the
change lands.

## Where things live

| You want to change… | Look in | Also update |
|---|---|---|
| How a protocol block is identified | `data/protocol.py` | `docs/LABELS.md` |
| How the RPSI target is derived | `data/labels.py` | `docs/LABELS.md` |
| Filtering, windowing, physics observables | `data/signals.py` | `configs/default.yaml` |
| The training objective | `losses.py` | `docs/MIGRATION.md` |
| Encoder or head | `models/` | — |
| Metrics | `metrics.py` | `README.md` |

Every knob that can change a result belongs in `config.py`, not as a literal in
the code. Config loading is deliberately strict — an unrecognised key raises
rather than being ignored, because a silently-dropped typo in a config is a
reproducibility bug.

## Claims and numbers

Numbers in the README are generated, not typed:

```bash
rpsi train    --cache-root data/processed --output-root runs/default
rpsi baseline --cache-root data/processed --output-root runs/default --gbdt
python scripts/report.py runs/default --inject      # results table
python scripts/make_figures.py --run runs/default --cache data/processed
python scripts/make_architecture.py
```

If you update results, regenerate rather than editing the table by hand, and say
how many participants the run covered. The published numbers come from the full
36-participant cohort with subject-wise 5-fold cross-validation.

Report unflattering results plainly. An earlier 6-participant run had the tree
baseline beating the network, and that was published as such; the full-cohort run
reversed it. Had the subset result been quietly dropped, the reversal would have
looked like a finding rather than what it was — a sample-size effect.

## Working with the dataset

`docs/LABELS.md` documents the real defects in the release — out-of-order button
presses, split recordings, an empty tag file, an obstructed sensor. If you hit a
new one, add it there and add a test case for it rather than special-casing it
inline.
