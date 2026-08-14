"""End-to-end test over a synthetic release with the real directory layout.

Builds a miniature dataset on disk in exactly the format PhysioNet ships --
two-line preambles, 1/64 g accelerometer counts, UTC tag files, self-report
CSVs -- then runs preprocess, fold construction and training through it.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from rpsi.config import Config
from rpsi.data.dataset import subject_folds
from rpsi.data.empatica import discover_sessions, load_session
from rpsi.data.preprocess import preprocess_dataset

START = dt.datetime(2013, 6, 12, 16, 18, 58)
FS = {"BVP": 64.0, "EDA": 4.0, "TEMP": 4.0, "HR": 1.0, "ACC": 32.0}


def _write_signal(path, values, fs, start=START, n_cols=1):
    with open(path, "w") as fh:
        fh.write(",".join([start.strftime("%Y-%m-%d %H:%M:%S")] * n_cols) + "\n")
        fh.write(",".join([f"{fs:.1f}"] * n_cols) + "\n")
        for row in np.atleast_1d(values) if n_cols == 1 else values:
            fh.write(
                (f"{float(row):.6f}" if n_cols == 1 else ",".join(f"{float(v):.6f}" for v in row))
                + "\n"
            )


def _make_session(folder, duration_s, tag_offsets, moving: bool, seed: int):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    for name, fs in FS.items():
        n = int(duration_s * fs)
        if name == "ACC":
            amplitude = 40.0 if moving else 0.5
            acc = rng.normal(0, amplitude, (n, 3))
            acc[:, 2] += 64.0  # gravity, in 1/64 g counts
            _write_signal(folder / "ACC.csv", acc, fs, n_cols=3)
        elif name == "BVP":
            t = np.arange(n) / fs
            rate = 2.2 if moving else 1.2
            _write_signal(
                folder / "BVP.csv", 40 * np.sin(2 * np.pi * rate * t) + rng.normal(0, 3, n), fs
            )
        elif name == "EDA":
            base = 4.0 if moving else 1.5
            _write_signal(folder / "EDA.csv", base + rng.normal(0, 0.1, n).cumsum() * 0.01, fs)
        elif name == "TEMP":
            _write_signal(folder / "TEMP.csv", 31 + rng.normal(0, 0.05, n), fs)
        else:
            hr = (150 if moving else 75) + rng.normal(0, 4, n)
            _write_signal(folder / "HR.csv", hr, fs, start=START + dt.timedelta(seconds=10))

    with open(folder / "IBI.csv", "w") as fh:
        fh.write(f"{START:%Y-%m-%d %H:%M:%S},{START:%Y-%m-%d %H:%M:%S}\n")
        for t in np.arange(10, duration_s, 0.9):
            fh.write(f"{t:.6f},0.900000\n")

    with open(folder / "tags.csv", "w") as fh:
        for offset in tag_offsets:
            fh.write(
                (START + dt.timedelta(seconds=float(offset))).strftime("%Y-%m-%d %H:%M:%S") + "\n"
            )


@pytest.fixture(scope="module")
def mini_release(tmp_path_factory):
    root = tmp_path_factory.mktemp("release")
    base = root / "Wearable_Dataset"

    for i in range(1, 5):
        sid = f"f{i:02d}"
        _make_session(
            base / "STRESS" / sid,
            900,
            np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]) * 90,
            moving=False,
            seed=i,
        )
        _make_session(
            base / "ANAEROBIC" / sid,
            900,
            np.cumsum([100, 196, 37, 210, 36, 202, 28, 188, 31, 196, 146])[:11],
            moving=True,
            seed=100 + i,
        )
        _make_session(
            base / "AEROBIC" / sid,
            900,
            np.cumsum([100, 120, 120, 120, 200, 120, 60, 60]),
            moving=True,
            seed=200 + i,
        )

    pd.DataFrame(
        {
            "Baseline": [2, 3, 1, 4],
            "TMCT": [8, 7, 9, 6],
            "First Rest": [3, 2, 2, 3],
            "Real Opinion": [4, 4, 5, 4],
            "Opposite Opinion": [5, 5, 6, 5],
            "Second Rest": [2, 2, 1, 2],
            "Subtract": [6, 5, 7, 5],
        },
        index=[f"f{i:02d}" for i in range(1, 5)],
    ).to_csv(root / "Stress_Level_v2.csv")
    return root


def test_discovery_finds_every_session(mini_release):
    found = discover_sessions(mini_release)
    assert len(found) == 12
    assert {c for c, _ in found} == {"STRESS", "AEROBIC", "ANAEROBIC"}


def test_load_session_parses_preamble_and_units(mini_release):
    session = load_session(mini_release / "Wearable_Dataset" / "STRESS" / "f01", "STRESS")
    assert session.subject == "f01" and session.protocol_version == "V2"
    assert session.signals["ACC"].fs == 32.0 and session.signals["BVP"].fs == 64.0
    assert session.signals["ACC"].values.shape[1] == 3
    assert len(session.tags) == 9
    assert session.ibi is not None


@pytest.fixture(scope="module")
def processed(mini_release, tmp_path_factory):
    cfg = Config(
        raw_root=mini_release,
        cache_root=tmp_path_factory.mktemp("cache"),
        output_root=tmp_path_factory.mktemp("runs"),
    )
    manifest = preprocess_dataset(cfg)
    return cfg, manifest


def test_preprocess_produces_windows_for_every_condition(processed):
    _, manifest = processed
    assert not manifest.empty
    assert set(manifest["condition"].unique()) == {"STRESS", "AEROBIC", "ANAEROBIC"}
    assert manifest["subject"].nunique() == 4


def test_physics_features_are_bounded_and_ordered(processed):
    _, manifest = processed
    for col in ("motion", "work_debt", "arousal"):
        assert manifest[col].between(0, 1).all(), col
    moving = manifest[manifest["condition"] != "STRESS"]["motion"].mean()
    still = manifest[manifest["condition"] == "STRESS"]["motion"].mean()
    assert moving > still, "synthetic exercise sessions must show more motion"


def test_recovery_windows_exist_and_are_targeted_at_zero(processed):
    _, manifest = processed
    recovery = manifest[manifest["block_type"] == "exercise_recovery"]
    assert len(recovery) > 0
    assert (recovery["target"] == 0.0).all()


def test_work_debt_exceeds_motion_during_recovery(processed):
    """The whole point of the debt term: it stays high after motion drops."""
    _, manifest = processed
    recovery = manifest[manifest["block_type"] == "exercise_recovery"]
    assert (recovery["work_debt"] >= recovery["motion"] - 1e-6).all()


def test_folds_never_share_a_subject(processed):
    _, manifest = processed
    for train_idx, test_idx in subject_folds(manifest, n_folds=2, seed=0):
        train_subjects = set(manifest.iloc[train_idx]["subject"])
        test_subjects = set(manifest.iloc[test_idx]["subject"])
        assert train_subjects and test_subjects
        assert not (train_subjects & test_subjects)


def test_training_runs_and_writes_artifacts(processed):
    cfg, manifest = processed
    cfg.train.epochs = 2
    cfg.train.batch_size = 8
    cfg.train.n_folds = 2
    cfg.train.early_stopping_patience = 5
    cfg.model.latent_dim = 8
    cfg.model.channels = (8, 16)
    cfg.model.kernel_sizes = (5, 3)
    cfg.model.dilations = (1, 2)

    from rpsi.train import run_cv

    summary = run_cv(cfg)
    assert len(summary["folds"]) == 2
    assert np.isfinite(summary["aggregate"]["mae"]["mean"])
    assert (cfg.output_root / "summary.json").exists()
    assert (cfg.output_root / "fold_0" / "model.pt").exists()


def test_config_roundtrip_and_strictness(tmp_path):
    cfg = Config()
    path = tmp_path / "c.yaml"
    cfg.save(path)
    assert Config.from_yaml(path).to_dict() == cfg.to_dict()

    with pytest.raises(ValueError, match="unknown option"):
        Config.from_dict({"trian": {}})


def test_pre_protocol_flag_precedes_every_protocol_block(processed):
    """``pre_protocol`` must cover the baseline block and nothing later.

    It is the region the adversary is allowed to act on under
    ``loss.adversary_scope: pre_protocol``, so a leak of protocol windows into
    it would have the encoder scrubbing exactly the signal it is meant to keep.
    """
    _, manifest = processed
    assert "pre_protocol" in manifest.columns
    pre = manifest[manifest["pre_protocol"]]
    assert len(pre) > 0
    assert set(pre["block_type"].unique()) <= {"baseline", "unknown"}
    for _, session in manifest.groupby(["condition", "session_id"]):
        protocol = session[~session["pre_protocol"]]
        if len(protocol) and len(session[session["pre_protocol"]]):
            assert session[session["pre_protocol"]]["t_start"].max() < protocol["t_start"].max()


def test_reference_span_is_chosen_per_session_and_is_recorded(processed):
    _, manifest = processed
    assert "reference_start_s" in manifest.columns
    per_session = manifest.groupby(["condition", "session_id"])["reference_start_s"].nunique()
    assert (per_session == 1).all(), "the reference span is a property of the session"
    assert manifest["reference_start_s"].ge(0).all()
