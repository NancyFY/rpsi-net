"""Readers for the raw Empatica E4 export format.

Every signal CSV in the PhysioNet release has the same two-line preamble::

    row 0 : session start time, UTC, one column per channel
    row 1 : sampling rate in Hz, one column per channel
    row 2+: samples

``IBI.csv`` is the exception: it is an event list of
``(seconds since session start, inter-beat interval in seconds)`` pairs and has
no sampling-rate row. ``tags.csv`` is a bare list of UTC button-press times.

The E4 stores acceleration in 1/64 g units, EDA in microsiemens and TEMP in
degrees Celsius; BVP is dimensionless.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["SignalRecord", "Session", "read_signal", "read_ibi", "read_tags", "load_session"]

_TS_FORMAT = "%Y-%m-%d %H:%M:%S"

#: Files that carry the standard two-line preamble.
SAMPLED_FILES = {
    "BVP": "BVP.csv",
    "EDA": "EDA.csv",
    "TEMP": "TEMP.csv",
    "HR": "HR.csv",
    "ACC": "ACC.csv",
}


@dataclass
class SignalRecord:
    """A uniformly sampled signal plus the metadata needed to place it in time."""

    name: str
    values: np.ndarray  # (n_samples,) or (n_samples, n_axes)
    fs: float
    start: _dt.datetime

    @property
    def duration_s(self) -> float:
        return len(self.values) / self.fs if self.fs else 0.0

    def time_axis(self, origin: _dt.datetime | None = None) -> np.ndarray:
        """Sample times in seconds relative to ``origin`` (default: own start)."""
        offset = 0.0 if origin is None else (self.start - origin).total_seconds()
        return offset + np.arange(len(self.values), dtype=np.float64) / self.fs


@dataclass
class Session:
    """One participant's recording of one condition."""

    subject: str
    """Canonical subject id with any ``_a``/``_b`` split suffix removed."""
    session_id: str
    """Folder name as it appears on disk, e.g. ``S11_a``."""
    condition: str
    """``STRESS``, ``AEROBIC`` or ``ANAEROBIC``."""
    protocol_version: str
    """``V1`` for ``Sxx`` participants, ``V2`` for ``fxx`` participants."""
    signals: dict[str, SignalRecord]
    tags: np.ndarray
    """Button-press times in seconds relative to ``start``. Sorted and de-duplicated."""
    start: _dt.datetime
    ibi: np.ndarray | None = None
    """``(n_beats, 2)`` array of (time_s, interval_s), or ``None`` when unavailable."""
    path: Path | None = None

    @property
    def duration_s(self) -> float:
        return max((s.duration_s for s in self.signals.values()), default=0.0)


def _parse_ts(text: str) -> _dt.datetime:
    return _dt.datetime.strptime(str(text).strip(), _TS_FORMAT)


def read_signal(path: str | Path, name: str | None = None) -> SignalRecord:
    """Read one sampled E4 CSV (``BVP``/``EDA``/``TEMP``/``HR``/``ACC``)."""
    path = Path(path)
    name = name or path.stem
    frame = pd.read_csv(path, header=None)
    if len(frame) < 3:
        raise ValueError(f"{path}: fewer than three rows, cannot contain samples")

    start = _parse_ts(frame.iloc[0, 0])
    fs = float(frame.iloc[1, 0])
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"{path}: invalid sampling rate {fs!r}")

    values = frame.iloc[2:].to_numpy(dtype=np.float64)
    if values.shape[1] == 1:
        values = values[:, 0]
    return SignalRecord(name=name, values=values, fs=fs, start=start)


def read_ibi(path: str | Path) -> np.ndarray | None:
    """Read ``IBI.csv``.

    Returns ``None`` when the file is empty, which happens for at least one
    session in the release (``ANAEROBIC/S01``, per ``data_constraints.txt``).
    """
    path = Path(path)
    try:
        frame = pd.read_csv(path, header=None, skiprows=1)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return None
    if frame.empty or frame.shape[1] < 2:
        return None
    return frame.iloc[:, :2].to_numpy(dtype=np.float64)


def read_tags(path: str | Path, origin: _dt.datetime) -> np.ndarray:
    """Read ``tags.csv`` as seconds relative to ``origin``.

    Times are sorted and de-duplicated. Sorting is not cosmetic: at least one
    session in the release (``AEROBIC/f07``) contains button presses recorded
    out of chronological order, which would otherwise yield a negative-length
    protocol block.
    """
    path = Path(path)
    if not path.exists():
        return np.zeros(0, dtype=np.float64)
    try:
        frame = pd.read_csv(path, header=None)
    except pd.errors.EmptyDataError:
        return np.zeros(0, dtype=np.float64)
    if frame.empty:
        return np.zeros(0, dtype=np.float64)

    seconds = np.array(
        [(_parse_ts(v) - origin).total_seconds() for v in frame.iloc[:, 0]],
        dtype=np.float64,
    )
    return np.unique(np.sort(seconds))


def canonical_subject(session_id: str) -> str:
    """``S11_a`` -> ``S11``. Split recordings belong to one participant.

    Collapsing them matters for subject-wise cross-validation: leaving
    ``S11_a`` in train and ``S11_b`` in test would leak.
    """
    stem = session_id.strip()
    for suffix in ("_a", "_b"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def protocol_version(subject: str) -> str:
    """``Sxx`` participants ran protocol version 1, ``fxx`` participants version 2."""
    return "V1" if subject.upper().startswith("S") else "V2"


def load_session(folder: str | Path, condition: str) -> Session:
    """Load every available signal for one participant folder.

    Missing optional signals are skipped rather than raising, so that sessions
    with partial exports still contribute windows.
    """
    folder = Path(folder)
    session_id = folder.name
    subject = canonical_subject(session_id)

    signals: dict[str, SignalRecord] = {}
    for name, filename in SAMPLED_FILES.items():
        fp = folder / filename
        if not fp.exists():
            continue
        try:
            signals[name] = read_signal(fp, name=name)
        except (ValueError, pd.errors.EmptyDataError, pd.errors.ParserError):
            continue

    if not signals:
        raise FileNotFoundError(f"{folder}: no readable E4 signal files")

    # All streams in a session share a start time; EDA is used as the reference
    # because it is present and valid even for the session whose PPG sensor was
    # obstructed (f07).
    reference = signals.get("EDA") or next(iter(signals.values()))
    start = reference.start

    return Session(
        subject=subject,
        session_id=session_id,
        condition=condition.upper(),
        protocol_version=protocol_version(subject),
        signals=signals,
        tags=read_tags(folder / "tags.csv", start),
        start=start,
        ibi=read_ibi(folder / "IBI.csv"),
        path=folder,
    )


def discover_sessions(root: str | Path) -> list[tuple[str, Path]]:
    """Find every ``(condition, folder)`` pair under a dataset root.

    Accepts either the release root (which contains ``Wearable_Dataset/``) or
    the ``Wearable_Dataset`` directory itself.
    """
    root = Path(root)
    if (root / "Wearable_Dataset").is_dir():
        root = root / "Wearable_Dataset"

    found: list[tuple[str, Path]] = []
    for condition in ("STRESS", "AEROBIC", "ANAEROBIC"):
        cdir = root / condition
        if not cdir.is_dir():
            continue
        for sub in sorted(p for p in cdir.iterdir() if p.is_dir()):
            found.append((condition, sub))
    return found
