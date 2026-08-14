"""Turn the raw PhysioNet release into windowed tensors on disk.

One ``.npz`` shard is written per session, holding

* ``physio``  ``(n_windows, n_physio_ch, window_len)``
* ``kinematic`` ``(n_windows, 3, window_len)`` -- accelerometer in g
* ``target``/``weight`` -- the RPSI supervision from :mod:`rpsi.data.labels`
* ``motion``/``work_debt``/``arousal`` -- the label-free physics observables
* per-window bookkeeping (start time, stage, block type)

plus a ``manifest.csv`` describing every window, which is what the training
code reads to build subject-wise folds.
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from . import signals as S
from .empatica import Session, discover_sessions, load_session
from .labels import SelfReports, assign_label, load_self_reports
from .protocol import BlockType, block_at, segment_session

log = logging.getLogger(__name__)

__all__ = ["preprocess_session", "preprocess_dataset"]


def _grid(session: Session, cfg: Config) -> tuple[dict[str, np.ndarray], float, int]:
    """Resample every available stream onto the common grid.

    Returns the channel dict, the grid rate, and the number of samples, which is
    set by the *shortest* stream so that all channels stay time-aligned.
    """
    fs = cfg.signal.target_fs
    out: dict[str, np.ndarray] = {}

    acc = session.signals.get("ACC")
    if acc is None:
        raise ValueError(f"{session.session_id}: ACC is required")
    acc_g = np.asarray(acc.values, dtype=np.float64) / cfg.signal.acc_counts_per_g
    acc_rs = S.resample_to(acc_g, acc.fs, fs)
    out["acc_x"], out["acc_y"], out["acc_z"] = acc_rs[:, 0], acc_rs[:, 1], acc_rs[:, 2]

    bvp = session.signals.get("BVP")
    if bvp is not None:
        filtered = S.bandpass(np.asarray(bvp.values, np.float64), bvp.fs, *cfg.signal.bvp_band)
        out["bvp"] = S.resample_to(filtered, bvp.fs, fs)
        # Beat-to-beat interval derived at the BVP's native rate, where the
        # systolic peaks are best resolved, then brought onto the common grid.
        out["ibi"] = S.resample_to(S.tachogram(filtered, bvp.fs), bvp.fs, fs)

    eda = session.signals.get("EDA")
    if eda is not None:
        raw = np.asarray(eda.values, dtype=np.float64)
        out["eda"] = S.resample_to(S.lowpass(raw, eda.fs, cfg.signal.eda_lowpass), eda.fs, fs)
        phasic = S.highpass(raw, eda.fs, cfg.signal.eda_phasic_highpass)
        out["eda_phasic"] = S.resample_to(phasic, eda.fs, fs)

    temp = session.signals.get("TEMP")
    if temp is not None:
        out["temp"] = S.resample_to(np.asarray(temp.values, np.float64), temp.fs, fs)

    hr = session.signals.get("HR")
    if hr is not None:
        # HR.csv starts ~10 s after the other streams because Empatica needs a
        # warm-up window to derive it; pad the front so index 0 is session t=0.
        hr_vals = np.asarray(hr.values, dtype=np.float64).ravel()
        lead = max(int(round((hr.start - session.start).total_seconds() * hr.fs)), 0)
        if lead:
            hr_vals = np.concatenate(
                [np.full(lead, hr_vals[0] if hr_vals.size else np.nan), hr_vals]
            )
        out["hr"] = S.resample_to(hr_vals, hr.fs, fs)

    n = min(len(v) for v in out.values())
    if n < cfg.window_length:
        raise ValueError(f"{session.session_id}: only {n} samples on the grid, need a full window")
    return {k: v[:n] for k, v in out.items()}, fs, n


def _baseline_stats(
    x: np.ndarray, fs: float, baseline_s: float, start_s: float = 0.0
) -> tuple[float, float]:
    """Median and IQR-derived scale of the session's reference span."""
    n = min(max(int(round(baseline_s * fs)), 1), len(x))
    a = int(np.clip(round(start_s * fs), 0, max(len(x) - n, 0)))
    head = np.asarray(x[a : a + n], dtype=np.float64)
    head = head[np.isfinite(head)]
    if head.size == 0:
        return 0.0, 1.0
    q75, q25 = np.percentile(head, [75, 25])
    return float(np.median(head)), float(max(q75 - q25, 1e-6))


def preprocess_session(
    session: Session,
    cfg: Config,
    reports: SelfReports,
) -> dict[str, np.ndarray] | None:
    """Window one session and attach targets, weights and physics observables."""
    grid, fs, n = _grid(session, cfg)
    win, hop = cfg.window_length, cfg.window_hop

    starts = np.arange(0, n - win + 1, hop, dtype=int)
    if starts.size == 0:
        return None

    blocks = segment_session(
        condition=session.condition,
        protocol_version=session.protocol_version,
        tags=session.tags,
        duration_s=n / fs,
        sprint_max_s=cfg.label.sprint_max_s,
        baseline_window_s=cfg.label.baseline_window_s,
        post_protocol_s=cfg.label.post_protocol_s,
    )

    # ---- physics observables ----------------------------------------------
    # Computed before the channel stacks because the reference span is chosen
    # by motion: a per-participant baseline is only meaningful if it is measured
    # while the participant is in fact still.
    acc_g = np.column_stack([grid[c] for c in cfg.signal.kinematic_channels])
    motion = S.motion_energy(
        acc_g, fs, cfg.window.length_s, cfg.window.hop_s, cfg.physics.motion_scale_g
    )[: len(starts)]
    if len(motion) < len(starts):  # pragma: no cover - guard against edge rounding
        motion = np.pad(motion, (0, len(starts) - len(motion)), mode="edge")
    debt = S.work_debt(motion, cfg.window.hop_s, cfg.physics.work_tau_s)

    # The protocol starts at the first button press, which closes the baseline
    # block. Everything before it is behaviourally the same in both conditions,
    # which is what makes it usable both as a reference span and as the region
    # the adversary is allowed to act on.
    baselines = [b for b in blocks if b.block_type is BlockType.BASELINE]
    protocol_start_s = float(baselines[0].end_s) if baselines else float(n / fs)

    if cfg.physics.baseline_selection == "quietest":
        ref_start_s = S.quiet_reference_start(
            motion,
            cfg.window.hop_s,
            cfg.window.length_s,
            cfg.physics.baseline_s,
            limit_s=protocol_start_s,
        )
    elif cfg.physics.baseline_selection == "leading":
        ref_start_s = 0.0
    else:
        raise ValueError(f"unknown baseline_selection {cfg.physics.baseline_selection!r}")

    # ---- channel stacks ---------------------------------------------------
    missing = [c for c in cfg.signal.physio_channels if c not in grid]
    if missing and cfg.signal.require_physio:
        raise ValueError(f"missing physiology channel(s) {missing}")

    def stack(names: tuple[str, ...]) -> np.ndarray:
        cols = []
        for name in names:
            if name not in grid:
                cols.append(np.zeros(n, dtype=np.float64))
                log.warning("%s: channel %s missing, substituting zeros", session.session_id, name)
            else:
                v = grid[name]
                if not cfg.signal.robust_scale:
                    cols.append(v)
                elif cfg.signal.scaling == "baseline":
                    cols.append(
                        S.baseline_reference(v, fs, cfg.physics.baseline_s, start_s=ref_start_s)
                    )
                elif cfg.signal.scaling == "session":
                    cols.append(S.robust_scale(v))
                else:
                    raise ValueError(f"unknown scaling {cfg.signal.scaling!r}")
        return np.vstack(cols)

    physio_full = stack(cfg.signal.physio_channels)
    # Kinematics are deliberately *not* rescaled: the physics prior needs the
    # accelerometer in physical units of g.
    kin_full = np.vstack([grid[c] for c in cfg.signal.kinematic_channels])

    physio = np.stack([physio_full[:, s : s + win] for s in starts]).astype(np.float32)
    kinematic = np.stack([kin_full[:, s : s + win] for s in starts]).astype(np.float32)

    # ---- arousal proxy ----------------------------------------------------
    eda_phasic = grid.get("eda_phasic", np.zeros(n))
    hr = grid.get("hr", np.full(n, np.nan))
    eda_b, eda_s = _baseline_stats(eda_phasic, fs, cfg.physics.baseline_s, ref_start_s)
    hr_b, hr_s = _baseline_stats(hr, fs, cfg.physics.baseline_s, ref_start_s)

    with warnings.catch_warnings():
        # An all-NaN window (a session with no HR export) is expected here.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        eda_win = np.array([np.nanstd(eda_phasic[s : s + win]) for s in starts])
        hr_win = np.array([np.nanmean(hr[s : s + win]) for s in starts])
    hr_win = np.nan_to_num(hr_win, nan=hr_b)
    arousal = S.arousal_proxy(
        eda_win,
        hr_win,
        0.0,
        eda_s,
        hr_b,
        hr_s,
        cfg.physics.arousal_eda_weight,
        cfg.physics.arousal_hr_weight,
        cfg.physics.arousal_scale,
    )

    # ---- auxiliary per-window features -----------------------------------
    # HRV indices are computed from the detected beats rather than left for the
    # encoder to infer, and are expressed relative to this participant's own
    # baseline so they describe a change of state rather than a person.
    aux_names = ("mean_rr", "sdnn", "rmssd", "pnn50", "arousal")
    if cfg.signal.aux_features:
        bvp_grid = grid.get("bvp")
        beats = S.beat_indices(bvp_grid, fs) if bvp_grid is not None else np.zeros(0, dtype=int)
        beat_t = beats / fs
        rr_all = np.diff(beats) / fs if beats.size > 1 else np.zeros(0)

        rows = []
        for k, st in enumerate(starts):
            t0, t1 = st / fs, (st + win) / fs
            sel = (beat_t[1:] >= t0) & (beat_t[1:] < t1) if rr_all.size else np.zeros(0, bool)
            f = S.hrv_features(rr_all[sel] if rr_all.size else np.zeros(0))
            rows.append([f["mean_rr"], f["sdnn"], f["rmssd"], f["pnn50"], float(arousal[k])])
        aux = np.asarray(rows, dtype=np.float64)

        # z-score each column against the windows inside the reference span
        t_starts = starts / fs
        in_ref = (t_starts >= ref_start_s) & (t_starts < ref_start_s + cfg.physics.baseline_s)
        if in_ref.sum() < 3:  # too short a span to estimate a spread from
            in_ref = np.zeros_like(in_ref)
            in_ref[: min(3, len(in_ref))] = True
        ref = aux[in_ref]
        centre = np.nanmedian(ref, axis=0)
        spread = np.nanstd(ref, axis=0)
        spread = np.where(spread < 1e-6, np.nanstd(aux, axis=0) + 1e-6, spread)
        aux = np.clip((aux - centre) / spread, -8.0, 8.0)
    else:
        aux = np.zeros((len(starts), 0), dtype=np.float64)

    # ---- supervision ------------------------------------------------------
    targets, weights, stages, block_types, valid = [], [], [], [], []
    for s in starts:
        t0, t1 = s / fs, (s + win) / fs
        block = block_at(blocks, t0, t1)
        if block is None:
            targets.append(np.nan)
            weights.append(0.0)
            stages.append("unknown")
            block_types.append(BlockType.UNKNOWN.value)
            valid.append(True)
            continue
        la = assign_label(block, session.subject, reports, cfg.label, session.condition)
        targets.append(la.target)
        weights.append(la.weight)
        stages.append(la.stage)
        block_types.append(la.block_type.value)
        valid.append(True)

    # ---- quality gate -----------------------------------------------------
    finite = np.isfinite(physio).mean(axis=(1, 2)) * np.isfinite(kinematic).mean(axis=(1, 2))
    keep = (finite >= cfg.window.min_coverage) & np.asarray(valid)
    if not keep.any():
        return None

    return {
        "aux": np.nan_to_num(aux[keep]).astype(np.float32),
        "aux_names": np.asarray(aux_names[: aux.shape[1]]),
        "physio": np.nan_to_num(physio[keep]),
        "kinematic": np.nan_to_num(kinematic[keep]),
        "target": np.asarray(targets, dtype=np.float32)[keep],
        "weight": np.asarray(weights, dtype=np.float32)[keep],
        "motion": motion[keep].astype(np.float32),
        "work_debt": debt[keep].astype(np.float32),
        "arousal": arousal[keep].astype(np.float32),
        "t_start": (starts[keep] / fs).astype(np.float32),
        "stage": np.asarray(stages)[keep],
        "block_type": np.asarray(block_types)[keep],
        # Windows that ended before the first button press. Nothing
        # condition-specific has happened to the participant yet, so any signal
        # that separates the conditions here is recording identity.
        "pre_protocol": (((starts + win) / fs) <= protocol_start_s)[keep],
        "reference_start_s": np.full(int(keep.sum()), ref_start_s, dtype=np.float32),
    }


def preprocess_dataset(
    cfg: Config, limit: int | None = None, conditions: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Preprocess every session under ``cfg.raw_root`` into ``cfg.cache_root``.

    Sessions that cannot be read are logged and skipped rather than aborting the
    run; ``manifest.csv`` records exactly which windows made it through.
    """
    raw_root = Path(cfg.raw_root)
    out_root = Path(cfg.cache_root)
    out_root.mkdir(parents=True, exist_ok=True)

    reports = load_self_reports(raw_root)
    found = discover_sessions(raw_root)
    if conditions:
        wanted = {c.upper() for c in conditions}
        found = [(c, p) for c, p in found if c in wanted]
    if limit:
        found = found[:limit]
    if not found:
        raise FileNotFoundError(f"no sessions found under {raw_root}")

    excluded = {e.upper() for e in cfg.label.exclude_sessions}

    rows: list[dict] = []
    skipped: list[dict] = []
    for condition, folder in found:
        key = f"{condition}/{folder.name}".upper()
        if key in excluded or f"{condition}/{folder.name.split('_')[0]}".upper() in excluded:
            log.info("excluding %s (data_constraints.txt)", key)
            skipped.append(
                {
                    "condition": condition,
                    "session": folder.name,
                    "reason": "excluded by config (data_constraints.txt)",
                }
            )
            continue
        try:
            session = load_session(folder, condition)
            arrays = preprocess_session(session, cfg, reports)
        except Exception as exc:  # noqa: BLE001 - one bad session must not kill the run
            log.warning("skipping %s/%s: %s", condition, folder.name, exc)
            skipped.append({"condition": condition, "session": folder.name, "reason": str(exc)})
            continue
        if arrays is None:
            skipped.append({"condition": condition, "session": folder.name, "reason": "no windows"})
            continue

        shard = out_root / f"{condition}__{folder.name}.npz"
        np.savez_compressed(shard, **arrays)

        for i in range(len(arrays["target"])):
            rows.append(
                {
                    "shard": shard.name,
                    "index": i,
                    "subject": session.subject,
                    "session_id": session.session_id,
                    "condition": condition,
                    "protocol_version": session.protocol_version,
                    "t_start": float(arrays["t_start"][i]),
                    "stage": str(arrays["stage"][i]),
                    "block_type": str(arrays["block_type"][i]),
                    "pre_protocol": bool(arrays["pre_protocol"][i]),
                    "reference_start_s": float(arrays["reference_start_s"][i]),
                    "target": float(arrays["target"][i]),
                    "weight": float(arrays["weight"][i]),
                    "motion": float(arrays["motion"][i]),
                    "work_debt": float(arrays["work_debt"][i]),
                    "arousal": float(arrays["arousal"][i]),
                }
            )
        log.info("%s/%s -> %d windows", condition, folder.name, len(arrays["target"]))

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_root / "manifest.csv", index=False)
    cfg.save(out_root / "preprocess_config.yaml")
    with open(out_root / "skipped.json", "w") as fh:
        json.dump(skipped, fh, indent=2)

    if skipped:
        log.warning("%d session(s) skipped; see skipped.json", len(skipped))
    return manifest


def _block_type_names() -> list[str]:  # pragma: no cover - convenience for docs
    return [bt.value for bt in BlockType]


def summarise(manifest: pd.DataFrame) -> pd.DataFrame:
    """Window counts by condition and block type, for the run log."""
    if manifest.empty:
        return manifest
    return (
        manifest.groupby(["condition", "block_type"])
        .agg(
            windows=("index", "size"),
            mean_target=("target", "mean"),
            mean_motion=("motion", "mean"),
            mean_debt=("work_debt", "mean"),
        )
        .reset_index()
    )


_ = asdict  # re-exported indirectly by callers building run records
