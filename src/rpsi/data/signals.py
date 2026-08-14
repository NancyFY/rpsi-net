"""Signal conditioning and the observable quantities the physics priors use.

Two families of function live here:

* resampling / filtering onto a common grid, and
* the *label-free* scalars ``motion_energy``, ``work_debt`` and ``arousal``,
  which are computed from the raw signals alone and are what
  :mod:`rpsi.losses` builds its physics residuals from.

Keeping these label-free is the point. The physics term is only a physics term
if it constrains the network using measured mechanics, not using the answer.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

__all__ = [
    "resample_to",
    "beat_indices",
    "tachogram",
    "hrv_features",
    "baseline_reference",
    "quiet_reference_start",
    "bandpass",
    "lowpass",
    "highpass",
    "robust_scale",
    "motion_energy",
    "work_debt",
    "arousal_proxy",
    "squash",
]


def quiet_reference_start(
    motion: np.ndarray,
    hop_s: float,
    window_s: float,
    baseline_s: float,
    limit_s: float | None = None,
) -> float:
    """Start time of the quietest ``baseline_s`` span available before the protocol.

    A per-participant reference is only meaningful if it is measured while the
    participant is actually at rest. Taking the opening seconds of the recording
    does not guarantee that: the wristband is fitted first, and the participant
    then walks to the ergometer and mounts it. Measured motion energy over that
    span averages 0.68-0.80 in this release -- higher than the early stages of
    cycling. Worse, the contamination is *condition-specific*, since only the
    exercise sessions involve walking to equipment, so it enters the reference
    asymmetrically and shows up later as apparent pre-protocol arousal.

    Selecting on motion rather than on time removes that asymmetry: whatever
    quiet span exists is used, in either condition.

    Parameters
    ----------
    motion:
        Per-window motion energy in ``[0, 1]``, as returned by
        :func:`motion_energy`.
    hop_s, window_s:
        Window geometry the motion array was computed with.
    baseline_s:
        Length of the reference span to select.
    limit_s:
        End of the region eligible to be searched -- the protocol start. ``None``
        searches the whole recording.
    """
    motion = np.asarray(motion, dtype=np.float64)
    if motion.size == 0:
        return 0.0
    starts = np.arange(motion.size) * hop_s
    limit = float(limit_s) if limit_s is not None else float(starts[-1] + window_s)

    # A candidate reference beginning at window k spans [t_k, t_k + baseline_s);
    # score it by the mean motion of every window that fits inside it.
    best_start, best_score = 0.0, np.inf
    for t0 in starts:
        if t0 + baseline_s > limit:
            break
        inside = (starts >= t0) & (starts + window_s <= t0 + baseline_s)
        if not inside.any():
            continue
        score = float(np.nanmean(motion[inside]))
        if np.isfinite(score) and score < best_score:
            best_start, best_score = float(t0), score
    return best_start


def squash(x: np.ndarray | float, scale: float) -> np.ndarray | float:
    """Map a non-negative quantity onto ``[0, 1)`` via ``1 - exp(-x / scale)``.

    Used instead of a hard threshold so the physics residuals stay smooth and
    differentiable, and instead of a min-max normalisation so the mapping does
    not depend on the composition of the batch.
    """
    return 1.0 - np.exp(-np.maximum(np.asarray(x, dtype=np.float64), 0.0) / float(scale))


def resample_to(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Resample along axis 0 onto ``fs_out``.

    Integer-factor decimation uses a proper anti-alias filter; other ratios fall
    back to linear interpolation, which is adequate for the 4 Hz EDA/TEMP
    streams whose content is far below the new Nyquist frequency.
    """
    x = np.asarray(x, dtype=np.float64)
    if fs_in == fs_out or x.size == 0:
        return x

    ratio = fs_in / fs_out
    if ratio > 1 and abs(ratio - round(ratio)) < 1e-9:
        return sps.decimate(x, int(round(ratio)), axis=0, ftype="fir", zero_phase=True)

    n_out = max(int(round(len(x) * fs_out / fs_in)), 1)
    t_in = np.arange(len(x)) / fs_in
    t_out = np.arange(n_out) / fs_out
    if x.ndim == 1:
        return np.interp(t_out, t_in, x)
    return np.column_stack([np.interp(t_out, t_in, x[:, c]) for c in range(x.shape[1])])


def _butter(x: np.ndarray, fs: float, cutoff, btype: str, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth filter, with graceful degradation on short input."""
    x = np.asarray(x, dtype=np.float64)
    nyq = fs / 2.0
    if np.isscalar(cutoff):
        wn = float(cutoff) / nyq
        if not 0 < wn < 1:
            return x
    else:
        wn = [c / nyq for c in cutoff]
        wn = [min(max(w, 1e-6), 0.999999) for w in wn]
        if wn[0] >= wn[1]:
            return x

    sos = sps.butter(order, wn, btype=btype, output="sos")
    padlen = 3 * (sos.shape[0] * 2)
    if len(x) <= padlen:
        return x
    return sps.sosfiltfilt(sos, x, axis=0)


def bandpass(x, fs, low, high, order=4):
    return _butter(x, fs, (low, high), "bandpass", order)


def lowpass(x, fs, cutoff, order=4):
    return _butter(x, fs, cutoff, "lowpass", order)


def highpass(x, fs, cutoff, order=4):
    return _butter(x, fs, cutoff, "highpass", order)


def robust_scale(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Centre by the median and scale by the IQR, computed over a whole session.

    Session-level rather than window-level, so that the amplitude difference
    between a resting window and an exercising one survives -- that difference
    is signal, not nuisance.
    """
    x = np.asarray(x, dtype=np.float64)
    med = np.nanmedian(x, axis=0, keepdims=True)
    q75, q25 = np.nanpercentile(x, [75, 25], axis=0, keepdims=True)
    iqr = np.maximum(q75 - q25, eps)
    return (x - med) / iqr


# --------------------------------------------------------------------------- #
# physical observables
# --------------------------------------------------------------------------- #
def motion_energy(
    acc_g: np.ndarray, fs: float, win_s: float, hop_s: float, scale_g: float = 0.05
) -> np.ndarray:
    """Per-window mechanical activity, squashed onto ``[0, 1)``.

    Computed as the mean across axes of the within-window standard deviation of
    acceleration in g. Using the standard deviation rather than the magnitude
    removes the constant 1 g gravity vector without needing to know the device's
    orientation.

    Parameters
    ----------
    acc_g:
        ``(n_samples, 3)`` acceleration in g.
    """
    acc_g = np.asarray(acc_g, dtype=np.float64)
    if acc_g.ndim == 1:
        acc_g = acc_g[:, None]

    win = max(int(round(win_s * fs)), 1)
    hop = max(int(round(hop_s * fs)), 1)
    starts = range(0, max(len(acc_g) - win + 1, 1), hop)

    out = []
    for s in starts:
        chunk = acc_g[s : s + win]
        if chunk.size == 0:
            out.append(0.0)
            continue
        with np.errstate(invalid="ignore"):
            out.append(float(np.nanmean(np.nanstd(chunk, axis=0))))
    energy = np.nan_to_num(np.asarray(out, dtype=np.float64))
    return np.asarray(squash(energy, scale_g), dtype=np.float64)


def work_debt(motion: np.ndarray, hop_s: float, tau_s: float = 180.0) -> np.ndarray:
    """Causal 'metabolic work debt': recent mechanical work that still costs.

    Physiological strain does not stop when motion stops. Heart rate, ventilation
    and skin conductance stay elevated for minutes after exercise ends while
    oxygen debt is repaid. A physics prior that looked only at instantaneous
    motion would therefore conclude that a recovering athlete -- sitting
    perfectly still with a heart rate of 150 -- must be under psychological
    stress. That is exactly the failure mode this pipeline exists to avoid.

    The debt is an exponential moving average over past windows only (never
    future ones, so the feature remains valid for real-time inference), combined
    with the instantaneous value:

        d[k] = max(m[k], ewma[k]),  ewma[k] = a * ewma[k-1] + (1 - a) * m[k]

    with ``a = exp(-hop_s / tau_s)``.
    """
    motion = np.asarray(motion, dtype=np.float64)
    if motion.size == 0:
        return motion

    alpha = float(np.exp(-hop_s / max(tau_s, 1e-6)))
    ewma = np.empty_like(motion)
    acc = motion[0]
    for i, m in enumerate(motion):
        acc = alpha * acc + (1.0 - alpha) * m
        ewma[i] = acc
    return np.clip(np.maximum(motion, ewma), 0.0, 1.0)


def arousal_proxy(
    eda_phasic_win: np.ndarray,
    hr_win: np.ndarray,
    baseline_eda: float,
    baseline_eda_scale: float,
    baseline_hr: float,
    baseline_hr_scale: float,
    w_eda: float = 1.0,
    w_hr: float = 1.0,
    scale: float = 2.0,
) -> np.ndarray:
    """Label-free autonomic arousal, relative to the session's own baseline.

    Both components are expressed as z-scores against the participant's resting
    period at the start of the recording, so between-subject differences in
    skin conductance level and resting heart rate cancel out. Only positive
    deviations count: arousal below baseline is still just "not aroused".
    """
    z_eda = np.maximum(
        (np.asarray(eda_phasic_win) - baseline_eda) / max(baseline_eda_scale, 1e-6), 0.0
    )
    z_hr = np.maximum((np.asarray(hr_win) - baseline_hr) / max(baseline_hr_scale, 1e-6), 0.0)
    combined = w_eda * np.nan_to_num(z_eda) + w_hr * np.nan_to_num(z_hr)
    return np.asarray(squash(combined, scale), dtype=np.float64)


# --------------------------------------------------------------------------- #
# beat-to-beat structure
#
# The release ships Empatica's own IBI.csv, but it is empty for at least one
# session and depends on a proprietary detector. Beats are therefore derived
# here from the band-passed BVP, which keeps the pipeline self-contained and
# applicable to any PPG source.
# --------------------------------------------------------------------------- #
def beat_indices(
    bvp: np.ndarray, fs: float, min_bpm: float = 40.0, max_bpm: float = 200.0
) -> np.ndarray:
    """Systolic peak indices in a band-passed BVP trace.

    The minimum peak separation is set by ``max_bpm`` so that the dicrotic notch
    is not counted as a beat, which is the usual failure mode of naive peak
    finding on photoplethysmography.
    """
    bvp = np.asarray(bvp, dtype=np.float64)
    if bvp.size < int(fs):
        return np.zeros(0, dtype=int)

    finite = bvp[np.isfinite(bvp)]
    if finite.size == 0 or np.allclose(finite, finite[0]):
        return np.zeros(0, dtype=int)

    distance = max(int(round(fs * 60.0 / max_bpm)), 1)
    prominence = max(np.nanstd(finite) * 0.3, 1e-9)
    peaks, _ = sps.find_peaks(np.nan_to_num(bvp), distance=distance, prominence=prominence)

    if peaks.size < 2:
        return peaks
    # Reject physiologically impossible intervals rather than letting one missed
    # beat double the apparent RR interval.
    rr = np.diff(peaks) / fs
    ok = (rr >= 60.0 / max_bpm) & (rr <= 60.0 / min_bpm)
    return np.concatenate([peaks[:1], peaks[1:][ok]])


def tachogram(
    bvp: np.ndarray, fs: float, min_bpm: float = 40.0, max_bpm: float = 200.0
) -> np.ndarray:
    """Instantaneous inter-beat interval, in seconds, on the input sample grid.

    Returns a signal the encoder can read directly. Recovering this from raw BVP
    would require the network to learn beat detection from scratch; beat-to-beat
    variability is the canonical marker of acute cognitive load, so it is
    supplied explicitly rather than hoped for.
    """
    bvp = np.asarray(bvp, dtype=np.float64)
    peaks = beat_indices(bvp, fs, min_bpm, max_bpm)
    out = np.full(len(bvp), np.nan)
    if peaks.size < 3:
        return np.nan_to_num(out, nan=0.8)

    t_beat = peaks[1:] / fs
    rr = np.diff(peaks) / fs
    t = np.arange(len(bvp)) / fs
    return np.interp(t, t_beat, rr, left=rr[0], right=rr[-1])


def hrv_features(rr: np.ndarray) -> dict[str, float]:
    """Time-domain heart-rate variability over one window.

    ``rmssd`` and ``pnn50`` index short-term parasympathetic (vagal) activity,
    which withdraws under cognitive load. They are the features that separate a
    still, stressed person from a still, calm one -- exactly the discrimination
    the pooled metric cannot test.

    Frequency-domain indices (LF/HF) are deliberately omitted: they need 2-5
    minutes of signal, and the protocol's cognitive tasks are often shorter than
    that, so a 60 s window cannot support them.
    """
    rr = np.asarray(rr, dtype=np.float64)
    rr = rr[np.isfinite(rr)]
    if rr.size < 3:
        return {"mean_rr": 0.8, "sdnn": 0.0, "rmssd": 0.0, "pnn50": 0.0}

    diff = np.diff(rr)
    return {
        "mean_rr": float(np.mean(rr)),
        "sdnn": float(np.std(rr)),
        "rmssd": float(np.sqrt(np.mean(diff**2))),
        "pnn50": float(np.mean(np.abs(diff) > 0.05)),
    }


def baseline_reference(
    x: np.ndarray, fs: float, baseline_s: float, eps: float = 1e-8, start_s: float = 0.0
) -> np.ndarray:
    """Express a signal relative to the participant's own pre-protocol rest.

    Session-level median/IQR scaling is invariant to *which recording* this is,
    but it cannot express "elevated relative to this person's resting state" --
    and that relative quantity is what distinguishes a stressed minute from a
    calm one within a single session.

    The scale is floored by a fraction of the whole-session spread, so a baseline
    that happens to be unusually flat cannot blow the rest of the recording up.

    ``start_s`` offsets the reference period. The leading seconds of a recording
    are not rest: the wristband is fitted before the protocol starts, and in this
    release the participant then walks to the ergometer and mounts it. Referring
    a session to that span measures instrumentation, and measures it differently
    in the two conditions.
    """
    x = np.asarray(x, dtype=np.float64)
    n = min(max(int(round(baseline_s * fs)), 1), len(x))
    a = int(np.clip(round(start_s * fs), 0, max(len(x) - n, 0)))
    head = x[a : a + n][np.isfinite(x[a : a + n])]
    if head.size == 0:
        return robust_scale(x)

    centre = float(np.median(head))
    q75, q25 = np.percentile(head, [75, 25])
    whole = x[np.isfinite(x)]
    session_iqr = float(np.subtract(*np.percentile(whole, [75, 25]))) if whole.size else 0.0
    scale = max(float(q75 - q25), 0.1 * session_iqr, eps)
    return (x - centre) / scale
