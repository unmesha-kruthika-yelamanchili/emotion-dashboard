"""Emotion change-point detection on a time series of probabilities (audio or video)."""
from __future__ import annotations
import numpy as np


def ema(P: np.ndarray, alpha: float, valid: np.ndarray) -> np.ndarray:
    """Exponential smoothing over valid steps only (silent / no-face steps are skipped)."""
    out, prev = P.copy(), None
    for i in range(len(P)):
        if not valid[i]:
            continue
        out[i] = P[i] if prev is None else alpha * P[i] + (1 - alpha) * prev
        prev = out[i]
    return out


def detect_changes(times, P, labels, valid=None, alpha=0.6, min_dur=2.0):
    """Return [(change_time_sec, from_label, to_label), ...].

    A change is reported only when a new top emotion has held for >= min_dur seconds
    (hysteresis), and it is timestamped at the moment the new emotion first appeared.
    alpha: smoothing weight on the newest window (1 = no smoothing).
    """
    times = np.asarray(times, float)
    P = np.asarray(P, float)
    valid = np.ones(len(times), bool) if valid is None else np.asarray(valid, bool)
    top = ema(P, alpha, valid).argmax(1)
    cur = cand = cand_t = None
    changes = []
    for t, k, ok in zip(times, top, valid):
        if not ok:
            continue
        if cur is None:
            cur = k
        elif k == cur:
            cand = None
        else:
            if cand != k:
                cand, cand_t = k, t
            if t - cand_t >= min_dur:
                changes.append((float(cand_t), labels[cur], labels[cand]))
                cur, cand = cand, None
    return changes


def to_segments(times, end_time, changes, first_label):
    """Turn change points into [(start, end, emotion)] segments for plotting."""
    bounds = [0.0] + [c[0] for c in changes] + [end_time]
    names = [first_label] + [c[2] for c in changes]
    return list(zip(bounds[:-1], bounds[1:], names))
