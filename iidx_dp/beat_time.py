"""Canonical beat-time integration and beat-based bar boundary resolution.

A chart's BPM track is a piecewise-constant function of beat. This module is the
single source of truth for integrating that track into milliseconds, inverting
milliseconds back into beats, and resolving a musical beat boundary onto a
concrete event-index boundary that cannot swallow nearby real events.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from iidx_dp.corpus import ChartEvents


def _bpm_segments(
    bpm_beats: np.ndarray,
    bpm_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a BPM track into aligned `(seg_start_ms, seg_start_beat, seg_bpm)`."""
    beats = np.asarray(bpm_beats, dtype=np.float64)
    values = np.asarray(bpm_values, dtype=np.float64)
    if beats.ndim != 1 or values.ndim != 1:
        raise ValueError("bpm_beats and bpm_values must be 1D arrays")
    if len(beats) == 0 or len(values) == 0:
        raise ValueError("Empty BPM track")
    if len(beats) != len(values):
        raise ValueError("bpm_beats and bpm_values must have matching shapes")
    if not np.isfinite(beats).all():
        raise ValueError("bpm_beats must contain only finite values")
    if (beats < 0).any():
        raise ValueError("bpm_beats must be non-negative")
    if (np.diff(beats) < 0).any():
        raise ValueError("bpm_beats must be non-decreasing")
    if not np.isfinite(values).all():
        raise ValueError("bpm_values must contain only finite values")
    if (values <= 0).any():
        raise ValueError("bpm_values must be strictly positive")

    seg_ms: list[float] = [0.0]
    seg_beats: list[float] = [0.0]
    seg_bpms: list[float] = [float(values[0])]

    cur_beat = 0.0
    cur_ms = 0.0
    cur_bpm = float(values[0])
    for sb, sv in zip(beats.tolist(), values.tolist()):
        sb_f = float(sb)
        sv_f = float(sv)
        if sb_f == cur_beat:
            # A tempo entry on an existing segment override starts applies immediately.
            seg_bpms[-1] = sv_f
        elif sb_f > cur_beat:
            cur_ms += (sb_f - cur_beat) * 60_000.0 / cur_bpm
            cur_beat = sb_f
            seg_beats.append(cur_beat)
            seg_ms.append(cur_ms)
            seg_bpms.append(sv_f)
        cur_bpm = sv_f

    return (
        np.asarray(seg_ms, dtype=np.float64),
        np.asarray(seg_beats, dtype=np.float64),
        np.asarray(seg_bpms, dtype=np.float64),
    )


def integrate_bpm_ms(
    bpm_beats: np.ndarray,
    bpm_values: np.ndarray,
    target_beats: np.ndarray,
) -> np.ndarray:
    """Integrate a piecewise-constant BPM track to get milliseconds at `target_beats`."""
    targets = np.asarray(target_beats, dtype=np.float64)
    if not np.isfinite(targets).all():
        raise ValueError("target_beats must contain only finite values")
    if (targets < 0).any():
        raise ValueError("target_beats must be non-negative")
    seg_ms, seg_beats, seg_bpms = _bpm_segments(bpm_beats, bpm_values)
    idx = np.searchsorted(seg_beats, targets, side="right") - 1
    idx = np.clip(idx, 0, len(seg_beats) - 1)
    return seg_ms[idx] + (targets - seg_beats[idx]) * 60_000.0 / seg_bpms[idx]


def beat_and_bpm_at_times(
    bpm_beats: np.ndarray,
    bpm_values: np.ndarray,
    times_ms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert the piecewise-constant BPM track to get exact `(beats, bpm)` at `times_ms`."""
    t = np.asarray(times_ms, dtype=np.float64)
    if not np.isfinite(t).all():
        raise ValueError("times_ms must contain only finite values")
    if (t < 0).any():
        raise ValueError("times_ms must be non-negative")
    seg_ms, seg_beats, seg_bpms = _bpm_segments(bpm_beats, bpm_values)
    idx = np.searchsorted(seg_ms, t, side="right") - 1
    idx = np.clip(idx, 0, len(seg_ms) - 1)
    bpms = seg_bpms[idx]
    beats = seg_beats[idx] + (t - seg_ms[idx]) * bpms / 60_000.0
    return beats, bpms


def time_at_beat(ev: ChartEvents, beat: float) -> float:
    """Return integrated milliseconds at `beat` for `ev`'s BPM track."""
    if not np.isfinite(beat) or beat < 0:
        raise ValueError(f"beat must be finite and >= 0, got {beat!r}")
    if len(ev.bpm_beats) == 0:
        raise ValueError(f"chart {ev.chart_id!r} has an empty BPM track")
    targets = np.array([beat], dtype=np.float64)
    return float(integrate_bpm_ms(ev.bpm_beats, ev.bpm_values, targets)[0])


@dataclass(frozen=True)
class BeatBoundary:
    """A beat position resolved to a monotonic event boundary."""

    beat: float
    time_ms: float
    event_idx: int


def resolve_beat_boundary(ev: ChartEvents, beat: float) -> BeatBoundary:
    """Resolve beat `beat` to a time and event index that partitions `ev` cleanly."""
    if not np.isfinite(beat) or beat < 0:
        raise ValueError(f"beat must be finite and >= 0, got {beat!r}")

    i = int(np.searchsorted(ev.beats, beat, side="left"))
    nominal_ms = time_at_beat(ev, beat)
    n = len(ev)
    if i < n and float(ev.beats[i]) == beat:
        time_ms = float(ev.times_ms[i])
    else:
        time_ms = nominal_ms

    prev_ok = True if i == 0 else float(ev.times_ms[i - 1]) < time_ms
    next_ok = True if i == n else time_ms <= float(ev.times_ms[i])
    if not (prev_ok and next_ok):
        lower = float(np.nextafter(ev.times_ms[i - 1], np.inf)) if i > 0 else 0.0
        upper = float(ev.times_ms[i]) if i < n else float("inf")
        if lower > upper:
            raise ValueError("Beat boundary cannot separate tied timestamps")
        time_ms = min(max(time_ms, lower), upper)

    if int(np.searchsorted(ev.times_ms, time_ms, side="left")) != i:
        raise ValueError("Beat boundary cannot separate tied timestamps")
    return BeatBoundary(beat=float(beat), time_ms=float(time_ms), event_idx=i)


def event_bounds_ms(ev: ChartEvents, start_ms: float, end_ms: float) -> tuple[int, int]:
    """Return half-open event indices `[lo, hi)` for physical-time window `[start_ms, end_ms)`."""
    if not math.isfinite(start_ms) or not math.isfinite(end_ms):
        raise ValueError("start_ms and end_ms must be finite")
    if start_ms < 0.0:
        raise ValueError(f"start_ms must be >= 0, got {start_ms}")
    if end_ms <= start_ms:
        raise ValueError(f"end_ms ({end_ms}) must be > start_ms ({start_ms})")
    return (
        int(np.searchsorted(ev.times_ms, start_ms, side="left")),
        int(np.searchsorted(ev.times_ms, end_ms, side="left")),
    )
