"""Single-hand MAE crops. Only HandInputs may cross the encoder boundary."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from iidx_dp.corpus import (
    HAND_COLUMNS,
    HAND_LANES,
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_MASK,
    HOLD_KIND_SHIFT,
    HOLD_START,
    TAP,
    ChartEvents,
)
from iidx_dp.beat_time import event_bounds_ms

Task = Literal["placement", "timing"]
# Per-lane compact hold channels: [in_std, in_alt, start_std, start_alt, end]
# where std=(CN on keys, BSS on scratch) and alt=(HCN on keys, MSS on scratch).
HOLD_CHANNELS = 5


class TapConflictError(ValueError):
    """A tap overlaps a hold in the same canonical lane."""


class TiedTimestampError(ValueError):
    """Non-increasing timestamps inside a masked timing span."""


def _empty_hold_state() -> np.ndarray:
    return np.zeros((HAND_LANES, 2), dtype=np.float32)


@dataclass(frozen=True)
class HandCrop:
    """Canonical lanes S, 1..7. Physical times are relative to the crop."""

    times_ms: np.ndarray  # (L,) float32
    taps: np.ndarray  # (L, 8) float32
    holds: np.ndarray  # (L, 8, 5) float32: in_std, in_alt, start_std, start_alt, end
    active_hold_at_start: np.ndarray = field(default_factory=_empty_hold_state)  # (8, 2) std, alt
    duration_ms: float = 0.0


def extract_hand(ev: ChartEvents, side: int, start_ms: float, end_ms: float) -> HandCrop:
    """Extract one canonical hand stream directly from raw ChartEvents."""
    if side not in (0, 1):
        raise ValueError("side must be 0 (1P) or 1 (2P)")
    if start_ms < 0.0:
        raise ValueError(f"start_ms must be >= 0, got {start_ms}")
    if end_ms <= start_ms:
        raise ValueError(f"end_ms ({end_ms}) must be > start_ms ({start_ms})")

    cols = HAND_COLUMNS[side]
    holding = [False] * HAND_LANES
    open_kind = [0] * HAND_LANES
    for col in range(HAND_LANES):
        val = int(ev.active_at_start[cols[col]])
        if val & int(HOLD_ACTIVE):
            holding[col] = True
            open_kind[col] = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT

    lo, hi = event_bounds_ms(ev, start_ms, end_ms)

    if lo > 0:
        prefix = ev.lanes[:lo, cols]
        for col in range(HAND_LANES):
            for r in np.flatnonzero(prefix[:, col] & (HOLD_START | HOLD_END)).tolist():
                val = int(prefix[r, col])
                if val & int(HOLD_END):
                    holding[col] = False
                if val & int(HOLD_START):
                    holding[col] = True
                    open_kind[col] = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT

    active_hold_at_start = _empty_hold_state()
    for col in range(HAND_LANES):
        if holding[col]:
            active_hold_at_start[col, open_kind[col] & 1] = 1.0

    hand_slice = ev.lanes[lo:hi, cols]
    active_rows = np.flatnonzero(((hand_slice & (TAP | HOLD_START | HOLD_END)) != 0).any(axis=1))
    n = len(active_rows)
    rows = hand_slice[active_rows]
    times_ms = (ev.times_ms[lo:hi][active_rows] - start_ms).astype(np.float32)
    taps = ((rows & int(TAP)) != 0).astype(np.float32)
    holds = np.zeros((n, HAND_LANES, HOLD_CHANNELS), dtype=np.float32)

    for i in range(n):
        row = rows[i]
        for col in range(HAND_LANES):
            if holding[col]:
                holds[i, col, open_kind[col] & 1] = 1.0
            val = int(row[col])
            if val & int(HOLD_END):
                if holding[col]:
                    holds[i, col, 4] = 1.0
                    holding[col] = False
            if val & int(HOLD_START):
                k_new = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT
                holds[i, col, 2 + (k_new & 1)] = 1.0
                holding[col] = True
                open_kind[col] = k_new

    return HandCrop(times_ms, taps, holds, active_hold_at_start, float(end_ms - start_ms))


@dataclass(frozen=True)
class HandInputs:
    """Unpadded float32 features and boolean visibility indicators."""

    taps: np.ndarray  # (L, 8)
    holds: np.ndarray  # (L, 8, 5)
    gaps: np.ndarray  # (L, 2) previous/next log1p(ms / 100)
    gap_valid: np.ndarray  # (L, 2)
    span_dur: np.ndarray  # (L, 2) visible anchor-to-anchor log1p(dur_ms / 100) for hidden gaps
    visible_times_ms: np.ndarray  # (L,) float32 crop-relative ms where visible, else 0
    tap_hidden: np.ndarray  # (L,)
    time_hidden: np.ndarray  # (L,)
    active_hold_at_start: np.ndarray = field(default_factory=_empty_hold_state)  # (8, 2) std, alt
    duration_ms: float = 0.0


@dataclass(frozen=True)
class TimingSpan:
    left: int  # visible anchor index, first gap starts here
    duration_ms: float
    shares: np.ndarray  # (k + 1,) float32, includes the final gap


@dataclass(frozen=True)
class HandExample:
    inputs: HandInputs
    tap_labels: np.ndarray  # (L, 8) float32
    score_lanes: np.ndarray  # (L, 8) bool, placement supervision only
    spans: tuple[TimingSpan, ...]


def sample_mask(n: int, task: Task, rng: np.random.Generator) -> np.ndarray:
    """Propose runs using only event count. Each iteration adds at least one row."""
    if task not in ("placement", "timing"):
        raise ValueError(f"unknown task {task}")
    hidden = np.zeros(n, dtype=bool)
    edge = int(task == "timing")
    stop = n - edge
    remaining = min(max(1, round(n * 0.3)), stop - edge)
    while remaining > 0:
        start = edge + int(rng.choice(np.flatnonzero(~hidden[edge:stop])))
        size = 1 if rng.random() < 0.6 else int(rng.integers(2, 6))
        run = hidden[start:min(start + min(size, remaining), stop)]
        remaining -= int((~run).sum())
        run[:] = True
    return hidden


def _timing_spans(times: np.ndarray, hidden: np.ndarray) -> tuple[TimingSpan, ...]:
    if hidden.size and (hidden[0] or hidden[-1]):
        raise ValueError("timing masks require two visible anchors")
    edges = np.flatnonzero(hidden[1:] != hidden[:-1])
    spans = []
    for left, last_hidden in edges.reshape(-1, 2):
        anchors = times[left:last_hidden + 2]
        gaps = np.diff(anchors)
        if not np.all(gaps > 0):
            raise TiedTimestampError("timing targets require positive gaps")
        duration = float(anchors[-1] - anchors[0])
        spans.append(TimingSpan(int(left), duration, gaps / duration))
    return tuple(spans)


def mask_hand(crop: HandCrop, task: Task, hidden: np.ndarray) -> HandExample:
    """Hide one attribute per crop. An all-false mask gives evaluation inputs."""
    if task not in ("placement", "timing"):
        raise ValueError(f"unknown task {task}")
    if hidden.dtype != np.bool_ or hidden.shape != crop.times_ms.shape:
        raise ValueError("expected one boolean per event")
    tap_hidden = hidden.copy() if task == "placement" else np.zeros_like(hidden)
    time_hidden = hidden.copy() if task == "timing" else np.zeros_like(hidden)
    incoming = crop.holds[..., :2].any(axis=-1)
    starting = crop.holds[..., 2:4].any(axis=-1)
    ending = crop.holds[..., 4] > 0

    occupied = starting | (incoming & ~ending)
    available = ~occupied
    if np.any((crop.taps > 0) & ~available):
        raise TapConflictError("tap conflicts with occupied hold lane")

    taps = crop.taps.copy()
    taps[tap_hidden] = 0
    spans = _timing_spans(crop.times_ms, time_hidden)
    # Invalidate both copies of every gap incident to a hidden timestamp.
    visible = ~(time_hidden[1:] | time_hidden[:-1])
    values = np.zeros(visible.shape, dtype=np.float32)
    values[visible] = np.log1p(np.diff(crop.times_ms)[visible] / 100)
    gaps = np.zeros((len(hidden), 2), dtype=np.float32)
    valid = np.zeros_like(gaps, dtype=bool)
    gaps[1:, 0] = gaps[:-1, 1] = values
    valid[1:, 0] = valid[:-1, 1] = visible
    # Total span duration depends only on the two visible anchors, never hidden interior times.
    span_dur = np.zeros((len(hidden), 2), dtype=np.float32)
    for span in spans:
        dur_feat = np.float32(np.log1p(span.duration_ms / 100.0))
        right = span.left + len(span.shares)
        span_dur[span.left:right, 1] = dur_feat
        span_dur[span.left + 1:right + 1, 0] = dur_feat
    visible_times = np.where(time_hidden, np.float32(0.0), crop.times_ms).astype(np.float32)
    inputs = HandInputs(
        taps, crop.holds, gaps, valid, span_dur, visible_times, tap_hidden, time_hidden,
        crop.active_hold_at_start, crop.duration_ms,
    )
    return HandExample(inputs, crop.taps, available & tap_hidden[:, None], spans)
