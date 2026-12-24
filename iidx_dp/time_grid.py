"""10 ms physical-time grid rasterizer, cropper, and 4-bar passage slicer.

Converts schema_version=1 `ChartEvents` (event-indexed raw DP coordinates) into
uniform 10 ms (100 Hz) canonical-hand tensors aligned with continuous BPM and
beat/bar phase channels.

Tensor contracts:
  hand_1p, hand_2p: (T, 8, 9) float32 in canonical hand coordinates
                    (lane 0=S, 1=nearest key .. 7=farthest key).
                    Channel layout per lane:
                      0: TAP
                      1: HOLD_START
                      2: HOLD_ACTIVE (filled continuously across open holds)
                      3: HOLD_END
                      4..7: HOLD_KIND one-hot (CN, HCN, BSS, MSS)
                      8: SUB_FRAME_OFFSET in [0, 1) for event timing within bin
                    On frames where HOLD_END and HOLD_START coincide, HOLD_KIND is
                    multi-hot for both the ending and the starting hold kinds.
  rhythm:           (T, 6) float32 shared temporal/rhythm channels:
                      0: log(bpm / 150.0)
                      1: dbeat_per_frame = bpm * frame_ms / 60000.0
                      2: sin(2*pi * (beat % 1.0))
                      3: cos(2*pi * (beat % 1.0))
                      4: sin(2*pi * ((beat % 4.0) / 4.0))
                      5: cos(2*pi * ((beat % 4.0) / 4.0))
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from iidx_dp.corpus import (
    HAND_COLUMNS,
    HAND_LANES,
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_MASK,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
    time_at_beat,
)

FRAME_MS: float = 10.0
TOKEN_STRIDE: int = 8  # 8 x 10 ms = 80 ms Transformer tokens
CROP_SECONDS: float = 16.0
CROP_FRAMES: int = int(round(CROP_SECONDS * 1000.0 / FRAME_MS))  # 1600 frames -> 200 tokens
PASSAGE_BARS: int = 4
BEATS_PER_BAR: float = 4.0

CH_TAP = 0
CH_HOLD_START = 1
CH_HOLD_ACTIVE = 2
CH_HOLD_END = 3
CH_HOLD_KIND_START = 4  # 4..7: CN, HCN, BSS, MSS
CH_SUB_OFFSET = 8
LANE_CHANNELS = 9
HAND_FLAT_CHANNELS = HAND_LANES * LANE_CHANNELS  # 72
RHYTHM_CHANNELS = 6

# Precompute raw_col -> (hand_idx, canonical_col) mapping for fast rasterization.
_RAW_TO_CANONICAL: tuple[tuple[int, int], ...] = tuple(
    (0, int(c)) if c < 8 else (1, int(15 - c))
    for c in range(RAW_DP_LANES)
)


@dataclass(frozen=True)
class TimeGridSample:
    """Rasterized fixed-rate 10 ms time-grid view of a chart crop or passage."""

    chart_id: str
    start_ms: float
    end_ms: float
    start_beat: float
    end_beat: float
    frame_ms: float
    hand_1p: np.ndarray  # (T, 8, 9) float32 canonical
    hand_2p: np.ndarray  # (T, 8, 9) float32 canonical
    rhythm: np.ndarray   # (T, 6) float32

    @property
    def n_frames(self) -> int:
        return int(self.rhythm.shape[0])

    def hand_flat(self, side: int) -> np.ndarray:
        """Return (T, 72) float32 flattened lane channels for side 0 (1P) or 1 (2P)."""
        if side not in (0, 1):
            raise ValueError(f"side must be 0 or 1, got {side!r}")
        arr = self.hand_1p if side == 0 else self.hand_2p
        return arr.reshape(self.n_frames, HAND_FLAT_CHANNELS)


@dataclass(frozen=True)
class PassageSpec:
    """Metadata and event bounds for one bar-aligned retrieval passage."""

    chart_id: str
    chart_idx: int
    source: str
    start_beat: float
    end_beat: float
    start_ms: float
    end_ms: float
    start_event_idx: int
    end_event_idx: int
    n_active_events: int
    song_group_id: str = ""


def _bpm_segments(
    bpm_beats: np.ndarray,
    bpm_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert (bpm_beats, bpm_values) into aligned (seg_start_ms, seg_start_beat, seg_bpm)."""
    if len(bpm_beats) == 0:
        raise ValueError("Empty BPM track")
    seg_beats: list[float] = [0.0]
    seg_ms: list[float] = [0.0]
    seg_bpms: list[float] = [float(bpm_values[0])]

    cur_beat = 0.0
    cur_ms = 0.0
    cur_bpm = float(bpm_values[0])
    for sb, sv in zip(bpm_beats.tolist(), bpm_values.tolist()):
        sv_f = float(sv)
        if sb > cur_beat:
            cur_ms += (sb - cur_beat) * 60_000.0 / cur_bpm
            cur_beat = float(sb)
            seg_beats.append(cur_beat)
            seg_ms.append(cur_ms)
            seg_bpms.append(sv_f)
        else:
            # Segment at beat 0 overrides the initial segment's BPM.
            seg_bpms[-1] = sv_f
        cur_bpm = sv_f

    return (
        np.asarray(seg_ms, dtype=np.float64),
        np.asarray(seg_beats, dtype=np.float64),
        np.asarray(seg_bpms, dtype=np.float64),
    )


def beat_and_bpm_at_times(
    bpm_beats: np.ndarray,
    bpm_values: np.ndarray,
    times_ms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert the piecewise-constant BPM track to get exact (beats, bpm) at `times_ms`."""
    t = np.asarray(times_ms, dtype=np.float64)
    if (t < 0).any():
        raise ValueError("times_ms must be non-negative")
    seg_ms, seg_beats, seg_bpms = _bpm_segments(bpm_beats, bpm_values)
    idx = np.searchsorted(seg_ms, t, side="right") - 1
    idx = np.clip(idx, 0, len(seg_ms) - 1)
    bpms = seg_bpms[idx]
    beats = seg_beats[idx] + (t - seg_ms[idx]) * bpms / 60_000.0
    return beats, bpms


def _initial_hold_state(ev: ChartEvents, start_ms: float) -> tuple[list[bool], list[int]]:
    """Resolve which raw lanes are held entering `start_ms`, along with their hold kind."""
    holding = [False] * RAW_DP_LANES
    kind = [0] * RAW_DP_LANES

    for col in range(RAW_DP_LANES):
        val = int(ev.active_at_start[col])
        if val & int(HOLD_ACTIVE):
            holding[col] = True
            kind[col] = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT

    if len(ev) == 0:
        return holding, kind

    prefix_end = int(np.searchsorted(ev.times_ms, start_ms, side="left"))
    if prefix_end > 0:
        prefix = ev.lanes[:prefix_end]
        for col in range(RAW_DP_LANES):
            rows = np.flatnonzero(prefix[:, col] & (HOLD_START | HOLD_END))
            for r in rows.tolist():
                val = int(prefix[r, col])
                if val & int(HOLD_END):
                    holding[col] = False
                if val & int(HOLD_START):
                    holding[col] = True
                    kind[col] = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT
    return holding, kind


def rasterize_window(
    ev: ChartEvents,
    start_ms: float,
    end_ms: float,
    *,
    frame_ms: float = FRAME_MS,
    n_frames: int | None = None,
) -> TimeGridSample:
    """Rasterize `[start_ms, end_ms)` of `ev` onto a uniform `frame_ms` canonical grid.

    If `n_frames` is given, the window spans `[start_ms, start_ms + n_frames * frame_ms)`
    and `end_ms` is overridden to match that exact duration.

    Coincident HOLD_END|HOLD_START events set HOLD_KIND multi-hot for both the ending
    and the starting hold kinds on that frame.
    """
    if start_ms < 0.0:
        raise ValueError(f"start_ms must be >= 0, got {start_ms}")
    if frame_ms <= 0.0:
        raise ValueError(f"frame_ms must be > 0, got {frame_ms}")
    if n_frames is not None:
        if n_frames <= 0:
            raise ValueError(f"n_frames must be positive, got {n_frames}")
        t_len = int(n_frames)
        actual_end_ms = float(start_ms + t_len * frame_ms)
    else:
        if end_ms <= start_ms:
            raise ValueError(f"end_ms ({end_ms}) must be > start_ms ({start_ms})")
        t_len = max(1, int(math.ceil((end_ms - start_ms) / frame_ms)))
        actual_end_ms = float(end_ms)

    # Frame center/start timestamps for exact rhythm/BPM evaluation.
    frame_times = start_ms + np.arange(t_len, dtype=np.float64) * frame_ms
    frame_beats, frame_bpms = beat_and_bpm_at_times(ev.bpm_beats, ev.bpm_values, frame_times)

    rhythm = np.empty((t_len, RHYTHM_CHANNELS), dtype=np.float32)
    rhythm[:, 0] = np.log(frame_bpms / 150.0).astype(np.float32)
    rhythm[:, 1] = (frame_bpms * frame_ms / 60_000.0).astype(np.float32)
    beat_angle = 2.0 * np.pi * np.mod(frame_beats, 1.0)
    bar_angle = 2.0 * np.pi * (np.mod(frame_beats, BEATS_PER_BAR) / BEATS_PER_BAR)
    rhythm[:, 2] = np.sin(beat_angle).astype(np.float32)
    rhythm[:, 3] = np.cos(beat_angle).astype(np.float32)
    rhythm[:, 4] = np.sin(bar_angle).astype(np.float32)
    rhythm[:, 5] = np.cos(bar_angle).astype(np.float32)

    hands = (
        np.zeros((t_len, HAND_LANES, LANE_CHANNELS), dtype=np.float32),
        np.zeros((t_len, HAND_LANES, LANE_CHANNELS), dtype=np.float32),
    )
    has_offset = (
        np.zeros((t_len, HAND_LANES), dtype=bool),
        np.zeros((t_len, HAND_LANES), dtype=bool),
    )

    holding, open_kind = _initial_hold_state(ev, start_ms)
    # Track where an open hold started in frame coordinates (-1 means active before frame 0).
    hold_from_frame = [-1 if h else -2 for h in holding]

    lo = int(np.searchsorted(ev.times_ms, start_ms, side="left")) if len(ev) > 0 else 0
    hi = int(np.searchsorted(ev.times_ms, actual_end_ms, side="left")) if len(ev) > 0 else 0

    if hi > lo:
        win_lanes = ev.lanes[lo:hi]
        win_times = ev.times_ms[lo:hi]
        win_frames = np.floor((win_times - start_ms) / frame_ms).astype(np.int64)
        win_frames = np.clip(win_frames, 0, t_len - 1)
        win_offsets = np.clip((win_times - (start_ms + win_frames * frame_ms)) / frame_ms, 0.0, 1.0 - 1e-6)

        for raw_col in range(RAW_DP_LANES):
            hand_idx, canon_col = _RAW_TO_CANONICAL[raw_col]
            grid = hands[hand_idx]
            offset_set = has_offset[hand_idx]
            col_bytes = win_lanes[:, raw_col]
            active_rows = np.flatnonzero(col_bytes & (TAP | HOLD_START | HOLD_END))

            for r in active_rows.tolist():
                val = int(col_bytes[r])
                f = int(win_frames[r])
                off = float(win_offsets[r])

                if val & int(TAP):
                    grid[f, canon_col, CH_TAP] = 1.0
                    if not offset_set[f, canon_col]:
                        grid[f, canon_col, CH_SUB_OFFSET] = off
                        offset_set[f, canon_col] = True

                if val & int(HOLD_END):
                    if holding[raw_col]:
                        k = open_kind[raw_col]
                        fill_start = 0 if hold_from_frame[raw_col] < 0 else hold_from_frame[raw_col] + 1
                        if fill_start < f:
                            grid[fill_start:f, canon_col, CH_HOLD_ACTIVE] = 1.0
                            grid[fill_start:f, canon_col, CH_HOLD_KIND_START + k] = 1.0
                        grid[f, canon_col, CH_HOLD_END] = 1.0
                        grid[f, canon_col, CH_HOLD_KIND_START + k] = 1.0
                        if not offset_set[f, canon_col]:
                            grid[f, canon_col, CH_SUB_OFFSET] = off
                            offset_set[f, canon_col] = True
                        holding[raw_col] = False
                        hold_from_frame[raw_col] = -2

                if val & int(HOLD_START):
                    k_new = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT
                    grid[f, canon_col, CH_HOLD_START] = 1.0
                    grid[f, canon_col, CH_HOLD_KIND_START + k_new] = 1.0
                    # Onset timing takes priority over a coincident release offset.
                    grid[f, canon_col, CH_SUB_OFFSET] = off
                    offset_set[f, canon_col] = True
                    holding[raw_col] = True
                    open_kind[raw_col] = k_new
                    hold_from_frame[raw_col] = f

    # Fill remaining active holds that continue past the end of this window.
    for raw_col in range(RAW_DP_LANES):
        if holding[raw_col]:
            hand_idx, canon_col = _RAW_TO_CANONICAL[raw_col]
            grid = hands[hand_idx]
            k = open_kind[raw_col]
            fill_start = 0 if hold_from_frame[raw_col] < 0 else hold_from_frame[raw_col] + 1
            if fill_start < t_len:
                grid[fill_start:t_len, canon_col, CH_HOLD_ACTIVE] = 1.0
                grid[fill_start:t_len, canon_col, CH_HOLD_KIND_START + k] = 1.0

    end_beats, _ = beat_and_bpm_at_times(ev.bpm_beats, ev.bpm_values, np.asarray([actual_end_ms]))
    return TimeGridSample(
        chart_id=ev.chart_id,
        start_ms=float(start_ms),
        end_ms=actual_end_ms,
        start_beat=float(frame_beats[0]),
        end_beat=float(end_beats[0]),
        frame_ms=float(frame_ms),
        hand_1p=hands[0],
        hand_2p=hands[1],
        rhythm=rhythm,
    )


def extract_bar_passages(
    ev: ChartEvents,
    *,
    chart_idx: int = -1,
    source: str = "",
    song_group_id: str = "",
    bars: int = PASSAGE_BARS,
    stride_bars: int = 2,
    min_events: int = 8,
) -> list[PassageSpec]:
    """Slice a chart into bar-aligned passages of `bars` bars (default 4 bars = 16 beats)."""
    if bars <= 0 or stride_bars <= 0:
        raise ValueError("bars and stride_bars must be positive")
    if len(ev) == 0:
        return []

    win_beats = float(bars * BEATS_PER_BAR)
    step_beats = float(stride_bars * BEATS_PER_BAR)
    max_beat = float(ev.beats[-1])

    first_bar = math.floor(float(ev.beats[0]) / BEATS_PER_BAR)
    start_beat = max(0.0, float(first_bar * BEATS_PER_BAR))
    passages: list[PassageSpec] = []

    # Half-open [start_ms, end_ms) matches rasterize_window; stop only when end_beat > max_beat
    # so events sitting exactly on a bar boundary (and beat-0 charts) are covered cleanly.
    while start_beat <= max_beat:
        end_beat = start_beat + win_beats
        start_ms = time_at_beat(ev, start_beat)
        end_ms = time_at_beat(ev, end_beat)
        lo = int(np.searchsorted(ev.times_ms, start_ms, side="left"))
        hi = int(np.searchsorted(ev.times_ms, end_ms, side="left"))
        if hi > lo:
            onset_mask = ((ev.lanes[lo:hi] & (TAP | HOLD_START | HOLD_END)) != 0).any(axis=1)
            n_active = int(onset_mask.sum())
        else:
            n_active = 0
        if n_active >= min_events:
            passages.append(
                PassageSpec(
                    chart_id=ev.chart_id,
                    chart_idx=chart_idx,
                    source=source,
                    start_beat=start_beat,
                    end_beat=end_beat,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    start_event_idx=lo,
                    end_event_idx=hi,
                    n_active_events=n_active,
                    song_group_id=song_group_id,
                )
            )
        start_beat += step_beats
        if end_beat > max_beat:
            break

    return passages


def sample_random_crop(
    ev: ChartEvents,
    rng: np.random.Generator,
    *,
    n_frames: int = CROP_FRAMES,
    frame_ms: float = FRAME_MS,
) -> TimeGridSample:
    """Sample a fixed-length random physical-time crop (default 16.0 s = 1600 frames)."""
    crop_ms = float(n_frames * frame_ms)
    if len(ev) == 0:
        return rasterize_window(ev, 0.0, crop_ms, frame_ms=frame_ms, n_frames=n_frames)

    first_ms = float(ev.times_ms[0])
    last_ms = float(ev.times_ms[-1])
    if last_ms <= crop_ms:
        start_ms = 0.0
    else:
        lo_ms = max(0.0, first_ms - 0.1 * crop_ms)
        hi_ms = max(lo_ms, last_ms - 0.9 * crop_ms)
        start_ms = float(rng.uniform(lo_ms, hi_ms)) if hi_ms > lo_ms else lo_ms

    return rasterize_window(ev, start_ms, start_ms + crop_ms, frame_ms=frame_ms, n_frames=n_frames)


def pad_grid_batch(
    samples: list[TimeGridSample],
    *,
    multiple_of: int = TOKEN_STRIDE,
) -> dict[str, np.ndarray]:
    """Pad variable-length TimeGridSamples to a common length divisible by `multiple_of`."""
    if not samples:
        raise ValueError("samples must be non-empty")
    max_t = max(s.n_frames for s in samples)
    t_pad = int(math.ceil(max_t / multiple_of) * multiple_of)
    b = len(samples)

    hand_1p = np.zeros((b, t_pad, HAND_FLAT_CHANNELS), dtype=np.float32)
    hand_2p = np.zeros((b, t_pad, HAND_FLAT_CHANNELS), dtype=np.float32)
    rhythm = np.zeros((b, t_pad, RHYTHM_CHANNELS), dtype=np.float32)
    frame_mask = np.zeros((b, t_pad), dtype=bool)
    token_mask = np.zeros((b, t_pad // multiple_of), dtype=bool)

    for i, s in enumerate(samples):
        n = s.n_frames
        hand_1p[i, :n] = s.hand_flat(0)
        hand_2p[i, :n] = s.hand_flat(1)
        rhythm[i, :n] = s.rhythm
        frame_mask[i, :n] = True
        n_tok = max(1, int(math.ceil(n / multiple_of)))
        token_mask[i, :n_tok] = True

    return {
        "hand_1p": hand_1p,
        "hand_2p": hand_2p,
        "rhythm": rhythm,
        "frame_mask": frame_mask,
        "token_mask": token_mask,
    }


def mirror_sample(sample: TimeGridSample) -> TimeGridSample:
    """Return a copy of `sample` with 1P and 2P canonical hand grids swapped."""
    return TimeGridSample(
        chart_id=sample.chart_id,
        start_ms=sample.start_ms,
        end_ms=sample.end_ms,
        start_beat=sample.start_beat,
        end_beat=sample.end_beat,
        frame_ms=sample.frame_ms,
        hand_1p=sample.hand_2p.copy(),
        hand_2p=sample.hand_1p.copy(),
        rhythm=sample.rhythm.copy(),
    )


def raw_hand_columns(side: int) -> np.ndarray:
    """Expose canonical raw-column order from corpus for side 0 (1P) or 1 (2P)."""
    if side not in (0, 1):
        raise ValueError(f"side must be 0 or 1, got {side!r}")
    return HAND_COLUMNS[side]
