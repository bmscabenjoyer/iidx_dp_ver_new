"""Bar-snapped, mirror-invariant two-hand DP chart segmentation over Stage 2 fusion.

Splits full-length IIDX DP charts into musically and mechanically coherent
variable-length segments (typically 2-8 bars; multi-unit active segments are
capped at 16 s, while rare indivisible >16 s units fall back to overlapped
window encoding) without exceeding Stage 1/2's 16.0 s training horizon:

1. Build atomic units snapped to 1-bar (4-beat) boundaries while preserving
   significant BPM-change (soflan) and hold-free long-rest boundaries.
2. Extract dense per-event Stage 1 (`H3`) and Stage 2 (`DPFusionModel`) features
   across the full chart via 50%-overlapped 16.0 s sliding windows, stitching only
   each window's well-contextualized center interval.
3. Aggregate mirror-invariant multi-axis features per atomic unit (`hand_pattern`,
   `dp_coord`, `dp_explicit`, and physical `intensity`) and find the exact globally
   optimal partition via O(M * K_max) dynamic programming.
4. Encode the resulting variable-length active segments directly with
   `DPFusionModel` + `DPReadoutCalibrator`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import torch

from iidx_dp.corpus import (
    HAND_COLUMNS,
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
    time_at_beat,
)
from iidx_dp.beat_time import event_bounds_ms, resolve_beat_boundary
from iidx_dp.dp_masking import DPInputs, extract_dp_window, mask_dp
from iidx_dp.dp_model import DPFusionModel
from iidx_dp.dp_readout import (
    DP_COORD_LAYERS,
    DPReadoutCalibrator,
    SeqPair,
    dp_explicit_features,
    extract_dp_sequences,
)
from iidx_dp.hand_masking import HandCrop, TapConflictError, TiedTimestampError
from iidx_dp.hand_readout import _l2_normalize

SegmentationReason = Literal["start", "rest", "bpm", "pattern", "coord", "hold", "sync", "density"]


@dataclass(frozen=True)
class SegmentationConfig:
    """Configuration for bar-snapped DP chart segmentation."""

    beats_per_bar: float = 4.0
    min_unit_beats: float = 1.0
    bpm_split_log_thresh: float = 0.05
    bpm_major_log_thresh: float = 0.20
    rest_gap_ms: float = 1500.0
    window_ms: float = 16_000.0
    stride_ms: float = 8_000.0
    min_segment_beats: float = 4.0
    preferred_min_beats: float = 8.0
    max_segment_beats: float = 32.0
    max_segment_ms: float = 16_000.0
    split_penalty: float = 0.70
    short_segment_penalty: float = 0.35
    bpm_major_penalty_scale: float = 0.20
    weight_hand_pattern: float = 0.35
    weight_dp_coord: float = 0.30
    weight_dp_explicit: float = 0.20
    weight_intensity: float = 0.15
    coord_layer: str = "final"

    def __post_init__(self) -> None:
        if self.beats_per_bar <= 0 or self.min_unit_beats <= 0:
            raise ValueError("beats_per_bar and min_unit_beats must be positive")
        if self.window_ms <= 0 or not (0 < self.stride_ms <= self.window_ms):
            raise ValueError("require 0 < stride_ms <= window_ms")
        if self.min_segment_beats <= 0 or self.max_segment_beats < self.min_segment_beats:
            raise ValueError("invalid min/max_segment_beats")
        if self.max_segment_ms <= 0 or self.rest_gap_ms <= 0:
            raise ValueError("max_segment_ms and rest_gap_ms must be positive")
        if self.split_penalty < 0 or self.short_segment_penalty < 0:
            raise ValueError("penalties must be non-negative")
        if not (0.0 <= self.bpm_major_penalty_scale <= 1.0):
            raise ValueError("bpm_major_penalty_scale must be in [0, 1]")
        if self.coord_layer not in DP_COORD_LAYERS:
            raise ValueError(f"coord_layer must be one of {DP_COORD_LAYERS}")
        weights = (
            self.weight_hand_pattern,
            self.weight_dp_coord,
            self.weight_dp_explicit,
            self.weight_intensity,
        )
        if min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("axis weights must be non-negative with positive sum")


@dataclass(frozen=True)
class AtomicUnit:
    """One indivisible segmentation unit (normally 1 bar, or split at BPM/rest)."""

    index: int
    start_beat: float
    end_beat: float
    start_ms: float
    end_ms: float
    n_events: int
    has_hold: bool
    is_rest: bool
    eff_bpm: float
    start_is_bar: bool
    start_bpm_log_jump: float
    start_event_idx: int = 0
    end_event_idx: int = 0


@dataclass(frozen=True)
class FullChartSequences:
    """Stitched full-chart Stage 1 (`H3`) and Stage 2 (`DPFusion`) event streams."""

    raw_idx_1p: np.ndarray  # (N1,) int64 indices into ev.times_ms
    raw_idx_2p: np.ndarray  # (N2,) int64 indices into ev.times_ms
    times_1p: np.ndarray  # (N1,) float64 physical ms
    times_2p: np.ndarray  # (N2,) float64 physical ms
    hand_1p: np.ndarray  # (N1, C_h) float32
    hand_2p: np.ndarray  # (N2, C_h) float32
    coord_1p: np.ndarray  # (N1, C_d) float32
    coord_2p: np.ndarray  # (N2, C_d) float32


@dataclass(frozen=True)
class UnitFeatures:
    """Per-unit mirror-invariant combined feature vector and named axis slices."""

    combined: np.ndarray  # (M, D_total) float64 weighted feature rows
    slices: dict[str, slice]
    explicit_raw: np.ndarray  # (M, 24) float32
    events_per_sec: np.ndarray  # (M,) float64


@dataclass(frozen=True)
class ChartSegment:
    """One segmented chart passage with explicit beat/ms bounds and split metadata."""

    segment_index: int
    unit_start: int
    unit_end: int
    start_beat: float
    end_beat: float
    start_ms: float
    end_ms: float
    n_events: int
    events_per_sec: float
    eff_bpm: float
    has_hold: bool
    is_rest: bool
    split_reason: SegmentationReason
    boundary_score: float
    axis_deltas: dict[str, float]
    start_event_idx: int = 0
    end_event_idx: int = 0

    @property
    def n_bars(self) -> float:
        return (self.end_beat - self.start_beat) / 4.0

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms


def _symmetric(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate((0.5 * (a + b), np.abs(a - b)))


def _safe_unmasked_dp(crop_1p: HandCrop, crop_2p: HandCrop) -> DPInputs:
    """Build unmasked DPInputs, resolving rare tap-on-hold conflicts if present."""
    try:
        return mask_dp(crop_1p, crop_2p, target_side=-1, task="none").inputs
    except TapConflictError:
        cleaned: list[HandCrop] = []
        for crop in (crop_1p, crop_2p):
            available = ~crop.holds.any(axis=-1)
            taps = np.where(available, crop.taps, np.float32(0.0)).astype(np.float32)
            cleaned.append(
                HandCrop(
                    crop.times_ms,
                    taps,
                    crop.holds,
                    crop.active_hold_at_start,
                    crop.duration_ms,
                )
            )
        return mask_dp(cleaned[0], cleaned[1], target_side=-1, task="none").inputs


def _find_long_rest_intervals(
    ev: ChartEvents, start_beat: float, end_beat: float, rest_gap_ms: float
) -> list[tuple[float, float]]:
    """Return `(rest_start_beat, rest_end_beat)` pairs for hold-free silences >= rest_gap_ms."""
    if len(ev) < 2:
        return []
    holding = np.array(
        [bool(int(ev.active_at_start[c]) & int(HOLD_ACTIVE)) for c in range(RAW_DP_LANES)],
        dtype=bool,
    )
    active_mask = ((ev.lanes & (TAP | HOLD_START | HOLD_END)) != 0).any(axis=1)
    active_rows = np.flatnonzero(active_mask)
    if len(active_rows) < 2:
        return []

    rests: list[tuple[float, float]] = []
    prev_r: int | None = None
    for r in active_rows.tolist():
        if prev_r is not None and not holding.any():
            dt_ms = float(ev.times_ms[r] - ev.times_ms[prev_r])
            if dt_ms >= rest_gap_ms:
                b_prev = float(ev.beats[prev_r])
                b_next = float(ev.beats[r])
                # Advance rest start strictly past the preceding note so it stays outside the rest.
                b_enter = min(b_next, math.floor(b_prev + 1e-9) + 1.0)
                if b_enter > start_beat and b_next < end_beat and b_next > b_enter:
                    if time_at_beat(ev, b_next) - time_at_beat(ev, b_enter) >= rest_gap_ms:
                        rests.append((b_enter, b_next))
        row = ev.lanes[r]
        ends = (row & int(HOLD_END)) != 0
        starts = (row & int(HOLD_START)) != 0
        holding = (holding & ~ends) | starts
        prev_r = r
    return rests


def build_atomic_units(
    ev: ChartEvents, cfg: SegmentationConfig = SegmentationConfig()
) -> list[AtomicUnit]:
    """Partition `ev` into bar-snapped atomic units plus BPM-change and long-rest splits."""
    has_initial_hold = bool((ev.active_at_start & int(HOLD_ACTIVE)).any())
    if len(ev) == 0 and not has_initial_hold:
        return []

    bpb = cfg.beats_per_bar
    if len(ev) == 0:
        start_beat = 0.0
        end_beat = bpb
    else:
        first_beat = float(ev.beats[0])
        last_beat = float(ev.beats[-1])
        start_beat = max(0.0, math.floor(first_beat / bpb) * bpb)
        if last_beat >= 0.0:
            end_beat = max(start_beat + bpb, (math.floor(last_beat / bpb) + 1.0) * bpb)
        else:
            end_beat = start_beat + bpb

    n_bars = int(round((end_beat - start_beat) / bpb))
    boundaries: list[float] = [start_beat + k * bpb for k in range(n_bars + 1)]
    bar_set = {round(b, 6) for b in boundaries}
    bpm_jumps: dict[float, float] = {}

    def _insert_or_tag(beat: float, *, bpm_jump: float = 0.0) -> None:
        if not (start_beat < beat < end_beat):
            return
        nearest = min(boundaries, key=lambda x: abs(x - beat))
        if abs(nearest - beat) < cfg.min_unit_beats - 1e-6:
            if bpm_jump > 0.0:
                key = round(nearest, 6)
                bpm_jumps[key] = max(bpm_jumps.get(key, 0.0), bpm_jump)
            return
        boundaries.append(beat)
        boundaries.sort()
        if bpm_jump > 0.0:
            key = round(beat, 6)
            bpm_jumps[key] = max(bpm_jumps.get(key, 0.0), bpm_jump)

    # Candidate splits at meaningful BPM changes (soflan).
    if len(ev.bpm_beats) > 1:
        prev_bpm = float(ev.bpm_values[0])
        for sb, sv in zip(ev.bpm_beats.tolist(), ev.bpm_values.tolist()):
            sv_f = float(sv)
            jump = abs(math.log(sv_f / prev_bpm)) if prev_bpm > 0 else 0.0
            if jump >= cfg.bpm_split_log_thresh:
                _insert_or_tag(float(sb), bpm_jump=jump)
            prev_bpm = sv_f

    # Candidate splits around hold-free long rests.
    for b_enter, b_exit in _find_long_rest_intervals(ev, start_beat, end_beat, cfg.rest_gap_ms):
        _insert_or_tag(b_enter)
        _insert_or_tag(b_exit)

    units: list[AtomicUnit] = []
    for b0, b1 in zip(boundaries[:-1], boundaries[1:]):
        bound0 = resolve_beat_boundary(ev, float(b0))
        bound1 = resolve_beat_boundary(ev, float(b1))
        t0 = bound0.time_ms
        t1 = bound1.time_ms
        if t1 <= t0:
            continue
        c1, c2 = extract_dp_window(ev, t0, t1)
        n_events = int(bound1.event_idx - bound0.event_idx)
        has_hold = bool(
            c1.holds.any()
            or c2.holds.any()
            or c1.active_hold_at_start.any()
            or c2.active_hold_at_start.any()
        )
        eff_bpm = 60_000.0 * (b1 - b0) / max(t1 - t0, 1e-6)
        b0_key = round(b0, 6)
        units.append(
            AtomicUnit(
                index=len(units),
                start_beat=float(b0),
                end_beat=float(b1),
                start_ms=float(t0),
                end_ms=float(t1),
                n_events=n_events,
                has_hold=has_hold,
                is_rest=(n_events == 0) and (not has_hold),
                eff_bpm=float(eff_bpm),
                start_is_bar=(b0_key in bar_set),
                start_bpm_log_jump=float(bpm_jumps.get(b0_key, 0.0)),
                start_event_idx=int(bound0.event_idx),
                end_event_idx=int(bound1.event_idx),
            )
        )
    # Drop trailing empty bars created solely by float rounding of a final on-bar note.
    while len(units) > 1 and units[-1].is_rest:
        units.pop()
    return units


def _active_side_indices(ev: ChartEvents, side: int, lo: int, hi: int) -> np.ndarray:
    cols = HAND_COLUMNS[side]
    hand_slice = ev.lanes[lo:hi, cols]
    active = ((hand_slice & (TAP | HOLD_START | HOLD_END)) != 0).any(axis=1)
    return np.flatnonzero(active) + lo


def _sliding_windows(
    total_start: float, total_end: float, window_ms: float, stride_ms: float
) -> list[tuple[float, float, float, float]]:
    """Return `(win_start, win_end, keep_start, keep_end)` tuples partitioning `[total_start, total_end)`."""
    if total_end - total_start <= window_ms:
        return [(total_start, total_end, total_start, total_end)]

    starts = [total_start]
    while starts[-1] + window_ms < total_end:
        nxt = min(starts[-1] + stride_ms, total_end - window_ms)
        if nxt <= starts[-1]:
            break
        starts.append(nxt)

    centers = [s + 0.5 * window_ms for s in starts]
    windows: list[tuple[float, float, float, float]] = []
    for k, s in enumerate(starts):
        is_last = k == len(starts) - 1
        w_end = total_end if is_last else min(s + window_ms, total_end)
        keep_start = total_start if k == 0 else 0.5 * (centers[k - 1] + centers[k])
        keep_end = total_end if is_last else 0.5 * (centers[k] + centers[k + 1])
        windows.append((s, w_end, keep_start, keep_end))
    return windows


@torch.inference_mode()
def extract_full_chart_sequences(
    model: DPFusionModel,
    ev: ChartEvents,
    *,
    start_ms: float,
    end_ms: float,
    coord_layer: str = "final",
    window_ms: float = 16_000.0,
    stride_ms: float = 8_000.0,
    batch_size: int = 32,
) -> FullChartSequences:
    """Encode `[start_ms, end_ms)` via overlapped `window_ms` windows, stitching center intervals."""
    if end_ms <= start_ms:
        raise ValueError("end_ms must be > start_ms")
    if coord_layer not in DP_COORD_LAYERS:
        raise ValueError(f"unknown coord_layer {coord_layer!r}")

    full_lo, full_hi = event_bounds_ms(ev, start_ms, end_ms)
    raw_1p = _active_side_indices(ev, 0, full_lo, full_hi).astype(np.int64, copy=False)
    raw_2p = _active_side_indices(ev, 1, full_lo, full_hi).astype(np.int64, copy=False)
    times_1p = ev.times_ms[raw_1p].astype(np.float64, copy=True)
    times_2p = ev.times_ms[raw_2p].astype(np.float64, copy=True)

    c_hand = int(model.hand_encoder.placement.in_features)
    c_dp = int(model.tap_head.in_features)
    hand_1p = np.zeros((len(raw_1p), c_hand), dtype=np.float32)
    hand_2p = np.zeros((len(raw_2p), c_hand), dtype=np.float32)
    coord_1p = np.zeros((len(raw_1p), c_dp), dtype=np.float32)
    coord_2p = np.zeros((len(raw_2p), c_dp), dtype=np.float32)
    if len(raw_1p) == 0 and len(raw_2p) == 0:
        return FullChartSequences(
            raw_1p, raw_2p, times_1p, times_2p, hand_1p, hand_2p, coord_1p, coord_2p
        )

    windows = _sliding_windows(start_ms, end_ms, window_ms, stride_ms)
    dp_rows: list[DPInputs] = []
    win_bounds: list[tuple[int, int, int, int, float, float]] = []
    for w_start, w_end, k_start, k_end in windows:
        c1, c2 = extract_dp_window(ev, w_start, w_end)
        dp_rows.append(_safe_unmasked_dp(c1, c2))
        w_lo, w_hi = event_bounds_ms(ev, w_start, w_end)
        p1_lo = int(np.searchsorted(raw_1p, w_lo, side="left"))
        p1_hi = int(np.searchsorted(raw_1p, w_hi, side="left"))
        p2_lo = int(np.searchsorted(raw_2p, w_lo, side="left"))
        p2_hi = int(np.searchsorted(raw_2p, w_hi, side="left"))
        if (p1_hi - p1_lo) != len(c1.taps) or (p2_hi - p2_lo) != len(c2.taps):
            raise RuntimeError("Sliding window event alignment mismatch")
        win_bounds.append((p1_lo, p1_hi, p2_lo, p2_hi, k_start, k_end))

    hand_pairs, coord_pairs = extract_dp_sequences(
        model, dp_rows, coord_layer=coord_layer, batch_size=batch_size
    )

    filled_1p = np.zeros(len(raw_1p), dtype=bool)
    filled_2p = np.zeros(len(raw_2p), dtype=bool)
    for (h1, h2), (d1, d2), (p1_lo, p1_hi, p2_lo, p2_hi, k_start, k_end) in zip(
        hand_pairs, coord_pairs, win_bounds
    ):
        for p_lo, p_hi, times, h_src, d_src, h_dst, d_dst, filled in (
            (p1_lo, p1_hi, times_1p, h1, d1, hand_1p, coord_1p, filled_1p),
            (p2_lo, p2_hi, times_2p, h2, d2, hand_2p, coord_2p, filled_2p),
        ):
            if p_hi <= p_lo:
                continue
            sub_t = times[p_lo:p_hi]
            keep = (sub_t >= k_start) & (sub_t < k_end)
            if keep.any():
                idx = np.flatnonzero(keep)
                h_dst[p_lo + idx] = h_src[idx]
                d_dst[p_lo + idx] = d_src[idx]
                filled[p_lo + idx] = True

    if not (filled_1p.all() and filled_2p.all()):
        raise RuntimeError("Overlapped window stitching missed chart events")

    return FullChartSequences(
        raw_1p, raw_2p, times_1p, times_2p, hand_1p, hand_2p, coord_1p, coord_2p
    )


def _unit_explicit_vector(dp: DPInputs, duration_ms: float) -> np.ndarray:
    """Compute 24-dim explicit descriptor matching `dp_explicit_features` with a >=250 ms rate floor."""
    vec = dp_explicit_features(dp).astype(np.float64, copy=True)
    # Prevent 2-note zure bars (<250 ms span) from blowing up grouped-event rate.
    times = sorted(
        float(t)
        for hand in (dp.hand_1p, dp.hand_2p)
        for t in hand.visible_times_ms.tolist()
    )
    groups: list[float] = []
    for t in times:
        if not groups or t - groups[-1] > 0.5:
            groups.append(t)
    intervals = len(groups) - 1
    if intervals > 0:
        span_s = max((groups[-1] - groups[0]) / 1000.0, min(duration_ms / 1000.0, 0.25), 0.25)
        vec[-2] = math.log1p(intervals / span_s)
    return vec.astype(np.float32)


def compute_unit_features(
    ev: ChartEvents,
    units: list[AtomicUnit],
    seqs: FullChartSequences,
    calibrator: DPReadoutCalibrator,
    cfg: SegmentationConfig = SegmentationConfig(),
) -> UnitFeatures:
    """Aggregate unbiased mirror-invariant multi-axis features for each atomic unit."""
    if calibrator.coord_layer != cfg.coord_layer:
        raise ValueError(
            f"calibrator.coord_layer ({calibrator.coord_layer!r}) != cfg.coord_layer ({cfg.coord_layer!r})"
        )
    m = len(units)
    c_hand = seqs.hand_1p.shape[1]
    c_dp = seqs.coord_1p.shape[1]
    hand_mean = calibrator.hand_calibrator.pattern_mean[:c_hand].astype(np.float64)
    # DPReadoutCalibrator stores symmetric [0.5*(a+b), |a-b|] over [mean, std, delta].
    coord_avg_mean = calibrator.coord_mean[:c_dp].astype(np.float64)
    coord_diff_mean = calibrator.coord_mean[3 * c_dp : 4 * c_dp].astype(np.float64)

    w_total = (
        cfg.weight_hand_pattern
        + cfg.weight_dp_coord
        + cfg.weight_dp_explicit
        + cfg.weight_intensity
    )
    s_pat = math.sqrt(cfg.weight_hand_pattern / w_total)
    s_coord = math.sqrt(cfg.weight_dp_coord / w_total)
    s_exp = math.sqrt(cfg.weight_dp_explicit / w_total)
    s_int = math.sqrt(cfg.weight_intensity / w_total)

    pat_mat = np.zeros((m, 2 * c_hand), dtype=np.float64)
    coord_mat = np.zeros((m, 2 * c_dp), dtype=np.float64)
    exp_mat = np.zeros((m, 24), dtype=np.float64)
    int_mat = np.zeros((m, 2), dtype=np.float64)
    exp_raw = np.zeros((m, 24), dtype=np.float32)
    ev_rate = np.zeros((m,), dtype=np.float64)

    for i, u in enumerate(units):
        dur_s = max((u.end_ms - u.start_ms) / 1000.0, 0.25)
        ev_rate[i] = u.n_events / dur_s

        c1, c2 = extract_dp_window(ev, u.start_ms, u.end_ms)
        dp_u = _safe_unmasked_dp(c1, c2)
        raw_e = _unit_explicit_vector(dp_u, u.end_ms - u.start_ms)
        exp_raw[i] = raw_e

        a1 = int(np.searchsorted(seqs.raw_idx_1p, u.start_event_idx, side="left"))
        b1 = int(np.searchsorted(seqs.raw_idx_1p, u.end_event_idx, side="left"))
        a2 = int(np.searchsorted(seqs.raw_idx_2p, u.start_event_idx, side="left"))
        b2 = int(np.searchsorted(seqs.raw_idx_2p, u.end_event_idx, side="left"))

        h1 = seqs.hand_1p[a1:b1].astype(np.float64)
        h2 = seqs.hand_2p[a2:b2].astype(np.float64)
        d1 = seqs.coord_1p[a1:b1].astype(np.float64)
        d2 = seqs.coord_2p[a2:b2].astype(np.float64)

        if len(h1) or len(h2):
            v1 = _l2_normalize(h1.mean(axis=0) - hand_mean) if len(h1) else np.zeros(c_hand)
            v2 = _l2_normalize(h2.mean(axis=0) - hand_mean) if len(h2) else np.zeros(c_hand)
            pat_mat[i] = _l2_normalize(_symmetric(v1, v2))

            m1 = d1.mean(axis=0) if len(d1) else np.zeros(c_dp)
            m2 = d2.mean(axis=0) if len(d2) else np.zeros(c_dp)
            sym_d = np.concatenate((0.5 * (m1 + m2) - coord_avg_mean, np.abs(m1 - m2) - coord_diff_mean))
            coord_mat[i] = _l2_normalize(sym_d)

        z_exp = np.clip((raw_e.astype(np.float64) - calibrator.explicit_mean) / calibrator.explicit_std, -5.0, 5.0)
        exp_mat[i] = _l2_normalize(z_exp)

        rate_z = np.clip((math.log1p(ev_rate[i]) - calibrator.rate_mean) / calibrator.rate_std, -3.0, 3.0)
        bpm_z = np.clip(math.log(max(u.eff_bpm, 1.0) / 150.0) / 0.25, -3.0, 3.0)
        int_mat[i] = np.array([0.5 * rate_z, 0.5 * bpm_z], dtype=np.float64)

    d_pat = pat_mat.shape[1]
    d_coord = coord_mat.shape[1]
    d_exp = exp_mat.shape[1]
    d_int = int_mat.shape[1]
    combined = np.concatenate(
        (s_pat * pat_mat, s_coord * coord_mat, s_exp * exp_mat, s_int * int_mat),
        axis=1,
    )
    slices = {
        "hand_pattern": slice(0, d_pat),
        "dp_coord": slice(d_pat, d_pat + d_coord),
        "dp_explicit": slice(d_pat + d_coord, d_pat + d_coord + d_exp),
        "dp_hold": slice(d_pat + d_coord, d_pat + d_coord + 16),
        "dp_sync": slice(d_pat + d_coord + 16, d_pat + d_coord + d_exp),
        "intensity": slice(d_pat + d_coord + d_exp, d_pat + d_coord + d_exp + d_int),
    }
    return UnitFeatures(combined, slices, exp_raw, ev_rate)


def _solve_active_block_dp(
    units: list[AtomicUnit],
    z: np.ndarray,
    block_start: int,
    block_end: int,
    cfg: SegmentationConfig,
) -> list[tuple[int, int]]:
    """Find globally optimal `(unit_start, unit_end)` segments inside one active block."""
    n = block_end - block_start
    if n <= 1:
        return [(block_start, block_end)]

    block_units = units[block_start:block_end]
    beats = np.array([u.end_beat - u.start_beat for u in block_units], dtype=np.float64)
    durs = np.array([u.end_ms - u.start_ms for u in block_units], dtype=np.float64)
    weights = beats / cfg.beats_per_bar  # measured in bars

    sub_z = z[block_start:block_end]  # (n, D)
    pref_w = np.concatenate(([0.0], np.cumsum(weights)))
    pref_b = np.concatenate(([0.0], np.cumsum(beats)))
    pref_ms = np.concatenate(([0.0], np.cumsum(durs)))
    pref_wz = np.vstack((np.zeros((1, sub_z.shape[1]), dtype=np.float64), np.cumsum(weights[:, None] * sub_z, axis=0)))
    pref_wz2 = np.concatenate(([0.0], np.cumsum(weights * np.sum(sub_z * sub_z, axis=1))))

    dp = np.full(n + 1, float("inf"), dtype=np.float64)
    prev = np.full(n + 1, -1, dtype=np.int64)
    dp[0] = 0.0

    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            seg_beats = float(pref_b[j] - pref_b[i])
            seg_ms = float(pref_ms[j] - pref_ms[i])
            if (j - i) > 1 and (
                seg_beats > cfg.max_segment_beats + 1e-6 or seg_ms > cfg.max_segment_ms + 1e-6
            ):
                break

            seg_w = float(pref_w[j] - pref_w[i])
            sum_wz = pref_wz[j] - pref_wz[i]
            sse = max(0.0, float(pref_wz2[j] - pref_wz2[i]) - float(np.dot(sum_wz, sum_wz)) / max(seg_w, 1e-12))

            if i == 0:
                split_pen = 0.0
            else:
                u_start = block_units[i]
                if u_start.start_bpm_log_jump >= cfg.bpm_major_log_thresh:
                    split_pen = cfg.split_penalty * cfg.bpm_major_penalty_scale
                else:
                    split_pen = cfg.split_penalty

            short_pen = 0.0
            if seg_beats < cfg.min_segment_beats - 1e-6:
                # Discourage sub-min slivers unless unavoidable (e.g. mid-bar BPM change).
                at_bpm_edge = block_units[i].start_bpm_log_jump >= cfg.bpm_split_log_thresh or (
                    j < n and block_units[j].start_bpm_log_jump >= cfg.bpm_split_log_thresh
                )
                short_pen = cfg.short_segment_penalty if at_bpm_edge else 5.0 * cfg.split_penalty
            elif seg_beats < cfg.preferred_min_beats - 1e-6:
                short_pen = cfg.short_segment_penalty

            cost = dp[i] + sse + split_pen + short_pen
            # 1e-6 tie tolerance prevents float32 mirror-matmul noise (~1e-7) from flipping exact ties.
            if cost < dp[j] - 1e-6:
                dp[j] = cost
                prev[j] = i

    spans: list[tuple[int, int]] = []
    cur = n
    while cur > 0:
        p = int(prev[cur])
        spans.append((block_start + p, block_start + cur))
        cur = p
    spans.reverse()
    return spans


def _boundary_reason(
    prev_seg_z: np.ndarray,
    cur_seg_z: np.ndarray,
    first_unit: AtomicUnit,
    prev_is_rest: bool,
    cur_is_rest: bool,
    slices: dict[str, slice],
    cfg: SegmentationConfig,
) -> tuple[SegmentationReason, float, dict[str, float]]:
    diff = cur_seg_z - prev_seg_z
    deltas = {
        "pattern": float(np.sum(diff[slices["hand_pattern"]] ** 2)),
        "coord": float(np.sum(diff[slices["dp_coord"]] ** 2)),
        "hold": float(np.sum(diff[slices["dp_hold"]] ** 2)),
        "sync": float(np.sum(diff[slices["dp_sync"]] ** 2)),
        "density": float(np.sum(diff[slices["intensity"]] ** 2)),
    }
    score = float(math.sqrt(max(0.0, sum(deltas.values()))))
    if prev_is_rest or cur_is_rest:
        return "rest", score, deltas
    if first_unit.start_bpm_log_jump >= cfg.bpm_major_log_thresh:
        return "bpm", score, deltas
    dominant = max(deltas.items(), key=lambda kv: kv[1])[0]
    return dominant, score, deltas  # type: ignore[return-value]


def segment_units_dp(
    units: list[AtomicUnit],
    features: UnitFeatures,
    cfg: SegmentationConfig = SegmentationConfig(),
) -> list[ChartSegment]:
    """Partition `units` into optimal rest and active segments with interpretable split metadata."""
    m = len(units)
    if m == 0:
        return []
    if features.combined.shape[0] != m:
        raise ValueError("features row count must match len(units)")

    # Separate long hold-free rest runs (>= rest_gap_ms) from active blocks.
    is_long_rest = np.zeros(m, dtype=bool)
    idx = 0
    while idx < m:
        if not units[idx].is_rest:
            idx += 1
            continue
        end = idx
        while end < m and units[end].is_rest:
            end += 1
        if units[end - 1].end_ms - units[idx].start_ms >= cfg.rest_gap_ms - 1e-6:
            is_long_rest[idx:end] = True
        idx = end

    raw_spans: list[tuple[int, int, bool]] = []
    idx = 0
    while idx < m:
        rest_flag = bool(is_long_rest[idx])
        end = idx
        while end < m and bool(is_long_rest[end]) == rest_flag:
            end += 1
        if rest_flag:
            raw_spans.append((idx, end, True))
        else:
            for s, e in _solve_active_block_dp(units, features.combined, idx, end, cfg):
                raw_spans.append((s, e, False))
        idx = end

    # Compute weighted mean feature vector per segment for boundary contrast reporting.
    unit_w = np.array([(u.end_beat - u.start_beat) / cfg.beats_per_bar for u in units], dtype=np.float64)
    seg_means: list[np.ndarray] = []
    for s, e, _ in raw_spans:
        w = unit_w[s:e]
        seg_means.append(np.average(features.combined[s:e], axis=0, weights=w))

    segments: list[ChartSegment] = []
    for k, (s, e, rest_flag) in enumerate(raw_spans):
        u0, u1 = units[s], units[e - 1]
        n_ev = sum(u.n_events for u in units[s:e])
        dur_ms = u1.end_ms - u0.start_ms
        beats_span = u1.end_beat - u0.start_beat
        eff_bpm = 60_000.0 * beats_span / max(dur_ms, 1e-6)
        has_hold = any(u.has_hold for u in units[s:e])
        if k == 0:
            reason: SegmentationReason = "start"
            score = 0.0
            deltas = {"pattern": 0.0, "coord": 0.0, "hold": 0.0, "sync": 0.0, "density": 0.0}
        else:
            reason, score, deltas = _boundary_reason(
                seg_means[k - 1],
                seg_means[k],
                u0,
                raw_spans[k - 1][2],
                rest_flag,
                features.slices,
                cfg,
            )
        segments.append(
            ChartSegment(
                segment_index=k,
                unit_start=s,
                unit_end=e,
                start_beat=u0.start_beat,
                end_beat=u1.end_beat,
                start_ms=u0.start_ms,
                end_ms=u1.end_ms,
                n_events=n_ev,
                events_per_sec=float(n_ev / max(dur_ms / 1000.0, 1e-3)),
                eff_bpm=float(eff_bpm),
                has_hold=has_hold,
                is_rest=rest_flag,
                split_reason=reason,
                boundary_score=score,
                axis_deltas=deltas,
                start_event_idx=u0.start_event_idx,
                end_event_idx=u1.end_event_idx,
            )
        )
    return segments


def segment_chart(
    ev: ChartEvents,
    model: DPFusionModel,
    calibrator: DPReadoutCalibrator,
    cfg: SegmentationConfig = SegmentationConfig(),
    *,
    batch_size: int = 32,
) -> tuple[list[ChartSegment], list[AtomicUnit], UnitFeatures]:
    """Run end-to-end Stage 2 two-hand segmentation on a full `ChartEvents` chart."""
    if calibrator.coord_layer != cfg.coord_layer:
        raise ValueError(
            f"calibrator.coord_layer ({calibrator.coord_layer!r}) != cfg.coord_layer ({cfg.coord_layer!r})"
        )
    units = build_atomic_units(ev, cfg)
    if not units:
        empty_feat = UnitFeatures(
            np.zeros((0, 0), dtype=np.float64), {}, np.zeros((0, 24), dtype=np.float32), np.zeros((0,), dtype=np.float64)
        )
        return [], [], empty_feat
    seqs = extract_full_chart_sequences(
        model,
        ev,
        start_ms=units[0].start_ms,
        end_ms=units[-1].end_ms,
        coord_layer=cfg.coord_layer,
        window_ms=cfg.window_ms,
        stride_ms=cfg.stride_ms,
        batch_size=batch_size,
    )
    features = compute_unit_features(ev, units, seqs, calibrator, cfg)
    segments = segment_units_dp(units, features, cfg)
    return segments, units, features


@torch.inference_mode()
def encode_segments(
    ev: ChartEvents,
    segments: list[ChartSegment],
    model: DPFusionModel,
    calibrator: DPReadoutCalibrator,
    *,
    window_ms: float = 16_000.0,
    stride_ms: float = 8_000.0,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Encode variable-length segments into L2-normalized mirror-invariant 3-axis vectors.

    Active segments <= `window_ms` are encoded directly inside the training horizon;
    rare segments > `window_ms` (e.g. extreme slow single bars) fall back to
    overlapped `window_ms` sliding-window stitching. Rest/empty segments return zeros.
    """
    n_seg = len(segments)
    c_hand = int(model.hand_encoder.placement.in_features)
    c_dp = int(model.tap_head.in_features)
    pat_dim = 2 * (len(calibrator.hand_calibrator.pattern_mean) + int(calibrator.hand_calibrator.rate_weight > 0))
    coord_dim = len(calibrator.coord_mean) + 1
    out = {
        "hand_pattern": np.zeros((n_seg, pat_dim), dtype=np.float32),
        "dp_coord": np.zeros((n_seg, coord_dim), dtype=np.float32),
        "dp_explicit": np.zeros((n_seg, 24), dtype=np.float32),
    }
    if n_seg == 0:
        return out

    direct_idx: list[int] = []
    direct_rows: list[DPInputs] = []
    long_idx: list[int] = []

    for idx, seg in enumerate(segments):
        if seg.is_rest:
            continue
        if seg.n_events == 0:
            # Sustained hold-only segment: preserve its explicit hold occupancy vector.
            if seg.has_hold:
                c1, c2 = extract_dp_window(ev, seg.start_ms, seg.end_ms)
                dp_in = _safe_unmasked_dp(c1, c2)
                exp = dp_explicit_features(dp_in).astype(np.float64)
                z = (exp - calibrator.explicit_mean) / calibrator.explicit_std
                out["dp_explicit"][idx] = _l2_normalize(z).astype(np.float32)
            continue
        if seg.duration_ms <= window_ms + 1e-6:
            c1, c2 = extract_dp_window(ev, seg.start_ms, seg.end_ms)
            try:
                dp_in = _safe_unmasked_dp(c1, c2)
            except TiedTimestampError:
                continue
            direct_idx.append(idx)
            direct_rows.append(dp_in)
        else:
            long_idx.append(idx)

    if direct_rows:
        hand_seqs, coord_seqs = extract_dp_sequences(
            model, direct_rows, coord_layer=calibrator.coord_layer, batch_size=batch_size
        )
        axes = calibrator.transform(hand_seqs, coord_seqs, direct_rows)
        for pos, seg_i in enumerate(direct_idx):
            for key in out:
                out[key][seg_i] = axes[key][pos]

    for seg_i in long_idx:
        seg = segments[seg_i]
        c1, c2 = extract_dp_window(ev, seg.start_ms, seg.end_ms)
        dp_in = _safe_unmasked_dp(c1, c2)
        seqs = extract_full_chart_sequences(
            model,
            ev,
            start_ms=seg.start_ms,
            end_ms=seg.end_ms,
            coord_layer=calibrator.coord_layer,
            window_ms=window_ms,
            stride_ms=stride_ms,
            batch_size=batch_size,
        )
        h_pair: SeqPair = (seqs.hand_1p.reshape(-1, c_hand), seqs.hand_2p.reshape(-1, c_hand))
        c_pair: SeqPair = (seqs.coord_1p.reshape(-1, c_dp), seqs.coord_2p.reshape(-1, c_dp))
        axes = calibrator.transform([h_pair], [c_pair], [dp_in])
        for key in out:
            out[key][seg_i] = axes[key][0]

    return out
