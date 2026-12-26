"""Sub-unit difficulty feature extraction and offline non-test cache builder.

Consumes `ChartEvents` + Stage 2 segmentation (`ChartSegment`, `AtomicUnit`),
subdivides slow active units (`> max_subunit_ms`) to prevent short-burst
dilution, extracts strictly segment-local side-aware frozen Stage 1/2 features
plus 40 explicit physical difficulty features (separating `CN` from `HCN`),
and caches non-test DP12 tensors (`allow_test=False` enforced structurally).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from iidx_dp.corpus import (
    HAND_COLUMNS,
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_MASK,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
    Corpus,
    slice_events,
)
from iidx_dp.beat_time import beat_and_bpm_at_times
from iidx_dp.dp_masking import extract_dp_window, unmasked_dp_inputs
from iidx_dp.dp_model import DPFusionModel
from iidx_dp.dp_readout import (
    DPReadoutCalibrator,
    extract_dp_sequences,
    fit_dp_readout_from_corpus,
)
from iidx_dp.dp_segmentation import (
    AtomicUnit,
    ChartSegment,
    SegmentationConfig,
    build_atomic_units,
    extract_full_chart_sequences,
    segment_chart,
)
from iidx_dp.eval_dp_retrieval import load_dp_model
from iidx_dp.hand_masking import TiedTimestampError

DEFAULT_MAX_SUBUNIT_MS: float = 2500.0

EXPLICIT_DIFF_NAMES: tuple[str, ...] = (
    # Density & local burst (0..6)
    "log_judged_rate_1p",
    "log_judged_rate_2p",
    "log_judged_rate_total",
    "log_peak_1s_1p",
    "log_peak_1s_2p",
    "log_peak_1s_total",
    "log_onset_group_rate",
    # Speed & local soflan (7..9)
    "log_eff_bpm_rel",
    "local_bpm_log_jump",
    "intra_unit_bpm_log_span",
    # Per-hand pattern pressure 1P (10..15)
    "mean_chord_1p",
    "heavy_chord_rate_1p",
    "jack_rate_1p",
    "fast_landing_rate_1p",
    "muri_scratch_rate_1p",
    "home_conflict_rate_1p",
    # Per-hand pattern pressure 2P (16..21)
    "mean_chord_2p",
    "heavy_chord_rate_2p",
    "jack_rate_2p",
    "fast_landing_rate_2p",
    "muri_scratch_rate_2p",
    "home_conflict_rate_2p",
    # Per-hand hold mechanics 1P (22..27) — CN (kind=0) != HCN (kind=1)
    "cn_time_frac_1p",
    "hcn_time_frac_1p",
    "hcn_mean_lanes_1p",
    "scr_hold_time_frac_1p",
    "scr_junction_rate_1p",
    "tap_during_hold_ratio_1p",
    # Per-hand hold mechanics 2P (28..33)
    "cn_time_frac_2p",
    "hcn_time_frac_2p",
    "hcn_mean_lanes_2p",
    "scr_hold_time_frac_2p",
    "scr_junction_rate_2p",
    "tap_during_hold_ratio_2p",
    # Two-hand coordination & balance (34..39)
    "sync_lt1ms_ratio",
    "zure_1_18ms_ratio",
    "async_gt18ms_ratio",
    "opp_hold_tap_ratio",
    "signed_hand_balance",
    "abs_hand_imbalance",
    # Scratch streams, jump landings, ring trills, wide-17 spans (40..53, log1p rates/counts)
    "log_scr_stream_180_1p",
    "log_scr_stream_180_2p",
    "log_scr_fast_120_1p",
    "log_scr_fast_120_2p",
    "log_peak_1s_scr_1p",
    "log_peak_1s_scr_2p",
    "log_scr_with_key_1p",
    "log_scr_with_key_2p",
    "log_jump_scr_250_1p",
    "log_jump_scr_250_2p",
    "log_ring_trill_23_1p",
    "log_ring_trill_23_2p",
    "log_wide_17_1p",
    "log_wide_17_2p",
)
EXPLICIT_DIFF_DIM: int = len(EXPLICIT_DIFF_NAMES)

# Paired (1P, 2P) feature indices for unbiased pooled scaling & mirror-invariant ablation.
EXPLICIT_PAIR_INDICES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (3, 4),
    (10, 16),
    (11, 17),
    (12, 18),
    (13, 19),
    (14, 20),
    (15, 21),
    (22, 28),
    (23, 29),
    (24, 30),
    (25, 31),
    (26, 32),
    (27, 33),
    (40, 41),
    (42, 43),
    (44, 45),
    (46, 47),
    (48, 49),
    (50, 51),
    (52, 53),
)
EXPLICIT_SIGNED_INDICES: tuple[int, ...] = (38,)


@dataclass(frozen=True)
class SubUnit:
    """One sub-unit inside a `ChartSegment` (<= max_subunit_ms when active)."""

    subunit_index: int
    segment_index: int
    start_event_idx: int
    end_event_idx: int
    segment_start_event_idx: int
    start_beat: float
    end_beat: float
    start_ms: float
    end_ms: float
    eff_bpm: float
    local_bpm_log_jump: float
    is_rest: bool
    n_judged: float
    duration_s: float
    hcn_lane_s: float
    cn_lane_s: float


@dataclass(frozen=True)
class ChartDifficultyCache:
    """Per-chart cached side-aware sub-unit tensors, metadata, and labels."""

    chart_idx: int
    chart_id: str
    song_group_id: str
    split: str
    title: str
    diftype: str
    level: int
    labels: dict[str, float]
    segments: list[dict]
    subunit_segment_idx: np.ndarray  # (T,) int32
    subunit_start_ms: np.ndarray  # (T,) float32
    subunit_end_ms: np.ndarray  # (T,) float32
    subunit_start_beat: np.ndarray  # (T,) float32
    subunit_end_beat: np.ndarray  # (T,) float32
    h_1p: np.ndarray  # (T, C_h) float32
    h_2p: np.ndarray  # (T, C_h) float32
    d_1p: np.ndarray  # (T, 2*C_d) float32 ([mean, std])
    d_2p: np.ndarray  # (T, 2*C_d) float32 ([mean, std])
    has_ev_1p: np.ndarray  # (T,) bool
    has_ev_2p: np.ndarray  # (T,) bool
    x_exp: np.ndarray  # (T, 40) float32
    n_judged: np.ndarray  # (T,) float32
    duration_s: np.ndarray  # (T,) float32
    hcn_lane_s: np.ndarray  # (T,) float32
    cn_lane_s: np.ndarray  # (T,) float32
    is_rest: np.ndarray  # (T,) bool
    chart_total_judged: float
    slow_read_log: np.ndarray | None = None  # (T,) float32: max(0, log(chart_bpm_max / eff_bpm))
    no_rest_bpm_jump: np.ndarray | None = None  # (T,) float32: |Δlog BPM| >= 0.25 with <800ms gap


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _integrate_window_holds(
    sub_ev: ChartEvents, start_ms: float, end_ms: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate active hold durations over `[start_ms, end_ms)` per raw lane (16,).

    Returns `(cn_s, hcn_s, scr_s, any_key_kind_s, any_hold_at_row)`:
    - `cn_s` `(16,)`: active CN (`HOLD_KIND == 0`) seconds per lane
    - `hcn_s` `(16,)`: active HCN (`HOLD_KIND == 1`) seconds per lane
    - `scr_s` `(16,)`: active BSS/MSS (`HOLD_KIND in {2, 3}`) seconds per lane
    - `any_key_kind_s` `(2, 2)`: union-of-keys seconds per `(side, kind in {CN, HCN})`
      where at least one key on that hand is actively held
    - `any_hold_at_row` `(N, 16)` bool: whether each lane is held at each event row.
    """
    n_rows = len(sub_ev)
    # Track exact active hold kind per lane: -1 = none, 0=CN, 1=HCN, 2=BSS, 3=MSS.
    open_kind = np.full(RAW_DP_LANES, -1, dtype=np.int8)
    for col in range(RAW_DP_LANES):
        val = int(sub_ev.active_at_start[col])
        if val & int(HOLD_ACTIVE):
            open_kind[col] = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT

    kind_ms = np.zeros((4, RAW_DP_LANES), dtype=np.float64)
    any_key_ms = np.zeros((2, 2), dtype=np.float64)  # (side, kind 0=CN / 1=HCN)
    any_hold_at_row = np.zeros((n_rows, RAW_DP_LANES), dtype=bool)
    key_cols_by_side = (HAND_COLUMNS[0][1:], HAND_COLUMNS[1][1:])
    prev_t = start_ms

    def _accum_dt(dt: float) -> None:
        if dt <= 0.0:
            return
        for col in range(RAW_DP_LANES):
            k = int(open_kind[col])
            if k >= 0:
                kind_ms[k, col] += dt
        for side in (0, 1):
            sk = open_kind[key_cols_by_side[side]]
            if (sk == 0).any():
                any_key_ms[side, 0] += dt
            if (sk == 1).any():
                any_key_ms[side, 1] += dt

    for r in range(n_rows):
        t_r = min(max(float(sub_ev.times_ms[r]), prev_t), end_ms)
        _accum_dt(t_r - prev_t)
        row = sub_ev.lanes[r]
        for col in range(RAW_DP_LANES):
            val = int(row[col])
            is_end = bool(val & int(HOLD_END))
            is_start = bool(val & int(HOLD_START))
            is_act = bool(val & int(HOLD_ACTIVE))
            if open_kind[col] >= 0 or is_end or is_start or is_act:
                any_hold_at_row[r, col] = True
            if is_end:
                open_kind[col] = -1
            if is_start:
                open_kind[col] = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT
        prev_t = t_r

    _accum_dt(max(0.0, end_ms - prev_t))

    cn_s = kind_ms[0] / 1000.0
    hcn_s = kind_ms[1] / 1000.0
    scr_s = (kind_ms[2] + kind_ms[3]) / 1000.0
    return cn_s, hcn_s, scr_s, any_key_ms / 1000.0, any_hold_at_row


def _count_judged_events(lanes: np.ndarray) -> tuple[float, float, float]:
    """Count gauge-affecting judgments (`TAP`, `HOLD_START`, `HOLD_END`) for `(1P, 2P, total)`."""
    if len(lanes) == 0:
        return 0.0, 0.0, 0.0
    n_tap = (lanes & int(TAP)) != 0
    n_hs = (lanes & int(HOLD_START)) != 0
    n_he = (lanes & int(HOLD_END)) != 0
    per_cell = n_tap.astype(np.int32) + n_hs.astype(np.int32) + n_he.astype(np.int32)
    j1 = float(per_cell[:, HAND_COLUMNS[0]].sum())
    j2 = float(per_cell[:, HAND_COLUMNS[1]].sum())
    return j1, j2, j1 + j2


def _peak_1s_judged(times_ms: np.ndarray, weights: np.ndarray) -> float:
    """Exact max judged count inside any `[t, t + 1000 ms]` window via two pointers."""
    n = len(times_ms)
    if n == 0:
        return 0.0
    best = 0.0
    cur = 0.0
    left = 0
    for right in range(n):
        cur += float(weights[right])
        t_r = float(times_ms[right])
        while left <= right and t_r - float(times_ms[left]) > 1000.0 + 1e-9:
            cur -= float(weights[left])
            left += 1
        if cur > best:
            best = cur
    return best


def _intra_unit_bpm_log_span(ev: ChartEvents, start_beat: float, end_beat: float) -> float:
    """Log ratio `log(bpm_max / bpm_min)` of BPMs active inside `[start_beat, end_beat)`."""
    if len(ev.bpm_beats) <= 1:
        return 0.0
    idx0 = max(0, int(np.searchsorted(ev.bpm_beats, start_beat, side="right")) - 1)
    idx1 = int(np.searchsorted(ev.bpm_beats, end_beat - 1e-9, side="left"))
    vals = ev.bpm_values[idx0 : max(idx0 + 1, idx1)]
    if len(vals) <= 1:
        return 0.0
    return float(math.log(max(float(vals.max()), 1e-6) / max(float(vals.min()), 1e-6)))


def build_subunits(
    ev: ChartEvents,
    segments: list[ChartSegment],
    units: list[AtomicUnit],
    *,
    max_subunit_ms: float = DEFAULT_MAX_SUBUNIT_MS,
) -> list[SubUnit]:
    """Build ordered `SubUnit`s from `ChartSegment`/`AtomicUnit`, splitting slow units > `max_subunit_ms`."""
    if max_subunit_ms <= 0:
        raise ValueError("max_subunit_ms must be positive")
    subunits: list[SubUnit] = []

    for seg in segments:
        if seg.is_rest:
            dur_s = max((seg.end_ms - seg.start_ms) / 1000.0, 1e-3)
            subunits.append(
                SubUnit(
                    subunit_index=len(subunits),
                    segment_index=seg.segment_index,
                    start_event_idx=int(seg.start_event_idx),
                    end_event_idx=int(seg.end_event_idx),
                    segment_start_event_idx=int(seg.start_event_idx),
                    start_beat=seg.start_beat,
                    end_beat=seg.end_beat,
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    eff_bpm=seg.eff_bpm,
                    local_bpm_log_jump=0.0,
                    is_rest=True,
                    n_judged=0.0,
                    duration_s=float(dur_s),
                    hcn_lane_s=0.0,
                    cn_lane_s=0.0,
                )
            )
            continue

        # Segment-local BPM-jump tracking: never inherit across a segment boundary.
        prev_eff_bpm: float | None = None
        prev_active = False
        seg_su_count = 0
        for u in units[seg.unit_start : seg.unit_end]:
            u_dur = max(u.end_ms - u.start_ms, 1e-3)
            n_parts = max(1, int(math.ceil(u_dur / max_subunit_ms)))
            for p in range(n_parts):
                if p == 0:
                    su_start_ms = float(u.start_ms)
                    su_start_ev = int(u.start_event_idx)
                    b0 = float(u.start_beat)
                else:
                    t_split = float(u.start_ms + (u_dur * p) / n_parts)
                    su_start_ms = t_split
                    su_start_ev = int(np.searchsorted(ev.times_ms, t_split, side="left"))
                    b0 = float(
                        beat_and_bpm_at_times(
                            ev.bpm_beats,
                            ev.bpm_values,
                            np.array([t_split], dtype=np.float64),
                        )[0][0]
                    )
                if p == n_parts - 1:
                    su_end_ms = float(u.end_ms)
                    su_end_ev = int(u.end_event_idx)
                    b1 = float(u.end_beat)
                else:
                    t_split = float(u.start_ms + (u_dur * (p + 1)) / n_parts)
                    su_end_ms = t_split
                    su_end_ev = int(np.searchsorted(ev.times_ms, t_split, side="left"))
                    b1 = float(
                        beat_and_bpm_at_times(
                            ev.bpm_beats,
                            ev.bpm_values,
                            np.array([t_split], dtype=np.float64),
                        )[0][0]
                    )
                dur_s = max((su_end_ms - su_start_ms) / 1000.0, 1e-3)
                eff_bpm = 60_000.0 * max(b1 - b0, 1e-6) / max(su_end_ms - su_start_ms, 1e-3)
                sub_ev = slice_events(ev, su_start_ev, su_end_ev)
                _, _, total_j = _count_judged_events(sub_ev.lanes)
                cn_s, hcn_s, scr_s, _, _ = _integrate_window_holds(
                    sub_ev, su_start_ms, su_end_ms
                )
                hcn_total = float(hcn_s.sum())
                cn_total = float(cn_s.sum())
                scr_total = float(scr_s.sum())
                is_rest = (total_j == 0.0) and (hcn_total == 0.0) and (cn_total == 0.0) and (scr_total == 0.0)

                if is_rest:
                    local_jump = 0.0
                elif seg_su_count == 0:
                    local_jump = 0.0
                else:
                    jump_prev = (
                        abs(math.log(eff_bpm / prev_eff_bpm))
                        if prev_active and prev_eff_bpm is not None and prev_eff_bpm > 0
                        else 0.0
                    )
                    jump_boundary = 0.0
                    if b0 > seg.start_beat:
                        for j in range(1, len(ev.bpm_beats)):
                            if math.isclose(
                                float(ev.bpm_beats[j]),
                                b0,
                                abs_tol=1e-9,
                                rel_tol=0.0,
                            ):
                                bpm_before = float(ev.bpm_values[j - 1])
                                bpm_after = float(ev.bpm_values[j])
                                jump_boundary = max(
                                    jump_boundary,
                                    abs(math.log(bpm_after / bpm_before)),
                                )
                    local_jump = max(jump_prev, jump_boundary)
                subunits.append(
                    SubUnit(
                        subunit_index=len(subunits),
                        segment_index=seg.segment_index,
                        start_event_idx=su_start_ev,
                        end_event_idx=su_end_ev,
                        segment_start_event_idx=int(seg.start_event_idx),
                        start_beat=float(b0),
                        end_beat=float(b1),
                        start_ms=float(su_start_ms),
                        end_ms=float(su_end_ms),
                        eff_bpm=float(eff_bpm),
                        local_bpm_log_jump=float(local_jump),
                        is_rest=is_rest,
                        n_judged=float(total_j),
                        duration_s=float(dur_s),
                        hcn_lane_s=hcn_total,
                        cn_lane_s=cn_total,
                    )
                )
                prev_eff_bpm = eff_bpm
                prev_active = not is_rest
                seg_su_count += 1

    return subunits


def _count_hand_transitions(
    times_ms: np.ndarray,
    onsets: np.ndarray,
    destination_start: int,
) -> np.ndarray:
    """Count canonical-hand transitions landing in `[destination_start, L)`.

    Returns `(n_jacks, n_fast_landings, n_scr_180, n_scr_120, n_jump_250, n_ring_23)`
    with `(6,) int64`. Only positive-duration transitions within each rule's
    inclusive threshold are counted; source rows may precede `destination_start`
    so transitions crossing sub-unit boundaries are captured.
    """
    times = np.asarray(times_ms, dtype=np.float64)
    onset_mask = np.asarray(onsets, dtype=bool)
    n_rows = len(times)
    counts = np.zeros(6, dtype=np.int64)

    def _in_window(dt: float, threshold: float) -> bool:
        return dt > 0.0 and (
            dt <= threshold
            or math.isclose(dt, threshold, abs_tol=1e-9, rel_tol=0.0)
        )

    # Same-key jacks (<=180 ms): consecutive onsets of each key, ignoring other keys.
    n_jacks = 0
    for k in range(1, 8):
        k_rows = np.flatnonzero(onset_mask[:, k])
        for idx in range(1, len(k_rows)):
            rb = int(k_rows[idx])
            if rb < destination_start:
                continue
            dt = float(times[rb] - times[int(k_rows[idx - 1])])
            if _in_window(dt, 180.0):
                n_jacks += 1
    counts[0] = n_jacks

    # Consecutive scratch onsets, ignoring intervening key rows.
    scr_rows = np.flatnonzero(onset_mask[:, 0])
    n_scr_180 = 0
    n_scr_120 = 0
    for idx in range(1, len(scr_rows)):
        rb = int(scr_rows[idx])
        if rb < destination_start:
            continue
        dt = float(times[rb] - times[int(scr_rows[idx - 1])])
        if _in_window(dt, 180.0):
            n_scr_180 += 1
        if _in_window(dt, 120.0):
            n_scr_120 += 1
    counts[2] = n_scr_180
    counts[3] = n_scr_120

    active_rows = np.flatnonzero(onset_mask.any(axis=1))
    has_scr = onset_mask[:, 0]
    has_key = onset_mask[:, 1:].any(axis=1)
    has_far47 = onset_mask[:, 4:].any(axis=1)
    n_fast_landings = 0
    n_jump_250 = 0
    n_ring_23 = 0
    for idx in range(1, len(active_rows)):
        ra = int(active_rows[idx - 1])
        rb = int(active_rows[idx])
        if rb < destination_start:
            continue
        dt = float(times[rb] - times[ra])
        if dt <= 0.0:
            continue
        if _in_window(dt, 150.0):
            if (has_scr[ra] and has_key[rb]) or (has_key[ra] and has_scr[rb]):
                n_fast_landings += 1
        if _in_window(dt, 250.0):
            if (has_scr[ra] and has_far47[rb]) or (has_far47[ra] and has_scr[rb]):
                n_jump_250 += 1
        if _in_window(dt, 160.0):
            a2, a3 = bool(onset_mask[ra, 2]), bool(onset_mask[ra, 3])
            b2, b3 = bool(onset_mask[rb, 2]), bool(onset_mask[rb, 3])
            if (a2 != a3) and (b2 != b3) and (a2 != b2):
                n_ring_23 += 1
    counts[1] = n_fast_landings
    counts[4] = n_jump_250
    counts[5] = n_ring_23
    return counts


def _per_hand_pattern_and_hold_features(
    sub_ev: ChartEvents,
    side: int,
    dur_s: float,
    cn_s_raw: np.ndarray,
    hcn_s_raw: np.ndarray,
    scr_s_raw: np.ndarray,
    any_key_kind_s: np.ndarray,
    any_hold_raw: np.ndarray,
    *,
    transition_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return `(pattern_6, hold_6, extra_7, active_times_ms, judged_count)` for one canonical hand."""
    cols = HAND_COLUMNS[side]
    h_lanes = sub_ev.lanes[:, cols]  # (N, 8) canonical: 0=S, 1..7=K1..K7
    cn_s = cn_s_raw[cols]
    hcn_s = hcn_s_raw[cols]
    scr_s = scr_s_raw[cols]
    any_hold = any_hold_raw[:, cols]
    rate_duration_s = max(dur_s, 0.25)

    taps = (h_lanes & int(TAP)) != 0
    hs = (h_lanes & int(HOLD_START)) != 0
    he = (h_lanes & int(HOLD_END)) != 0
    onsets = taps | hs  # press/start events for chord/jack/landing/conflict
    judged_per_row = (taps.astype(np.int32) + hs.astype(np.int32) + he.astype(np.int32)).sum(axis=1)
    total_judged = float(judged_per_row.sum())

    onset_rows = np.flatnonzero(onsets.any(axis=1))
    n_onset_rows = len(onset_rows)
    times = sub_ev.times_ms

    if n_onset_rows > 0:
        key_counts = onsets[onset_rows, 1:].sum(axis=1).astype(np.float64)
        all_counts = onsets[onset_rows].sum(axis=1).astype(np.float64)
        mean_chord = float(all_counts.mean())
        heavy_chord_rate = float((key_counts >= 3).sum()) / dur_s

        # Muri scratch: simultaneous S + any canonical key 4..7.
        has_scr = onsets[onset_rows, 0]
        muri = has_scr & onsets[onset_rows, 4:].any(axis=1)
        muri_rate = float(muri.sum()) / dur_s

        # Home-map conflict: simultaneous canonical 2+3 OR 5+6+7 (5+6 alone excluded per DECISIONS.md).
        c23 = onsets[onset_rows, 2] & onsets[onset_rows, 3]
        c567 = onsets[onset_rows, 5] & onsets[onset_rows, 6] & onsets[onset_rows, 7]
        conflict_rate = float((c23 | c567).sum()) / dur_s
    else:
        mean_chord = heavy_chord_rate = muri_rate = conflict_rate = 0.0

    n_jacks = int(transition_counts[0])
    n_landings = int(transition_counts[1])
    jack_rate = n_jacks / rate_duration_s
    fast_landing_rate = n_landings / rate_duration_s

    pattern_6 = np.array(
        [mean_chord, heavy_chord_rate, jack_rate, fast_landing_rate, muri_rate, conflict_rate],
        dtype=np.float32,
    )

    # Extended mechanical features (7 per hand, log1p-compressed rates/counts):
    # scratch streams (<=180ms, <=120ms), peak 1s scratches, scratch+key combos,
    # far jump landings (S <-> canonical 4..7 <=250ms), ring-finger trills (2 <-> 3 <=160ms),
    # and wide chord spans requiring both outer keys (1+7).
    scr_rows = np.flatnonzero(onsets[:, 0])
    n_scr_180 = int(transition_counts[2])
    n_scr_120 = int(transition_counts[3])
    peak_1s_scr = 0.0
    if len(scr_rows) > 1:
        peak_1s_scr = _peak_1s_judged(times[scr_rows], np.ones(len(scr_rows), dtype=np.int32))
    elif len(scr_rows) == 1:
        peak_1s_scr = 1.0

    n_jump_250 = int(transition_counts[4])
    n_ring_23 = int(transition_counts[5])
    n_scr_key = 0
    n_wide_17 = 0
    if n_onset_rows > 0:
        has_key = onsets[onset_rows, 1:].any(axis=1)
        n_scr_key = int((has_scr & has_key).sum())
        n_wide_17 = int((onsets[:, 1] & onsets[:, 7]).sum())

    extra_7 = np.array(
        [
            math.log1p(n_scr_180 / rate_duration_s),
            math.log1p(n_scr_120 / rate_duration_s),
            math.log1p(peak_1s_scr),
            math.log1p(n_scr_key / rate_duration_s),
            math.log1p(n_jump_250 / rate_duration_s),
            math.log1p(n_ring_23 / rate_duration_s),
            math.log1p(n_wide_17 / rate_duration_s),
        ],
        dtype=np.float32,
    )

    # Hold mechanics: CN (kind=0) strictly separate from HCN (kind=1).
    # Time fraction uses the union of active key-hold intervals on this hand,
    # distinct from summed lane-seconds (`hcn_mean_lanes`).
    cn_time_frac = float(np.clip(any_key_kind_s[side, 0] / dur_s, 0.0, 1.0)) if dur_s > 0 else 0.0
    hcn_time_frac = float(np.clip(any_key_kind_s[side, 1] / dur_s, 0.0, 1.0)) if dur_s > 0 else 0.0
    hcn_mean_lanes = float(hcn_s[1:].sum() / dur_s) if dur_s > 0 else 0.0
    scr_hold_time_frac = float(np.clip(scr_s[0] / dur_s, 0.0, 1.0)) if dur_s > 0 else 0.0
    scr_junctions = int((hs[:, 0] & he[:, 0]).sum())
    scr_junction_rate = scr_junctions / dur_s

    # Tap-while-holding-key ratio (own hand holds a key while tapping another lane).
    if n_onset_rows > 0:
        # Active hold body on keys 1..7 at onset rows.
        key_holding = (h_lanes[onset_rows, 1:] & int(HOLD_ACTIVE)) != 0
        tap_during_hold = float((key_holding.any(axis=1) & taps[onset_rows].any(axis=1)).sum()) / n_onset_rows
    else:
        tap_during_hold = 0.0

    hold_6 = np.array(
        [
            cn_time_frac,
            hcn_time_frac,
            hcn_mean_lanes,
            scr_hold_time_frac,
            scr_junction_rate,
            tap_during_hold,
        ],
        dtype=np.float32,
    )
    active_rows = np.flatnonzero(judged_per_row > 0)
    return pattern_6, hold_6, extra_7, times[active_rows], total_judged


def compute_subunit_explicit_features(ev: ChartEvents, su: SubUnit) -> np.ndarray:
    """Compute strictly local 54-dim explicit physical difficulty vector for one `SubUnit`."""
    if su.is_rest:
        return np.zeros(EXPLICIT_DIFF_DIM, dtype=np.float32)

    dur_s = max(su.duration_s, 0.25)
    sub_ev = slice_events(ev, su.start_event_idx, su.end_event_idx)
    cn_s, hcn_s, scr_s, any_key_kind_s, any_hold = _integrate_window_holds(sub_ev, su.start_ms, su.end_ms)

    # Preceding context is bounded by the parent segment and only feeds transitions.
    context_lo = max(
        su.segment_start_event_idx,
        int(np.searchsorted(ev.times_ms, su.start_ms - (250.0 + 1e-9), side="left")),
    )
    context_hi = su.end_event_idx
    destination_start = su.start_event_idx - context_lo
    ctx_times = ev.times_ms[context_lo:context_hi]
    transition_counts = []
    for side in (0, 1):
        cols = HAND_COLUMNS[side]
        ctx_lanes = ev.lanes[context_lo:context_hi, cols]
        ctx_onsets = (ctx_lanes & (TAP | HOLD_START)) != 0
        transition_counts.append(
            _count_hand_transitions(ctx_times, ctx_onsets, destination_start)
        )

    pat_1p, hold_1p, ext_1p, t_1p, j1 = _per_hand_pattern_and_hold_features(
        sub_ev,
        0,
        dur_s,
        cn_s,
        hcn_s,
        scr_s,
        any_key_kind_s,
        any_hold,
        transition_counts=transition_counts[0],
    )
    pat_2p, hold_2p, ext_2p, t_2p, j2 = _per_hand_pattern_and_hold_features(
        sub_ev,
        1,
        dur_s,
        cn_s,
        hcn_s,
        scr_s,
        any_key_kind_s,
        any_hold,
        transition_counts=transition_counts[1],
    )
    j_tot = j1 + j2

    # Peak 1s judged density inside the sub-unit for 1P, 2P, and total.
    if len(sub_ev) > 0:
        w_all = (
            ((sub_ev.lanes & int(TAP)) != 0).astype(np.int32)
            + ((sub_ev.lanes & int(HOLD_START)) != 0).astype(np.int32)
            + ((sub_ev.lanes & int(HOLD_END)) != 0).astype(np.int32)
        )
        w1 = w_all[:, HAND_COLUMNS[0]].sum(axis=1)
        w2 = w_all[:, HAND_COLUMNS[1]].sum(axis=1)
        wt = w1 + w2
        p1 = _peak_1s_judged(sub_ev.times_ms, w1)
        p2 = _peak_1s_judged(sub_ev.times_ms, w2)
        pt = _peak_1s_judged(sub_ev.times_ms, wt)
    else:
        p1 = p2 = pt = 0.0

    # Grouped onset timestamps across both hands (> 0.5 ms tolerance).
    all_t = np.sort(np.concatenate((t_1p, t_2p)))
    n_groups = 0
    last_t = -1e18
    for t_val in all_t.tolist():
        if t_val - last_t > 0.5:
            n_groups += 1
            last_t = t_val

    density_7 = np.array(
        [
            math.log1p(j1 / dur_s),
            math.log1p(j2 / dur_s),
            math.log1p(j_tot / dur_s),
            math.log1p(p1),
            math.log1p(p2),
            math.log1p(pt),
            math.log1p(n_groups / dur_s),
        ],
        dtype=np.float32,
    )

    speed_3 = np.array(
        [
            math.log(max(su.eff_bpm, 1.0) / 150.0),
            su.local_bpm_log_jump,
            _intra_unit_bpm_log_span(ev, su.start_beat, su.end_beat),
        ],
        dtype=np.float32,
    )

    # Two-hand coordination & signed balance.
    n1, n2 = len(t_1p), len(t_2p)
    n_both = n1 + n2
    if n1 > 0 and n2 > 0:
        dt = np.abs(t_1p[:, None] - t_2p[None, :])
        min_1 = dt.min(axis=1)
        min_2 = dt.min(axis=0)
        sync_cnt = int((min_1 < 1.0).sum() + (min_2 < 1.0).sum())
        zure_cnt = int(((min_1 >= 1.0) & (min_1 <= 18.0)).sum() + ((min_2 >= 1.0) & (min_2 <= 18.0)).sum())
        async_cnt = int((min_1 > 18.0).sum() + (min_2 > 18.0).sum())
        sync_ratio = sync_cnt / n_both
        zure_ratio = zure_cnt / n_both
        async_ratio = async_cnt / n_both
    elif n_both > 0:
        sync_ratio = 0.0
        zure_ratio = 0.0
        async_ratio = 1.0
    else:
        sync_ratio = zure_ratio = async_ratio = 0.0

    # Cross-hand hold overlap: active event on one hand while opposite hand holds.
    if len(sub_ev) > 0 and n_both > 0:
        act_1 = ((sub_ev.lanes[:, HAND_COLUMNS[0]] & (TAP | HOLD_START | HOLD_END)) != 0).any(axis=1)
        act_2 = ((sub_ev.lanes[:, HAND_COLUMNS[1]] & (TAP | HOLD_START | HOLD_END)) != 0).any(axis=1)
        hold_1 = any_hold[:, HAND_COLUMNS[0]].any(axis=1)
        hold_2 = any_hold[:, HAND_COLUMNS[1]].any(axis=1)
        opp_cnt = int((act_1 & hold_2).sum() + (act_2 & hold_1).sum())
        opp_hold_ratio = opp_cnt / n_both
    else:
        opp_hold_ratio = 0.0

    signed_bal = (j1 - j2) / max(j_tot, 1.0)
    abs_imbal = abs(j1 - j2) / max(j_tot, 1.0)
    coord_6 = np.array(
        [sync_ratio, zure_ratio, async_ratio, opp_hold_ratio, signed_bal, abs_imbal],
        dtype=np.float32,
    )
    # Interleave 7 paired (1P, 2P) extended mechanical features -> 14 dims (indices 40..53).
    extra_14 = np.empty(14, dtype=np.float32)
    extra_14[0::2] = ext_1p
    extra_14[1::2] = ext_2p
    out = np.concatenate((density_7, speed_3, pat_1p, pat_2p, hold_1p, hold_2p, coord_6, extra_14))
    assert out.shape == (EXPLICIT_DIFF_DIM,)
    return out


def compute_chart_soflan_metadata(
    ev: ChartEvents,
    start_beats: np.ndarray,
    end_beats: np.ndarray,
    start_ms: np.ndarray,
    end_ms: np.ndarray,
    is_rest: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute chart-level soflan reading metadata per sub-unit for the gauge simulator.

    Returns `(slow_read_log, no_rest_bpm_jump)` each `(T,)` float32:
    - `slow_read_log`: `max(0, log(bpm_max_chart / eff_bpm))` on active units
      (0 on constant-BPM charts and rest units).
    - `no_rest_bpm_jump`: max `|log(bpm_new / bpm_old)| >= 0.25` entering/inside a
      sub-unit with preceding note gap `< 800 ms` (no gear-change window).
    """
    sb = np.asarray(start_beats, dtype=np.float64)
    eb = np.asarray(end_beats, dtype=np.float64)
    sm = np.asarray(start_ms, dtype=np.float64)
    em = np.asarray(end_ms, dtype=np.float64)
    ir = np.asarray(is_rest, dtype=bool)
    if (
        sb.ndim != 1
        or eb.ndim != 1
        or sm.ndim != 1
        or em.ndim != 1
        or ir.ndim != 1
        or not (len(sb) == len(eb) == len(sm) == len(em) == len(ir))
    ):
        raise ValueError("Invalid soflan metadata shapes")
    n = len(sb)

    for i in range(n):
        if not (
            math.isfinite(float(sb[i]))
            and math.isfinite(float(eb[i]))
            and math.isfinite(float(sm[i]))
            and math.isfinite(float(em[i]))
        ):
            raise ValueError("Invalid soflan unit boundaries")
        if not (float(em[i]) > float(sm[i])):
            raise ValueError("Invalid soflan unit boundaries")
        if not (float(eb[i]) >= float(sb[i])):
            raise ValueError("Invalid soflan unit boundaries")
        if i > 0 and (
            float(sm[i]) < float(sm[i - 1])
            or float(sb[i]) < float(sb[i - 1])
        ):
            raise ValueError("Invalid soflan unit boundaries")

    slow_read = np.zeros(n, dtype=np.float32)
    no_rest_jump = np.zeros(n, dtype=np.float32)
    if n == 0 or len(ev.bpm_values) <= 1:
        return slow_read, no_rest_jump

    bpm_max = float(np.max(ev.bpm_values))
    for i in range(n):
        if bool(ir[i]):
            continue
        dur_ms = float(em[i]) - float(sm[i])
        eff_bpm = 60_000.0 * (float(eb[i]) - float(sb[i])) / dur_ms
        if eff_bpm <= 0.0:
            ratio = float("inf")
        else:
            ratio = bpm_max / eff_bpm
        if ratio > 1.02 and not math.isclose(ratio, 1.02, rel_tol=1e-12, abs_tol=0.0):
            slow_read[i] = float(math.log(ratio))

    judged_rows = np.flatnonzero(
        ((ev.lanes & (TAP | HOLD_START | HOLD_END)) != 0).any(axis=1)
    )
    if len(judged_rows) >= 2:
        judged_beats = ev.beats[judged_rows]
        judged_ms = ev.times_ms[judged_rows]
        bpms = ev.bpm_values
        for j_idx in range(len(bpms) - 1):
            jump = abs(
                math.log(
                    float(bpms[j_idx + 1]) / max(float(bpms[j_idx]), 1e-3)
                )
            )
            if jump < 0.25:
                continue
            b_chg = float(ev.bpm_beats[j_idx + 1])
            pos = int(np.searchsorted(judged_beats, b_chg, side="left"))
            if not (0 < pos < len(judged_rows)):
                continue
            gap_ms = float(judged_ms[pos] - judged_ms[pos - 1])
            if gap_ms < 800.0:
                next_ms = float(judged_ms[pos])
                target = int(np.searchsorted(em, next_ms, side="right"))
                if not (
                    0 <= target < n
                    and float(sm[target]) <= next_ms < float(em[target])
                ):
                    raise ValueError("Invalid soflan unit boundaries")
                if bool(ir[target]):
                    raise ValueError("Soflan target is not an active subunit")
                no_rest_jump[target] = max(no_rest_jump[target], float(jump))
    return slow_read, no_rest_jump


def _pool_mean_std(seq: np.ndarray, width: int) -> np.ndarray:
    if len(seq) == 0:
        return np.zeros(2 * width, dtype=np.float32)
    mean = seq.mean(axis=0)
    std = seq.std(axis=0) if len(seq) > 1 else np.zeros(width, dtype=np.float32)
    return np.concatenate((mean, std)).astype(np.float32)


@torch.inference_mode()
def extract_chart_difficulty_features(
    ev: ChartEvents,
    model: DPFusionModel,
    calibrator: DPReadoutCalibrator,
    *,
    chart_idx: int = -1,
    song_group_id: str = "",
    split: str = "train",
    title: str = "",
    diftype: str = "",
    level: int = 12,
    labels: dict[str, float] | None = None,
    seg_cfg: SegmentationConfig = SegmentationConfig(),
    max_subunit_ms: float = DEFAULT_MAX_SUBUNIT_MS,
    batch_size: int = 32,
) -> ChartDifficultyCache:
    """Segment a chart and extract strictly segment-local side-aware sub-unit tensors."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val' (test is sealed), got {split!r}")

    segments, units, _ = segment_chart(ev, model, calibrator, seg_cfg, batch_size=batch_size)
    subunits = build_subunits(ev, segments, units, max_subunit_ms=max_subunit_ms)
    n_su = len(subunits)
    c_hand = int(model.hand_encoder.placement.in_features)
    c_dp = int(model.tap_head.in_features)

    h_1p = np.zeros((n_su, c_hand), dtype=np.float32)
    h_2p = np.zeros((n_su, c_hand), dtype=np.float32)
    d_1p = np.zeros((n_su, 2 * c_dp), dtype=np.float32)
    d_2p = np.zeros((n_su, 2 * c_dp), dtype=np.float32)
    has_1p = np.zeros((n_su,), dtype=bool)
    has_2p = np.zeros((n_su,), dtype=bool)
    x_exp = np.zeros((n_su, EXPLICIT_DIFF_DIM), dtype=np.float32)

    # Group sub-unit indices by parent ChartSegment so each segment is encoded strictly locally.
    seg_to_su: dict[int, list[int]] = {}
    for su in subunits:
        seg_to_su.setdefault(su.segment_index, []).append(su.subunit_index)
        x_exp[su.subunit_index] = compute_subunit_explicit_features(ev, su)

    direct_segs: list[ChartSegment] = []
    direct_rows = []
    direct_raw_indices: list[tuple[np.ndarray, np.ndarray]] = []
    long_segs: list[ChartSegment] = []

    for seg in segments:
        if seg.is_rest or seg.n_events == 0:
            continue
        if seg.duration_ms <= seg_cfg.window_ms + 1e-6:
            c1, c2 = extract_dp_window(ev, seg.start_ms, seg.end_ms)
            try:
                dp_in = unmasked_dp_inputs(c1, c2)
            except TiedTimestampError:
                continue
            # Raw event indices of each hand's non-empty rows inside the segment;
            # matches extract_hand's active rows and extract_full_chart_sequences.
            seg_lo = int(seg.start_event_idx)
            seg_hi = int(seg.end_event_idx)
            act_1p = (
                (ev.lanes[seg_lo:seg_hi, HAND_COLUMNS[0]] & (TAP | HOLD_START | HOLD_END)) != 0
            ).any(axis=1)
            act_2p = (
                (ev.lanes[seg_lo:seg_hi, HAND_COLUMNS[1]] & (TAP | HOLD_START | HOLD_END)) != 0
            ).any(axis=1)
            raw_1p = np.flatnonzero(act_1p).astype(np.int64) + seg_lo
            raw_2p = np.flatnonzero(act_2p).astype(np.int64) + seg_lo
            if len(raw_1p) != len(c1.taps) or len(raw_2p) != len(c2.taps):
                raise RuntimeError("Direct segment exact-timestamp alignment mismatch")
            direct_segs.append(seg)
            direct_rows.append(dp_in)
            direct_raw_indices.append((raw_1p, raw_2p))
        else:
            long_segs.append(seg)

    def _fill_segment_subunits(
        seg_idx: int,
        raw_1p: np.ndarray,
        raw_2p: np.ndarray,
        sh1: np.ndarray,
        sh2: np.ndarray,
        sd1: np.ndarray,
        sd2: np.ndarray,
    ) -> None:
        for su_idx in seg_to_su.get(seg_idx, ()):
            su = subunits[su_idx]
            if su.is_rest:
                continue
            a1 = int(np.searchsorted(raw_1p, su.start_event_idx, side="left"))
            b1 = int(np.searchsorted(raw_1p, su.end_event_idx, side="left"))
            a2 = int(np.searchsorted(raw_2p, su.start_event_idx, side="left"))
            b2 = int(np.searchsorted(raw_2p, su.end_event_idx, side="left"))
            if b1 > a1:
                has_1p[su_idx] = True
                h_1p[su_idx] = sh1[a1:b1].mean(axis=0)
                d_1p[su_idx] = _pool_mean_std(sd1[a1:b1], c_dp)
            if b2 > a2:
                has_2p[su_idx] = True
                h_2p[su_idx] = sh2[a2:b2].mean(axis=0)
                d_2p[su_idx] = _pool_mean_std(sd2[a2:b2], c_dp)

    if direct_rows:
        hand_pairs, coord_pairs = extract_dp_sequences(
            model, direct_rows, coord_layer=calibrator.coord_layer, batch_size=batch_size
        )
        for seg, (raw_1p, raw_2p), (sh1, sh2), (sd1, sd2) in zip(
            direct_segs, direct_raw_indices, hand_pairs, coord_pairs
        ):
            _fill_segment_subunits(
                seg.segment_index, raw_1p, raw_2p, sh1, sh2, sd1, sd2
            )

    for seg in long_segs:
        seqs = extract_full_chart_sequences(
            model,
            ev,
            start_ms=seg.start_ms,
            end_ms=seg.end_ms,
            coord_layer=calibrator.coord_layer,
            window_ms=seg_cfg.window_ms,
            stride_ms=seg_cfg.stride_ms,
            batch_size=batch_size,
        )
        _fill_segment_subunits(
            seg.segment_index,
            seqs.raw_idx_1p,
            seqs.raw_idx_2p,
            seqs.hand_1p,
            seqs.hand_2p,
            seqs.coord_1p,
            seqs.coord_2p,
        )

    seg_dicts = [
        {
            "segment_index": s.segment_index,
            "start_ms": float(s.start_ms),
            "end_ms": float(s.end_ms),
            "start_beat": float(s.start_beat),
            "end_beat": float(s.end_beat),
            "is_rest": bool(s.is_rest),
            "split_reason": str(s.split_reason),
            "eff_bpm": float(s.eff_bpm),
            "n_events": int(s.n_events),
        }
        for s in segments
    ]
    n_judged_arr = np.array([su.n_judged for su in subunits], dtype=np.float32)
    clean_labels = {
        k: float(v) if v is not None and np.isfinite(v) else float("nan")
        for k, v in (labels or {}).items()
    }
    su_start_ms = np.array([su.start_ms for su in subunits], dtype=np.float64)
    su_end_ms = np.array([su.end_ms for su in subunits], dtype=np.float64)
    su_start_beat = np.array([su.start_beat for su in subunits], dtype=np.float64)
    su_end_beat = np.array([su.end_beat for su in subunits], dtype=np.float64)
    is_rest_arr = np.array([su.is_rest for su in subunits], dtype=bool)
    slow_read_arr, no_rest_jump_arr = compute_chart_soflan_metadata(
        ev, su_start_beat, su_end_beat, su_start_ms, su_end_ms, is_rest_arr
    )
    return ChartDifficultyCache(
        chart_idx=int(chart_idx),
        chart_id=ev.chart_id,
        song_group_id=song_group_id,
        split=split,
        title=title or ev.chart_id,
        diftype=diftype,
        level=int(level),
        labels=clean_labels,
        segments=seg_dicts,
        subunit_segment_idx=np.array([su.segment_index for su in subunits], dtype=np.int32),
        subunit_start_ms=su_start_ms,
        subunit_end_ms=su_end_ms,
        subunit_start_beat=su_start_beat,
        subunit_end_beat=su_end_beat,
        h_1p=h_1p,
        h_2p=h_2p,
        d_1p=d_1p,
        d_2p=d_2p,
        has_ev_1p=has_1p,
        has_ev_2p=has_2p,
        x_exp=x_exp,
        n_judged=n_judged_arr,
        duration_s=np.array([su.duration_s for su in subunits], dtype=np.float32),
        hcn_lane_s=np.array([su.hcn_lane_s for su in subunits], dtype=np.float32),
        cn_lane_s=np.array([su.cn_lane_s for su in subunits], dtype=np.float32),
        is_rest=is_rest_arr,
        chart_total_judged=float(n_judged_arr.sum()),
        slow_read_log=slow_read_arr,
        no_rest_bpm_jump=no_rest_jump_arr,
    )


def save_feature_cache(
    charts: list[ChartDifficultyCache],
    output_dir: str | Path,
    *,
    metadata: dict,
) -> Path:
    """Save packed CSR feature arrays (`features.npz`) and chart metadata (`meta.json`)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(ch.split == "test" for ch in charts):
        raise ValueError("Refusing to cache test-split charts (test is strictly sealed)")

    offsets = np.zeros(len(charts) + 1, dtype=np.int64)
    for i, ch in enumerate(charts):
        offsets[i + 1] = offsets[i] + len(ch.n_judged)

    def _cat(name: str, dtype: np.dtype) -> np.ndarray:
        if not charts:
            return np.zeros((0,), dtype=dtype)
        return np.concatenate([getattr(ch, name) for ch in charts], axis=0).astype(dtype, copy=False)

    def _cat_opt(name: str, dtype: np.dtype) -> np.ndarray:
        if not charts:
            return np.zeros((0,), dtype=dtype)
        parts = [
            getattr(ch, name)
            if getattr(ch, name) is not None
            else np.zeros(len(ch.n_judged), dtype=dtype)
            for ch in charts
        ]
        return np.concatenate(parts, axis=0).astype(dtype, copy=False)

    np.savez_compressed(
        out / "features.npz",
        offsets=offsets,
        subunit_segment_idx=_cat("subunit_segment_idx", np.int32),
        subunit_start_ms=_cat("subunit_start_ms", np.float64),
        subunit_end_ms=_cat("subunit_end_ms", np.float64),
        subunit_start_beat=_cat("subunit_start_beat", np.float64),
        subunit_end_beat=_cat("subunit_end_beat", np.float64),
        h_1p=_cat("h_1p", np.float32),
        h_2p=_cat("h_2p", np.float32),
        d_1p=_cat("d_1p", np.float32),
        d_2p=_cat("d_2p", np.float32),
        has_ev_1p=_cat("has_ev_1p", bool),
        has_ev_2p=_cat("has_ev_2p", bool),
        x_exp=_cat("x_exp", np.float32),
        n_judged=_cat("n_judged", np.float32),
        duration_s=_cat("duration_s", np.float32),
        hcn_lane_s=_cat("hcn_lane_s", np.float32),
        cn_lane_s=_cat("cn_lane_s", np.float32),
        is_rest=_cat("is_rest", bool),
        slow_read_log=_cat_opt("slow_read_log", np.float32),
        no_rest_bpm_jump=_cat_opt("no_rest_bpm_jump", np.float32),
    )

    chart_meta = [
        {
            "chart_idx": ch.chart_idx,
            "chart_id": ch.chart_id,
            "song_group_id": ch.song_group_id,
            "split": ch.split,
            "title": ch.title,
            "diftype": ch.diftype,
            "level": ch.level,
            "labels": {k: (None if not np.isfinite(v) else float(v)) for k, v in ch.labels.items()},
            "segments": ch.segments,
            "chart_total_judged": float(ch.chart_total_judged),
        }
        for ch in charts
    ]
    payload = {
        **metadata,
        "n_charts": len(charts),
        "n_subunits": int(offsets[-1]),
        "explicit_names": list(EXPLICIT_DIFF_NAMES),
        "charts": chart_meta,
    }
    (out / "meta.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_feature_cache(cache_dir: str | Path) -> tuple[list[ChartDifficultyCache], dict]:
    """Load cached non-test `ChartDifficultyCache` objects and provenance metadata."""
    root = Path(cache_dir)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    chart_meta = meta["charts"]
    if any(m["split"] == "test" for m in chart_meta):
        raise ValueError("Cache contains forbidden test-split rows")

    with np.load(root / "features.npz", allow_pickle=False) as arrs:
        offsets = arrs["offsets"]
        data = {k: arrs[k] for k in arrs.files if k != "offsets"}

    charts: list[ChartDifficultyCache] = []
    for i, m in enumerate(chart_meta):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        labels = {
            k: (float("nan") if v is None else float(v))
            for k, v in m["labels"].items()
        }
        charts.append(
            ChartDifficultyCache(
                chart_idx=int(m["chart_idx"]),
                chart_id=str(m["chart_id"]),
                song_group_id=str(m["song_group_id"]),
                split=str(m["split"]),
                title=str(m["title"]),
                diftype=str(m["diftype"]),
                level=int(m["level"]),
                labels=labels,
                segments=list(m["segments"]),
                subunit_segment_idx=data["subunit_segment_idx"][lo:hi],
                subunit_start_ms=data["subunit_start_ms"][lo:hi],
                subunit_end_ms=data["subunit_end_ms"][lo:hi],
                subunit_start_beat=data["subunit_start_beat"][lo:hi],
                subunit_end_beat=data["subunit_end_beat"][lo:hi],
                h_1p=data["h_1p"][lo:hi],
                h_2p=data["h_2p"][lo:hi],
                d_1p=data["d_1p"][lo:hi],
                d_2p=data["d_2p"][lo:hi],
                has_ev_1p=data["has_ev_1p"][lo:hi],
                has_ev_2p=data["has_ev_2p"][lo:hi],
                x_exp=data["x_exp"][lo:hi],
                n_judged=data["n_judged"][lo:hi],
                duration_s=data["duration_s"][lo:hi],
                hcn_lane_s=data["hcn_lane_s"][lo:hi],
                cn_lane_s=data["cn_lane_s"][lo:hi],
                is_rest=data["is_rest"][lo:hi],
                chart_total_judged=float(m["chart_total_judged"]),
                slow_read_log=data["slow_read_log"][lo:hi] if "slow_read_log" in data else None,
                no_rest_bpm_jump=data["no_rest_bpm_jump"][lo:hi] if "no_rest_bpm_jump" in data else None,
            )
        )
    return charts, {k: v for k, v in meta.items() if k != "charts"}


def refresh_explicit_cache(
    old_cache_dir: str | Path,
    corpus_dir: str | Path,
    output_dir: str | Path,
) -> Path:
    """Recompute explicit features & soflan metadata onto an existing backbone cache using exact float64 boundaries."""
    old_charts, old_meta = load_feature_cache(old_cache_dir)
    corpus = Corpus.open(corpus_dir, allow_test=False)
    if old_meta.get("corpus_fingerprint") and old_meta["corpus_fingerprint"] != corpus.fingerprint:
        raise ValueError("Old cache corpus_fingerprint does not match corpus_dir")

    seg_cfg = SegmentationConfig(**old_meta["seg_config"]) if "seg_config" in old_meta else SegmentationConfig()
    max_su_ms = float(old_meta.get("max_subunit_ms", DEFAULT_MAX_SUBUNIT_MS))

    refreshed: list[ChartDifficultyCache] = []
    for ch in old_charts:
        ev = corpus.events(ch.chart_idx)
        units = build_atomic_units(ev, cfg=seg_cfg)
        u_starts = np.array([u.start_beat for u in units], dtype=np.float64)
        u_ends = np.array([u.end_beat for u in units], dtype=np.float64)
        rebuilt_segs: list[ChartSegment] = []
        for sd in ch.segments:
            if sd["is_rest"]:
                u0 = u1 = 0
            else:
                u0 = int(np.argmin(np.abs(u_starts - sd["start_beat"])))
                u1 = int(np.argmin(np.abs(u_ends - sd["end_beat"]))) + 1
            rebuilt_segs.append(
                ChartSegment(
                    segment_index=int(sd["segment_index"]),
                    start_beat=float(sd["start_beat"]),
                    end_beat=float(sd["end_beat"]),
                    start_ms=float(sd["start_ms"]),
                    end_ms=float(sd["end_ms"]),
                    unit_start=u0,
                    unit_end=u1,
                    is_rest=bool(sd["is_rest"]),
                    split_reason=str(sd["split_reason"]),
                    eff_bpm=float(sd["eff_bpm"]),
                    n_events=int(sd["n_events"]),
                    events_per_sec=0.0,
                    has_hold=False,
                    boundary_score=0.0,
                    axis_deltas={},
                )
            )
        subunits = build_subunits(ev, rebuilt_segs, units, max_subunit_ms=max_su_ms)
        if len(subunits) != len(ch.n_judged):
            raise RuntimeError(
                f"Subunit count mismatch during cache refresh for {ch.chart_id}: "
                f"{len(subunits)} != {len(ch.n_judged)}"
            )
        new_exp = np.stack(
            [compute_subunit_explicit_features(ev, su) for su in subunits],
            axis=0,
        ).astype(np.float32)
        su_start_ms = np.array([su.start_ms for su in subunits], dtype=np.float64)
        su_end_ms = np.array([su.end_ms for su in subunits], dtype=np.float64)
        su_start_beat = np.array([su.start_beat for su in subunits], dtype=np.float64)
        su_end_beat = np.array([su.end_beat for su in subunits], dtype=np.float64)
        slow_read, no_rest_jump = compute_chart_soflan_metadata(
            ev, su_start_beat, su_end_beat, su_start_ms, su_end_ms, ch.is_rest
        )
        refreshed.append(
            ChartDifficultyCache(
                chart_idx=ch.chart_idx,
                chart_id=ch.chart_id,
                song_group_id=ch.song_group_id,
                split=ch.split,
                title=ch.title,
                diftype=ch.diftype,
                level=ch.level,
                labels=ch.labels,
                segments=ch.segments,
                subunit_segment_idx=ch.subunit_segment_idx,
                subunit_start_ms=su_start_ms,
                subunit_end_ms=su_end_ms,
                subunit_start_beat=su_start_beat,
                subunit_end_beat=su_end_beat,
                h_1p=ch.h_1p,
                h_2p=ch.h_2p,
                d_1p=ch.d_1p,
                d_2p=ch.d_2p,
                has_ev_1p=ch.has_ev_1p,
                has_ev_2p=ch.has_ev_2p,
                x_exp=new_exp,
                n_judged=ch.n_judged,
                duration_s=ch.duration_s,
                hcn_lane_s=ch.hcn_lane_s,
                cn_lane_s=ch.cn_lane_s,
                is_rest=ch.is_rest,
                chart_total_judged=ch.chart_total_judged,
                slow_read_log=slow_read,
                no_rest_bpm_jump=no_rest_jump,
            )
        )
    return save_feature_cache(refreshed, output_dir, metadata=old_meta)


def build_dp12_feature_cache(
    corpus_dir: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    calibrator_path: str | Path | None = None,
    splits: tuple[str, ...] = ("train", "val"),
    levels: tuple[int, ...] = (12,),
    coord_layer: str = "final",
    max_subunit_ms: float = DEFAULT_MAX_SUBUNIT_MS,
    device: str = "cpu",
    max_charts_per_split: int = 0,
) -> Path:
    """Extract and save non-test DP12 sub-unit features with strict test sealing."""
    if any(s not in ("train", "val") for s in splits):
        raise ValueError(f"splits must contain only 'train'/'val' (test is sealed), got {splits!r}")

    corpus = Corpus.open(corpus_dir, allow_test=False)
    ckpt = Path(checkpoint_path)
    model, ckpt_cfg = load_dp_model(ckpt, None, seed=42, device=device)
    if ckpt_cfg.get("fingerprint") and ckpt_cfg["fingerprint"] != corpus.fingerprint:
        raise ValueError("checkpoint corpus fingerprint does not match corpus_dir")
    model.eval()

    if calibrator_path is not None and Path(calibrator_path).exists():
        cal_path = Path(calibrator_path)
        calibrator = DPReadoutCalibrator.load(cal_path)
        cal_sha = _sha256_file(cal_path)
    else:
        calibrator = fit_dp_readout_from_corpus(model, corpus, coord_layer=coord_layer)
        cal_path = Path(output_dir) / f"calibrator_{coord_layer}.npz"
        calibrator.save(cal_path)
        cal_sha = _sha256_file(cal_path)

    seg_cfg = SegmentationConfig(coord_layer=coord_layer)
    charts: list[ChartDifficultyCache] = []
    t0 = time.perf_counter()

    for split in splits:
        tbl = corpus.table(split)
        indices = corpus.chart_indices(split)
        keep = (tbl["source"] == "iidx_dp") & (tbl["level"].isin(list(levels)))
        pos_list = np.flatnonzero(keep.to_numpy(dtype=bool, na_value=False)).tolist()
        if max_charts_per_split > 0:
            pos_list = pos_list[:max_charts_per_split]

        for count, pos in enumerate(pos_list, start=1):
            row = tbl.iloc[pos]
            cidx = int(indices[pos])
            ev = corpus.events(cidx)
            labels = {
                "ec": float(row["iidx_rating_ec"]) if np.isfinite(row["iidx_rating_ec"]) else float("nan"),
                "hc": float(row["iidx_rating_hc"]) if np.isfinite(row["iidx_rating_hc"]) else float("nan"),
                "exh": float(row["iidx_rating_exh"]) if np.isfinite(row["iidx_rating_exh"]) else float("nan"),
                "zasa": float(row["zasa_rating"]) if np.isfinite(row["zasa_rating"]) else float("nan"),
            }
            ch = extract_chart_difficulty_features(
                ev,
                model,
                calibrator,
                chart_idx=cidx,
                song_group_id=str(row["song_group_id"]),
                split=split,
                title=str(row["title"]),
                diftype=str(row["diftype"]),
                level=int(row["level"]),
                labels=labels,
                seg_cfg=seg_cfg,
                max_subunit_ms=max_subunit_ms,
            )
            charts.append(ch)
            if count % 50 == 0 or count == len(pos_list):
                elapsed = time.perf_counter() - t0
                print(
                    f"[{split}] {count}/{len(pos_list)} charts cached "
                    f"(total={len(charts)}, elapsed={elapsed:.1f}s)",
                    flush=True,
                )

    metadata = {
        "corpus_dir": str(corpus_dir),
        "corpus_fingerprint": corpus.fingerprint,
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": _sha256_file(ckpt),
        "calibrator_path": str(cal_path),
        "calibrator_sha256": cal_sha,
        "coord_layer": coord_layer,
        "max_subunit_ms": float(max_subunit_ms),
        "seg_config": asdict(seg_cfg),
        "splits": list(splits),
        "levels": list(levels),
    }
    return save_feature_cache(charts, output_dir, metadata=metadata)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build non-test DP12 sub-unit difficulty feature cache.")
    parser.add_argument("--corpus", default="data/v1_dp10_dp12_bms_ereter_20261223")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibrator", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--coord-layer", default="final")
    parser.add_argument("--max-subunit-ms", type=float, default=DEFAULT_MAX_SUBUNIT_MS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-charts-per-split", type=int, default=0)
    args = parser.parse_args(argv)
    out = build_dp12_feature_cache(
        args.corpus,
        args.checkpoint,
        args.output_dir,
        calibrator_path=args.calibrator,
        coord_layer=args.coord_layer,
        max_subunit_ms=args.max_subunit_ms,
        device=args.device,
        max_charts_per_split=args.max_charts_per_split,
    )
    print(f"Saved difficulty feature cache to {out}")


if __name__ == "__main__":
    main()
