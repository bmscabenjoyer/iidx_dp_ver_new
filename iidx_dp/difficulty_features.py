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
    time_at_beat,
)
from iidx_dp.dp_masking import extract_dp_window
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
    _safe_unmasked_dp,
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
)
EXPLICIT_SIGNED_INDICES: tuple[int, ...] = (38,)


@dataclass(frozen=True)
class SubUnit:
    """One sub-unit inside a `ChartSegment` (<= max_subunit_ms when active)."""

    subunit_index: int
    segment_index: int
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _beat_at_time(ev: ChartEvents, t_ms: float) -> float:
    """Invert piecewise-linear `time_at_beat` monotonically for `t_ms >= 0`."""
    if len(ev.bpm_beats) == 0:
        return 0.0
    t_cur = 0.0
    b_cur = 0.0
    for i in range(len(ev.bpm_beats)):
        b_next = float(ev.bpm_beats[i + 1]) if i + 1 < len(ev.bpm_beats) else float("inf")
        bpm = float(ev.bpm_values[i])
        ms_per_beat = 60_000.0 / bpm
        if i == 0 and float(ev.bpm_beats[0]) > 0.0:
            # Handle leading segment before first bpm_beat using first BPM.
            b_cur = 0.0
        seg_beats = b_next - b_cur
        seg_ms = seg_beats * ms_per_beat if math.isfinite(seg_beats) else float("inf")
        if t_ms <= t_cur + seg_ms:
            return b_cur + max(0.0, t_ms - t_cur) / ms_per_beat
        t_cur += seg_ms
        b_cur = b_next
    return b_cur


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
    prev_eff_bpm: float | None = None

    for seg in segments:
        if seg.is_rest:
            dur_s = max((seg.end_ms - seg.start_ms) / 1000.0, 1e-3)
            bpm_jump = (
                abs(math.log(max(seg.eff_bpm, 1.0) / max(prev_eff_bpm, 1.0)))
                if prev_eff_bpm is not None
                else 0.0
            )
            subunits.append(
                SubUnit(
                    subunit_index=len(subunits),
                    segment_index=seg.segment_index,
                    start_beat=seg.start_beat,
                    end_beat=seg.end_beat,
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    eff_bpm=seg.eff_bpm,
                    local_bpm_log_jump=float(bpm_jump),
                    is_rest=True,
                    n_judged=0.0,
                    duration_s=float(dur_s),
                    hcn_lane_s=0.0,
                    cn_lane_s=0.0,
                )
            )
            prev_eff_bpm = seg.eff_bpm
            continue

        for u in units[seg.unit_start : seg.unit_end]:
            u_dur = max(u.end_ms - u.start_ms, 1e-3)
            n_parts = max(1, int(math.ceil(u_dur / max_subunit_ms)))
            for p in range(n_parts):
                t0 = u.start_ms + (u_dur * p) / n_parts
                t1 = u.end_ms if p == n_parts - 1 else u.start_ms + (u_dur * (p + 1)) / n_parts
                if n_parts == 1:
                    b0, b1 = u.start_beat, u.end_beat
                else:
                    b0 = u.start_beat if p == 0 else _beat_at_time(ev, t0)
                    b1 = u.end_beat if p == n_parts - 1 else _beat_at_time(ev, t1)
                dur_s = max((t1 - t0) / 1000.0, 1e-3)
                eff_bpm = 60_000.0 * max(b1 - b0, 1e-6) / max(t1 - t0, 1e-3)
                lo = int(np.searchsorted(ev.times_ms, t0, side="left"))
                hi = int(np.searchsorted(ev.times_ms, t1, side="left"))
                sub_ev = slice_events(ev, lo, hi)
                _, _, total_j = _count_judged_events(sub_ev.lanes)
                cn_s, hcn_s, scr_s, _, _ = _integrate_window_holds(sub_ev, t0, t1)
                hcn_total = float(hcn_s.sum())
                cn_total = float(cn_s.sum())
                scr_total = float(scr_s.sum())
                is_rest = (total_j == 0.0) and (hcn_total == 0.0) and (cn_total == 0.0) and (scr_total == 0.0)

                jump_from_prev = (
                    abs(math.log(max(eff_bpm, 1.0) / max(prev_eff_bpm, 1.0)))
                    if prev_eff_bpm is not None
                    else 0.0
                )
                local_jump = max(jump_from_prev, u.start_bpm_log_jump if p == 0 else 0.0)
                subunits.append(
                    SubUnit(
                        subunit_index=len(subunits),
                        segment_index=seg.segment_index,
                        start_beat=float(b0),
                        end_beat=float(b1),
                        start_ms=float(t0),
                        end_ms=float(t1),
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

    return subunits


def _per_hand_pattern_and_hold_features(
    sub_ev: ChartEvents,
    side: int,
    dur_s: float,
    cn_s_raw: np.ndarray,
    hcn_s_raw: np.ndarray,
    scr_s_raw: np.ndarray,
    any_key_kind_s: np.ndarray,
    any_hold_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return `(pattern_6, hold_6, active_times_ms, judged_count)` for one canonical hand."""
    cols = HAND_COLUMNS[side]
    h_lanes = sub_ev.lanes[:, cols]  # (N, 8) canonical: 0=S, 1..7=K1..K7
    cn_s = cn_s_raw[cols]
    hcn_s = hcn_s_raw[cols]
    scr_s = scr_s_raw[cols]
    any_hold = any_hold_raw[:, cols]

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

        # Same-key jack rate (<= 180 ms) across keys 1..7.
        n_jacks = 0
        for k in range(1, 8):
            k_rows = np.flatnonzero(onsets[:, k])
            if len(k_rows) > 1:
                dts = np.diff(times[k_rows])
                n_jacks += int((dts <= 180.0 + 1e-6).sum())
        jack_rate = n_jacks / dur_s

        # Fast key <-> scratch landing transitions (<= 150 ms).
        has_scr = onsets[onset_rows, 0]
        has_key = key_counts > 0
        n_landings = 0
        for a, b in zip(range(n_onset_rows - 1), range(1, n_onset_rows)):
            dt = float(times[onset_rows[b]] - times[onset_rows[a]])
            if dt <= 150.0 + 1e-6:
                if (has_scr[a] and has_key[b]) or (has_key[a] and has_scr[b]):
                    n_landings += 1
        fast_landing_rate = n_landings / dur_s

        # Muri scratch: simultaneous S + any canonical key 4..7.
        muri = has_scr & onsets[onset_rows, 4:].any(axis=1)
        muri_rate = float(muri.sum()) / dur_s

        # Home-map conflict: simultaneous canonical 2+3 OR 5+6+7 (5+6 alone excluded per DECISIONS.md).
        c23 = onsets[onset_rows, 2] & onsets[onset_rows, 3]
        c567 = onsets[onset_rows, 5] & onsets[onset_rows, 6] & onsets[onset_rows, 7]
        conflict_rate = float((c23 | c567).sum()) / dur_s
    else:
        mean_chord = heavy_chord_rate = jack_rate = fast_landing_rate = muri_rate = conflict_rate = 0.0

    pattern_6 = np.array(
        [mean_chord, heavy_chord_rate, jack_rate, fast_landing_rate, muri_rate, conflict_rate],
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
    return pattern_6, hold_6, times[active_rows], total_judged


def compute_subunit_explicit_features(ev: ChartEvents, su: SubUnit) -> np.ndarray:
    """Compute strictly local 40-dim explicit physical difficulty vector for one `SubUnit`."""
    if su.is_rest:
        return np.zeros(EXPLICIT_DIFF_DIM, dtype=np.float32)

    dur_s = max(su.duration_s, 0.25)
    lo = int(np.searchsorted(ev.times_ms, su.start_ms, side="left"))
    hi = int(np.searchsorted(ev.times_ms, su.end_ms, side="left"))
    sub_ev = slice_events(ev, lo, hi)
    cn_s, hcn_s, scr_s, any_key_kind_s, any_hold = _integrate_window_holds(sub_ev, su.start_ms, su.end_ms)

    pat_1p, hold_1p, t_1p, j1 = _per_hand_pattern_and_hold_features(
        sub_ev, 0, dur_s, cn_s, hcn_s, scr_s, any_key_kind_s, any_hold
    )
    pat_2p, hold_2p, t_2p, j2 = _per_hand_pattern_and_hold_features(
        sub_ev, 1, dur_s, cn_s, hcn_s, scr_s, any_key_kind_s, any_hold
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
    out = np.concatenate((density_7, speed_3, pat_1p, pat_2p, hold_1p, hold_2p, coord_6))
    assert out.shape == (EXPLICIT_DIFF_DIM,)
    return out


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
    direct_times: list[tuple[np.ndarray, np.ndarray]] = []
    long_segs: list[ChartSegment] = []

    for seg in segments:
        if seg.is_rest or seg.n_events == 0:
            continue
        if seg.duration_ms <= seg_cfg.window_ms + 1e-6:
            c1, c2 = extract_dp_window(ev, seg.start_ms, seg.end_ms)
            try:
                dp_in = _safe_unmasked_dp(c1, c2)
            except TiedTimestampError:
                continue
            # Use exact original float64 event timestamps (never float32 HandCrop.times_ms)
            # so learned feature pooling aligns 1:1 with explicit features and metadata.
            seg_lo = int(np.searchsorted(ev.times_ms, seg.start_ms, side="left"))
            seg_hi = int(np.searchsorted(ev.times_ms, seg.end_ms, side="left"))
            act_1p = (
                (ev.lanes[seg_lo:seg_hi, HAND_COLUMNS[0]] & (TAP | HOLD_START | HOLD_END)) != 0
            ).any(axis=1)
            act_2p = (
                (ev.lanes[seg_lo:seg_hi, HAND_COLUMNS[1]] & (TAP | HOLD_START | HOLD_END)) != 0
            ).any(axis=1)
            t1_exact = ev.times_ms[seg_lo:seg_hi][act_1p]
            t2_exact = ev.times_ms[seg_lo:seg_hi][act_2p]
            if len(t1_exact) != len(c1.taps) or len(t2_exact) != len(c2.taps):
                raise RuntimeError("Direct segment exact-timestamp alignment mismatch")
            direct_segs.append(seg)
            direct_rows.append(dp_in)
            direct_times.append((t1_exact, t2_exact))
        else:
            long_segs.append(seg)

    def _fill_segment_subunits(
        seg_idx: int,
        t1: np.ndarray,
        t2: np.ndarray,
        sh1: np.ndarray,
        sh2: np.ndarray,
        sd1: np.ndarray,
        sd2: np.ndarray,
    ) -> None:
        for su_idx in seg_to_su.get(seg_idx, ()):
            su = subunits[su_idx]
            if su.is_rest:
                continue
            a1 = int(np.searchsorted(t1, su.start_ms, side="left"))
            b1 = int(np.searchsorted(t1, su.end_ms, side="left"))
            a2 = int(np.searchsorted(t2, su.start_ms, side="left"))
            b2 = int(np.searchsorted(t2, su.end_ms, side="left"))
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
        for seg, (t1, t2), (sh1, sh2), (sd1, sd2) in zip(
            direct_segs, direct_times, hand_pairs, coord_pairs
        ):
            _fill_segment_subunits(seg.segment_index, t1, t2, sh1, sh2, sd1, sd2)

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
            seqs.times_1p,
            seqs.times_2p,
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
        subunit_start_ms=np.array([su.start_ms for su in subunits], dtype=np.float32),
        subunit_end_ms=np.array([su.end_ms for su in subunits], dtype=np.float32),
        subunit_start_beat=np.array([su.start_beat for su in subunits], dtype=np.float32),
        subunit_end_beat=np.array([su.end_beat for su in subunits], dtype=np.float32),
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
        is_rest=np.array([su.is_rest for su in subunits], dtype=bool),
        chart_total_judged=float(n_judged_arr.sum()),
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

    np.savez_compressed(
        out / "features.npz",
        offsets=offsets,
        subunit_segment_idx=_cat("subunit_segment_idx", np.int32),
        subunit_start_ms=_cat("subunit_start_ms", np.float32),
        subunit_end_ms=_cat("subunit_end_ms", np.float32),
        subunit_start_beat=_cat("subunit_start_beat", np.float32),
        subunit_end_beat=_cat("subunit_end_beat", np.float32),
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
            )
        )
    return charts, {k: v for k, v in meta.items() if k != "charts"}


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
