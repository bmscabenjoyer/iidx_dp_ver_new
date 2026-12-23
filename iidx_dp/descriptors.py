"""Explicit domain-grounded passage descriptors for one-hand and two-hand DP.

Serves two roles in the retrieval pipeline:
  1. Tempo-controlled explicit baseline (B0) for benchmarking learned encoders.
  2. Axis 3 (explicit tempo / hold / cross-hand descriptors) in the multi-axis
     similarity readout.

All features operate on canonical 8-lane `TimeGridSample` arrays (`0=S, 1..7=keys`),
guaranteeing exact 1P<->2P swap symmetry for two-hand descriptors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from iidx_dp.time_grid import (
    CH_HOLD_ACTIVE,
    CH_HOLD_END,
    CH_HOLD_KIND_START,
    CH_HOLD_START,
    CH_TAP,
    TimeGridSample,
)

# Canonical key color sets (1,3,5,7 = lower white; 2,4,6 = upper black).
_WHITE_MASK = np.array([False, True, False, True, False, True, False, True], dtype=bool)
_BLACK_MASK = np.array([False, False, True, False, True, False, True, False], dtype=bool)
_MURI_KEY_SLICE = slice(4, 8)  # Canonical keys 4-7 paired with scratch (lane 0).

HAND_DESCRIPTOR_NAMES: tuple[str, ...] = (
    "mean_log_bpm",
    "bpm_log_span",
    "onset_nps_log",
    "note_nps_log",
    "peak_1s_nps_log",
    *(f"lane_share_{i}" for i in range(8)),
    "mean_chord_size",
    "chord_ratio",
    "wide_chord_ratio",
    "white_black_alt_rate",
    "chord_jack_rate",
    "anchored_axis_rate",
    "same_key_jack_rate",
    "trill_rate",
    "stair_asc_rate",
    "stair_desc_rate",
    "fast_scratch_landing_rate",
    "muri_scratch_rate",
    "hold_active_ratio",
    "hold_start_nps_log",
    "hold_cn_ratio",
    "hold_hcn_ratio",
    "hold_bss_ratio",
    "hold_mss_ratio",
)
HAND_DESCRIPTOR_DIM: int = len(HAND_DESCRIPTOR_NAMES)  # 31

CROSS_HAND_DESCRIPTOR_NAMES: tuple[str, ...] = (
    "sync_ratio",
    "hand_alt_ratio",
    "async_stagger_ratio",
    "median_cross_dt_log",
    "both_holding_ratio",
    "mean_key_spread",
    "combined_peak_1s_nps_log",
)
TWO_HAND_DESCRIPTOR_NAMES: tuple[str, ...] = (
    *(f"mean_{n}" for n in HAND_DESCRIPTOR_NAMES),
    *(f"absdiff_{n}" for n in HAND_DESCRIPTOR_NAMES),
    *CROSS_HAND_DESCRIPTOR_NAMES,
)
TWO_HAND_DESCRIPTOR_DIM: int = len(TWO_HAND_DESCRIPTOR_NAMES)  # 69


def _peak_window_rate(counts_per_frame: np.ndarray, window_frames: int, frame_ms: float) -> float:
    """Return peak note rate (notes/sec) over any sliding window of `window_frames`."""
    n = len(counts_per_frame)
    if n == 0:
        return 0.0
    w = min(n, max(1, window_frames))
    cs = np.concatenate(([0.0], np.cumsum(counts_per_frame, dtype=np.float64)))
    win_sums = cs[w:] - cs[:-w]
    win_sec = (w * frame_ms) / 1000.0
    return float(win_sums.max() / win_sec) if len(win_sums) > 0 and win_sec > 0 else 0.0


def hand_descriptor(sample: TimeGridSample, side: int) -> np.ndarray:
    """Compute a 31-dim canonical descriptor for side 0 (1P) or 1 (2P)."""
    if side not in (0, 1):
        raise ValueError(f"side must be 0 or 1, got {side!r}")
    grid = sample.hand_1p if side == 0 else sample.hand_2p
    t_len = sample.n_frames
    frame_ms = sample.frame_ms
    dur_sec = max(1e-3, (t_len * frame_ms) / 1000.0)

    out = np.zeros(HAND_DESCRIPTOR_DIM, dtype=np.float32)
    if t_len == 0:
        return out

    # 1. Tempo & density.
    log_bpm = sample.rhythm[:, 0]
    out[0] = float(log_bpm.mean())
    out[1] = float(log_bpm.max() - log_bpm.min())

    onsets = (grid[:, :, CH_TAP] > 0.5) | (grid[:, :, CH_HOLD_START] > 0.5)  # (T, 8)
    notes_per_frame = onsets.sum(axis=1)
    active_frames = np.flatnonzero(notes_per_frame > 0)
    n_active = len(active_frames)
    total_notes = int(notes_per_frame.sum())

    out[2] = float(np.log1p(n_active / dur_sec))
    out[3] = float(np.log1p(total_notes / dur_sec))
    win_1s = max(1, int(round(1000.0 / frame_ms)))
    out[4] = float(np.log1p(_peak_window_rate(notes_per_frame, win_1s, frame_ms)))

    # 2. Canonical lane share (0=S, 1..7=keys).
    if total_notes > 0:
        out[5:13] = (onsets.sum(axis=0) / float(total_notes)).astype(np.float32)

    # 3. Key-only chord geometry & sequential motion.
    key_onsets = onsets[:, 1:8]  # (T, 7), indices 0..6 correspond to canonical keys 1..7
    key_counts = key_onsets.sum(axis=1)
    key_frames = np.flatnonzero(key_counts > 0)
    n_key_frames = len(key_frames)

    if n_key_frames > 0:
        k_sizes = key_counts[key_frames].astype(np.float32)
        out[13] = float(k_sizes.mean() / 7.0)
        out[14] = float((k_sizes >= 2).mean())

        wide_hits = 0
        white_only = np.zeros(n_key_frames, dtype=bool)
        black_only = np.zeros(n_key_frames, dtype=bool)
        masks = np.zeros(n_key_frames, dtype=np.uint8)
        centroids = np.zeros(n_key_frames, dtype=np.float32)
        for i, f in enumerate(key_frames.tolist()):
            row = key_onsets[f]
            cols = np.flatnonzero(row)
            masks[i] = int(sum(1 << int(c) for c in cols))
            centroids[i] = float(cols.mean()) + 1.0
            if len(cols) >= 2 and (int(cols[-1]) - int(cols[0])) >= 4:
                wide_hits += 1
            has_w = bool((row & _WHITE_MASK[1:]).any())
            has_b = bool((row & _BLACK_MASK[1:]).any())
            white_only[i] = has_w and not has_b
            black_only[i] = has_b and not has_w

        out[15] = float(wide_hits / n_key_frames)

        if n_key_frames >= 2:
            dt_key_ms = np.diff(key_frames) * frame_ms
            n_trans = n_key_frames - 1
            wb_alt = (white_only[:-1] & black_only[1:]) | (black_only[:-1] & white_only[1:])
            out[16] = float(wb_alt.mean())

            same_mask = masks[:-1] == masks[1:]
            is_chord_pair = (k_sizes[:-1] >= 2) & (k_sizes[1:] >= 2)
            shared_any = (masks[:-1] & masks[1:]) != 0
            # Chord jack: identical chord repeated; anchored axis: shared key(s) with different chord.
            out[17] = float((is_chord_pair & same_mask).sum() / n_trans)
            out[18] = float((is_chord_pair & shared_any & (~same_mask)).sum() / n_trans)

            fast_250 = dt_key_ms <= 250.0
            # Same-key jack: repeated single key on both frames within <=250 ms; exclude
            # anchored-axis transitions (shared key but different chord mask).
            same_single_key = (k_sizes[:-1] == 1) & (k_sizes[1:] == 1) & same_mask
            out[19] = float((fast_250 & same_single_key).sum() / n_trans)

            # Trill: A -> B -> A alternation with A != B inside 400 ms per step.
            if n_key_frames >= 3:
                trill_hits = (
                    (masks[:-2] == masks[2:])
                    & (masks[:-2] != masks[1:-1])
                    & (dt_key_ms[:-1] <= 400.0)
                    & (dt_key_ms[1:] <= 400.0)
                )
                out[20] = float(trill_hits.mean())

            # Ascending / descending stairs: directional step of 1-2 keys within 250 ms.
            step = np.diff(centroids)
            no_shared = ~shared_any
            asc = fast_250 & no_shared & (step >= 0.75) & (step <= 2.5)
            desc = fast_250 & no_shared & (step <= -0.75) & (step >= -2.5)
            out[21] = float(asc.sum() / n_trans)
            out[22] = float(desc.sum() / n_trans)

    # 4. Scratch landing (<150 ms key<->scratch) and muri scratch (S + canonical keys 4..7).
    scr_frames = np.flatnonzero(onsets[:, 0])
    if len(scr_frames) > 0 and n_key_frames > 0:
        # Nearest key onset distance to each scratch onset.
        pos = np.searchsorted(key_frames, scr_frames)
        min_dt = np.full(len(scr_frames), np.inf, dtype=np.float64)
        valid_r = pos < n_key_frames
        min_dt[valid_r] = np.minimum(min_dt[valid_r], (key_frames[pos[valid_r]] - scr_frames[valid_r]) * frame_ms)
        valid_l = pos > 0
        min_dt[valid_l] = np.minimum(min_dt[valid_l], (scr_frames[valid_l] - key_frames[pos[valid_l] - 1]) * frame_ms)
        fast_landings = int(((min_dt > 0.0) & (min_dt <= 150.0)).sum())
        out[23] = float(fast_landings / max(1, n_active))

        # Muri scratch: scratch with canonical keys 4..7 within <= 20 ms (2 frames).
        far_key_frames = np.flatnonzero(onsets[:, _MURI_KEY_SLICE].any(axis=1))
        if len(far_key_frames) > 0:
            p2 = np.searchsorted(far_key_frames, scr_frames)
            m_dt = np.full(len(scr_frames), np.inf, dtype=np.float64)
            vr = p2 < len(far_key_frames)
            m_dt[vr] = np.minimum(m_dt[vr], (far_key_frames[p2[vr]] - scr_frames[vr]) * frame_ms)
            vl = p2 > 0
            m_dt[vl] = np.minimum(m_dt[vl], (scr_frames[vl] - far_key_frames[p2[vl] - 1]) * frame_ms)
            out[24] = float((m_dt <= 20.0).sum() / max(1, n_active))

    # 5. Hold state & kind fractions. Ratios are frame occupancies over the whole
    # passage: numerator = frames with the hold state/kind active, denominator = n_frames.
    hold_any = (
        (grid[:, :, CH_HOLD_START] > 0.5)
        | (grid[:, :, CH_HOLD_ACTIVE] > 0.5)
        | (grid[:, :, CH_HOLD_END] > 0.5)
    )
    out[25] = float(hold_any.any(axis=1).mean())
    out[26] = float(np.log1p((grid[:, :, CH_HOLD_START] > 0.5).sum() / dur_sec))
    for k in range(4):
        k_active = (grid[:, :, CH_HOLD_KIND_START + k] > 0.5).any(axis=1)
        out[27 + k] = float(k_active.mean())

    return out


def cross_hand_descriptor(sample: TimeGridSample) -> np.ndarray:
    """Compute 7 swap-invariant two-hand coordination features."""
    t_len = sample.n_frames
    frame_ms = sample.frame_ms
    out = np.zeros(len(CROSS_HAND_DESCRIPTOR_NAMES), dtype=np.float32)
    if t_len == 0:
        return out

    on1 = ((sample.hand_1p[:, :, CH_TAP] > 0.5) | (sample.hand_1p[:, :, CH_HOLD_START] > 0.5))
    on2 = ((sample.hand_2p[:, :, CH_TAP] > 0.5) | (sample.hand_2p[:, :, CH_HOLD_START] > 0.5))
    f1 = np.flatnonzero(on1.any(axis=1))
    f2 = np.flatnonzero(on2.any(axis=1))

    if len(f1) > 0 and len(f2) > 0:
        # Compute nearest opposite-hand onset distance symmetrically from both sides.
        def _nearest_dt(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
            pos = np.searchsorted(ref, src)
            dt = np.full(len(src), np.inf, dtype=np.float64)
            vr = pos < len(ref)
            dt[vr] = np.minimum(dt[vr], (ref[pos[vr]] - src[vr]) * frame_ms)
            vl = pos > 0
            dt[vl] = np.minimum(dt[vl], (src[vl] - ref[pos[vl] - 1]) * frame_ms)
            return dt

        dt_all = np.concatenate([_nearest_dt(f1, f2), _nearest_dt(f2, f1)])
        out[0] = float((dt_all <= 20.0).mean())
        out[2] = float(((dt_all > 20.0) & (dt_all <= 180.0)).mean())
        out[3] = float(np.log1p(np.median(dt_all)))

        # Hand alternation across merged strict-single-hand events.
        only1 = np.setdiff1d(f1, f2)
        only2 = np.setdiff1d(f2, f1)
        if len(only1) + len(only2) >= 2:
            times = np.concatenate([only1, only2])
            sides = np.concatenate([np.zeros(len(only1), dtype=np.int8), np.ones(len(only2), dtype=np.int8)])
            order = np.argsort(times, kind="mergesort")
            sides = sides[order]
            out[1] = float((sides[1:] != sides[:-1]).mean())

    # Both hands simultaneously holding.
    h1 = ((sample.hand_1p[:, :, CH_HOLD_START] > 0.5) | (sample.hand_1p[:, :, CH_HOLD_ACTIVE] > 0.5)).any(axis=1)
    h2 = ((sample.hand_2p[:, :, CH_HOLD_START] > 0.5) | (sample.hand_2p[:, :, CH_HOLD_ACTIVE] > 0.5)).any(axis=1)
    out[4] = float((h1 & h2).mean())

    # Physical screen spread on simultaneous/near-simultaneous frames (symmetric under 1P<->2P swap).
    # In raw DP coords: 1P canonical k in 0..7 is at raw pos k; 2P canonical k is at raw pos 15 - k.
    # Span across active controls on a frame = max(raw_pos) - min(raw_pos) in [0, 15].
    both_on = on1.any(axis=1) & on2.any(axis=1)
    both_frames = np.flatnonzero(both_on)
    if len(both_frames) > 0:
        spreads = []
        for f in both_frames.tolist():
            c1 = np.flatnonzero(on1[f])
            c2 = 15 - np.flatnonzero(on2[f])
            all_pos = np.concatenate([c1, c2])
            spreads.append(float(all_pos.max() - all_pos.min()) / 15.0)
        out[5] = float(np.mean(spreads))

    # Combined 1P+2P peak 1s density.
    comb_counts = on1.sum(axis=1) + on2.sum(axis=1)
    win_1s = max(1, int(round(1000.0 / frame_ms)))
    out[6] = float(np.log1p(_peak_window_rate(comb_counts, win_1s, frame_ms)))
    return out


def hand_and_two_hand_descriptors(sample: TimeGridSample) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(d_1p, d_2p, d_2h)` in a single pass without redundant hand work."""
    d1 = hand_descriptor(sample, 0)
    d2 = hand_descriptor(sample, 1)
    mean_h = 0.5 * (d1 + d2)
    diff_h = np.abs(d1 - d2)
    cross = cross_hand_descriptor(sample)
    d2h = np.concatenate([mean_h, diff_h, cross]).astype(np.float32)
    return d1, d2, d2h


def two_hand_descriptor(sample: TimeGridSample) -> np.ndarray:
    """Compute a 69-dim mirror-invariant two-hand passage descriptor."""
    _, _, d2h = hand_and_two_hand_descriptors(sample)
    return d2h


@dataclass(frozen=True)
class DescriptorScaler:
    """Z-score standardizer with L2 normalization for cosine similarity retrieval."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, vectors: np.ndarray, *, min_std: float = 1e-3) -> DescriptorScaler:
        arr = np.asarray(vectors, dtype=np.float64)
        if arr.ndim != 2 or len(arr) == 0:
            raise ValueError(f"Expected non-empty 2D array, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("vectors must contain only finite values (no NaN or Inf)")
        mean = arr.mean(axis=0).astype(np.float32)
        std = np.maximum(arr.std(axis=0), min_std).astype(np.float32)
        return cls(mean=mean, std=std)

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        """Standardize and L2-normalize vectors to unit sphere for cosine similarity."""
        arr = np.asarray(vectors, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("vectors must contain only finite values (no NaN or Inf)")
        z = (arr - self.mean) / self.std
        norms = np.linalg.norm(z, axis=-1, keepdims=True)
        return np.where(norms > 1e-8, z / np.maximum(norms, 1e-8), 0.0).astype(np.float32)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization (safe on zero vectors)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("vectors must contain only finite values (no NaN or Inf)")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.where(norms > 1e-8, arr / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
