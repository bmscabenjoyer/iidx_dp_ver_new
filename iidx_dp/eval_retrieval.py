"""Multi-axis similarity scoring and Tier 1 / Tier 2 retrieval evaluation.

Strictly separates evidence types:
  - Tier 1 (synthetic): Tempo-controlled motif & invariance triplets on synthetic
    4-bar passages.
  - Tier 2 (val proxy): Same-chart non-overlapping passage retrieval against
    tempo-matched decoys (+-10% BPM) and mirror consistency on the `val` split,
    reported separately for `iidx_dp` and `bms_delta`.

Always evaluates each similarity axis independently (`local_cnn`, `context_tr`,
`explicit`) alongside weighted combinations, and never touches the sealed `test`
split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from iidx_dp.corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
    Corpus,
    time_at_beat,
)
from iidx_dp.descriptors import (
    DescriptorScaler,
    hand_descriptor,
    l2_normalize,
    two_hand_descriptor,
)
from iidx_dp.time_grid import (
    FRAME_MS,
    PASSAGE_BARS,
    PassageSpec,
    TimeGridSample,
    extract_bar_passages,
    mirror_sample,
    rasterize_window,
)

# Default multi-axis weights when all three axes are available.
DEFAULT_AXIS_WEIGHTS: dict[str, float] = {
    "local_cnn": 0.35,
    "context_tr": 0.45,
    "explicit": 0.20,
}


@dataclass(frozen=True)
class SyntheticTriplet:
    """One controlled (anchor, positive, negative) 4-bar similarity probe."""

    name: str
    mode: str  # "one_hand" | "two_hand"
    anchor: TimeGridSample
    positive: TimeGridSample
    negative: TimeGridSample


def weighted_cosine_matrix(
    query_axes: dict[str, np.ndarray],
    cand_axes: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    """Compute weighted cosine similarity `(N_q, N_c)` across L2-normalized axes."""
    total_w = 0.0
    sim: np.ndarray | None = None
    for axis, w in weights.items():
        if w == 0.0 or axis not in query_axes or axis not in cand_axes:
            continue
        q = l2_normalize(query_axes[axis])
        c = l2_normalize(cand_axes[axis])
        part = (q @ c.T).astype(np.float64) * float(w)
        sim = part if sim is None else (sim + part)
        total_w += float(w)
    if sim is None or total_w <= 0.0:
        raise ValueError("No matching axes with positive weight provided")
    return (sim / total_w).astype(np.float32)


def _synth_events(
    beats: np.ndarray,
    lanes: np.ndarray,
    bpm: float,
    *,
    chart_id: str,
    jitter_ms: np.ndarray | None = None,
) -> ChartEvents:
    bpm_b = np.array([0.0], dtype=np.float64)
    bpm_v = np.array([bpm], dtype=np.float64)
    times = beats * (60_000.0 / bpm)
    if jitter_ms is not None:
        times = np.maximum(0.0, times + jitter_ms)
        order = np.argsort(times, kind="mergesort")
        times = times[order]
        beats = beats[order]
        lanes = lanes[order]
    return ChartEvents(
        chart_id=chart_id,
        lanes=lanes.astype(np.uint8),
        times_ms=times.astype(np.float64),
        beats=beats.astype(np.float64),
        bpm_beats=bpm_b,
        bpm_values=bpm_v,
        active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
    )


def _rasterize_4bars(ev: ChartEvents, bpm: float) -> TimeGridSample:
    return rasterize_window(ev, 0.0, 16.0 * (60_000.0 / bpm), frame_ms=FRAME_MS)


def _add_hold(lanes: np.ndarray, col: int, start_i: int, end_i: int, kind: int) -> None:
    lanes[start_i, col] = np.uint8(int(HOLD_START) | (kind << HOLD_KIND_SHIFT))
    if end_i > start_i + 1:
        lanes[start_i + 1 : end_i, col] = np.uint8(int(HOLD_ACTIVE) | (kind << HOLD_KIND_SHIFT))
    lanes[end_i, col] = np.uint8(int(HOLD_END) | (kind << HOLD_KIND_SHIFT))


def build_synthetic_triplets() -> list[SyntheticTriplet]:
    """Construct deterministic, tempo-controlled Tier 1 synthetic retrieval probes."""
    beats_16 = np.arange(0.0, 16.0, 0.25, dtype=np.float64)  # 64 16th notes (4 bars)
    beats_8 = np.arange(0.0, 16.0, 0.5, dtype=np.float64)    # 32 8th notes
    n16 = len(beats_16)
    n8 = len(beats_8)
    triplets: list[SyntheticTriplet] = []

    # --- One-hand canonical probes (1P active, 2P empty) ---

    # 1. Ascending stair vs descending stair (matched 150 BPM).
    l_asc1 = np.zeros((n16, 16), dtype=np.uint8)
    l_asc2 = np.zeros((n16, 16), dtype=np.uint8)
    l_desc = np.zeros((n16, 16), dtype=np.uint8)
    for i in range(n16):
        l_asc1[i, 1 + (i % 7)] = TAP
        l_asc2[i, 1 + ((i + 1) % 7)] = TAP
        l_desc[i, 7 - (i % 7)] = TAP
    triplets.append(
        SyntheticTriplet(
            name="1h_stair_asc_vs_desc",
            mode="one_hand",
            anchor=_rasterize_4bars(_synth_events(beats_16, l_asc1, 150.0, chart_id="asc1"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_16, l_asc2, 150.0, chart_id="asc2"), 150.0),
            negative=_rasterize_4bars(_synth_events(beats_16, l_desc, 150.0, chart_id="desc"), 150.0),
        )
    )

    # 2. Trill vs same-key jack (matched 150 BPM).
    l_tr1 = np.zeros((n16, 16), dtype=np.uint8)
    l_tr2 = np.zeros((n16, 16), dtype=np.uint8)
    l_jk = np.zeros((n16, 16), dtype=np.uint8)
    for i in range(n16):
        l_tr1[i, 2 if i % 2 == 0 else 3] = TAP
        l_tr2[i, 4 if i % 2 == 0 else 5] = TAP
        l_jk[i, 2] = TAP
    triplets.append(
        SyntheticTriplet(
            name="1h_trill_vs_jack",
            mode="one_hand",
            anchor=_rasterize_4bars(_synth_events(beats_16, l_tr1, 150.0, chart_id="tr1"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_16, l_tr2, 150.0, chart_id="tr2"), 150.0),
            negative=_rasterize_4bars(_synth_events(beats_16, l_jk, 150.0, chart_id="jk"), 150.0),
        )
    )

    # 3. Anchored axis vs repeated chord jack (matched 150 BPM).
    l_ax1 = np.zeros((n8, 16), dtype=np.uint8)
    l_ax2 = np.zeros((n8, 16), dtype=np.uint8)
    l_cj = np.zeros((n8, 16), dtype=np.uint8)
    for i in range(n8):
        l_ax1[i, 1] = TAP
        l_ax1[i, [3, 5, 7][i % 3]] = TAP
        l_ax2[i, 1] = TAP
        l_ax2[i, [2, 4, 6][i % 3]] = TAP
        l_cj[i, 1] = TAP
        l_cj[i, 3] = TAP
    triplets.append(
        SyntheticTriplet(
            name="1h_axis_vs_chord_jack",
            mode="one_hand",
            anchor=_rasterize_4bars(_synth_events(beats_8, l_ax1, 150.0, chart_id="ax1"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_8, l_ax2, 150.0, chart_id="ax2"), 150.0),
            negative=_rasterize_4bars(_synth_events(beats_8, l_cj, 150.0, chart_id="cj"), 150.0),
        )
    )

    # 4. Denim (white/black alternation) vs repeated wide outer chords (matched 150 BPM).
    l_dn1 = np.zeros((n8, 16), dtype=np.uint8)
    l_dn2 = np.zeros((n8, 16), dtype=np.uint8)
    l_wc = np.zeros((n8, 16), dtype=np.uint8)
    for i in range(n8):
        if i % 2 == 0:
            l_dn1[i, [1, 3, 5]] = TAP
            l_dn2[i, [3, 5, 7]] = TAP
        else:
            l_dn1[i, [2, 4, 6]] = TAP
            l_dn2[i, [2, 4, 6]] = TAP
        l_wc[i, [1, 7]] = TAP
    triplets.append(
        SyntheticTriplet(
            name="1h_denim_vs_wide_chord",
            mode="one_hand",
            anchor=_rasterize_4bars(_synth_events(beats_8, l_dn1, 150.0, chart_id="dn1"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_8, l_dn2, 150.0, chart_id="dn2"), 150.0),
            negative=_rasterize_4bars(_synth_events(beats_8, l_wc, 150.0, chart_id="wc"), 150.0),
        )
    )

    # 5. Fast <150 ms key<->scratch landings vs sparse isolated scratches (matched 150 BPM).
    l_ld1 = np.zeros((n16, 16), dtype=np.uint8)
    l_ld2 = np.zeros((n16, 16), dtype=np.uint8)
    l_bs = np.zeros((n16, 16), dtype=np.uint8)
    for i in range(n16):
        l_ld1[i, 0 if i % 4 == 0 else (2 + (i % 3))] = TAP
        l_ld2[i, 0 if i % 4 == 2 else (1 + (i % 3))] = TAP
        if i % 4 == 0:
            l_bs[i, 0] = TAP
    triplets.append(
        SyntheticTriplet(
            name="1h_fast_landing_vs_bare_scratch",
            mode="one_hand",
            anchor=_rasterize_4bars(_synth_events(beats_16, l_ld1, 150.0, chart_id="ld1"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_16, l_ld2, 150.0, chart_id="ld2"), 150.0),
            negative=_rasterize_4bars(_synth_events(beats_16, l_bs, 150.0, chart_id="bs"), 150.0),
        )
    )

    # 6. Hold-mixed (CN) vs tap-only equivalent (matched 150 BPM).
    l_cn1 = np.zeros((n8, 16), dtype=np.uint8)
    l_cn2 = np.zeros((n8, 16), dtype=np.uint8)
    l_tap = np.zeros((n8, 16), dtype=np.uint8)
    for i in range(n8):
        l_cn1[i, 5 if i % 2 == 0 else 7] = TAP
        l_cn2[i, 4 if i % 2 == 0 else 6] = TAP
        l_tap[i, 5 if i % 2 == 0 else 7] = TAP
        if i % 8 == 0:
            l_tap[i, 1] = TAP
    for block in range(0, n8, 8):
        _add_hold(l_cn1, 1, block, block + 6, kind=0)
        _add_hold(l_cn2, 2, block, block + 6, kind=0)
    triplets.append(
        SyntheticTriplet(
            name="1h_hold_cn_vs_tap_only",
            mode="one_hand",
            anchor=_rasterize_4bars(_synth_events(beats_8, l_cn1, 150.0, chart_id="cn1"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_8, l_cn2, 150.0, chart_id="cn2"), 150.0),
            negative=_rasterize_4bars(_synth_events(beats_8, l_tap, 150.0, chart_id="tap"), 150.0),
        )
    )

    # 7. HCN hold vs CN hold (matched 150 BPM).
    l_hcn1 = l_cn1.copy()
    l_hcn2 = l_cn2.copy()
    for block in range(0, n8, 8):
        _add_hold(l_hcn1, 1, block, block + 6, kind=1)
        _add_hold(l_hcn2, 2, block, block + 6, kind=1)
    triplets.append(
        SyntheticTriplet(
            name="1h_hold_hcn_vs_cn",
            mode="one_hand",
            anchor=_rasterize_4bars(_synth_events(beats_8, l_hcn1, 150.0, chart_id="hcn1"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_8, l_hcn2, 150.0, chart_id="hcn2"), 150.0),
            negative=_rasterize_4bars(_synth_events(beats_8, l_cn1, 150.0, chart_id="cn_neg"), 150.0),
        )
    )

    # 8. Tempo feel: +8% BPM similar vs +37% BPM distant.
    triplets.append(
        SyntheticTriplet(
            name="1h_tempo_8pct_vs_37pct",
            mode="one_hand",
            anchor=_rasterize_4bars(_synth_events(beats_16, l_asc1, 150.0, chart_id="t150"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_16, l_asc1, 162.0, chart_id="t162"), 162.0),
            negative=_rasterize_4bars(_synth_events(beats_16, l_asc1, 205.0, chart_id="t205"), 205.0),
        )
    )

    # 9. Zure (10 ms slight offset) stays close to chord vs 100 ms staggered 16ths.
    l_ch = np.zeros((n8, 16), dtype=np.uint8)
    l_ch[:, [1, 4]] = TAP
    beats_zu = np.repeat(beats_8, 2)
    jitter_zu = np.tile(np.array([0.0, 10.0], dtype=np.float64), n8)
    l_zu = np.zeros((len(beats_zu), 16), dtype=np.uint8)
    l_zu[0::2, 1] = TAP
    l_zu[1::2, 4] = TAP
    l_st = np.zeros((n16, 16), dtype=np.uint8)
    l_st[0::2, 1] = TAP
    l_st[1::2, 4] = TAP
    triplets.append(
        SyntheticTriplet(
            name="1h_zure_vs_staggered",
            mode="one_hand",
            anchor=_rasterize_4bars(_synth_events(beats_8, l_ch, 150.0, chart_id="ch"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_zu, l_zu, 150.0, chart_id="zu", jitter_ms=jitter_zu), 150.0),
            negative=_rasterize_4bars(_synth_events(beats_16, l_st, 150.0, chart_id="st"), 150.0),
        )
    )

    # --- Two-hand probes ---

    # 10. Exact 1P<->2P mirror symmetry vs different pattern at matched 150 BPM.
    l_asym = np.zeros((n16, 16), dtype=np.uint8)
    for i in range(n16):
        l_asym[i, 1 + (i % 7)] = TAP  # 1P stair
        if i % 2 == 0:
            l_asym[i, 14] = TAP  # 2P canonical 1
            if i % 4 == 0:
                l_asym[i, 15] = TAP  # 2P scratch
    s_asym = _rasterize_4bars(_synth_events(beats_16, l_asym, 150.0, chart_id="asym"), 150.0)
    l_diff = np.zeros((n16, 16), dtype=np.uint8)
    for i in range(n16):
        if i % 2 == 0:
            l_diff[i, [3, 5, 10, 12]] = TAP
    s_diff = _rasterize_4bars(_synth_events(beats_16, l_diff, 150.0, chart_id="diff"), 150.0)
    triplets.append(
        SyntheticTriplet(
            name="2h_mirror_1p2p_exact",
            mode="two_hand",
            anchor=s_asym,
            positive=mirror_sample(s_asym),
            negative=s_diff,
        )
    )

    # 11. Synchronous 1P+2P vs staggered alternating 1P/2P (matched 150 BPM).
    l_sy1 = np.zeros((n8, 16), dtype=np.uint8)
    l_sy2 = np.zeros((n8, 16), dtype=np.uint8)
    for i in range(n8):
        l_sy1[i, [1 + (i % 4), 14 - (i % 4)]] = TAP
        l_sy2[i, [2 + (i % 4), 13 - (i % 4)]] = TAP
    l_alt = np.zeros((n16, 16), dtype=np.uint8)
    for i in range(n16):
        if i % 2 == 0:
            l_alt[i, 1 + ((i // 2) % 4)] = TAP
        else:
            l_alt[i, 14 - ((i // 2) % 4)] = TAP
    triplets.append(
        SyntheticTriplet(
            name="2h_sync_vs_staggered_alt",
            mode="two_hand",
            anchor=_rasterize_4bars(_synth_events(beats_8, l_sy1, 150.0, chart_id="sy1"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_8, l_sy2, 150.0, chart_id="sy2"), 150.0),
            negative=_rasterize_4bars(_synth_events(beats_16, l_alt, 150.0, chart_id="alt"), 150.0),
        )
    )

    # 12. Both hands holding vs one-hand hold + taps (matched 150 BPM).
    l_bh1 = np.zeros((n8, 16), dtype=np.uint8)
    l_bh2 = np.zeros((n8, 16), dtype=np.uint8)
    l_sh = np.zeros((n8, 16), dtype=np.uint8)
    for i in range(n8):
        l_bh1[i, [5, 10]] = TAP
        l_bh2[i, [4, 11]] = TAP
        l_sh[i, [5, 10, 14]] = TAP
    for block in range(0, n8, 8):
        _add_hold(l_bh1, 1, block, block + 6, kind=0)
        _add_hold(l_bh1, 14, block, block + 6, kind=0)
        _add_hold(l_bh2, 2, block, block + 6, kind=0)
        _add_hold(l_bh2, 13, block, block + 6, kind=0)
        _add_hold(l_sh, 1, block, block + 6, kind=0)
    triplets.append(
        SyntheticTriplet(
            name="2h_both_hold_vs_single_hold",
            mode="two_hand",
            anchor=_rasterize_4bars(_synth_events(beats_8, l_bh1, 150.0, chart_id="bh1"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_8, l_bh2, 150.0, chart_id="bh2"), 150.0),
            negative=_rasterize_4bars(_synth_events(beats_8, l_sh, 150.0, chart_id="sh"), 150.0),
        )
    )

    # 13. Wide outer spread (1P K1 + 2P K7) vs narrow inner spread (1P K7 + 2P K1).
    l_w1 = np.zeros((n8, 16), dtype=np.uint8)
    l_w2 = np.zeros((n8, 16), dtype=np.uint8)
    l_nr = np.zeros((n8, 16), dtype=np.uint8)
    l_w1[:, [1, 14]] = TAP
    l_w2[:, [2, 13]] = TAP
    l_nr[:, [7, 8]] = TAP
    triplets.append(
        SyntheticTriplet(
            name="2h_wide_spread_vs_narrow",
            mode="two_hand",
            anchor=_rasterize_4bars(_synth_events(beats_8, l_w1, 150.0, chart_id="w1"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_8, l_w2, 150.0, chart_id="w2"), 150.0),
            negative=_rasterize_4bars(_synth_events(beats_8, l_nr, 150.0, chart_id="nr"), 150.0),
        )
    )

    # 14. Two-hand tempo feel: +8% vs +37%.
    triplets.append(
        SyntheticTriplet(
            name="2h_tempo_8pct_vs_37pct",
            mode="two_hand",
            anchor=_rasterize_4bars(_synth_events(beats_16, l_asym, 150.0, chart_id="2t150"), 150.0),
            positive=_rasterize_4bars(_synth_events(beats_16, l_asym, 162.0, chart_id="2t162"), 162.0),
            negative=_rasterize_4bars(_synth_events(beats_16, l_asym, 205.0, chart_id="2t205"), 205.0),
        )
    )

    return triplets


def evaluate_tier1_synthetic(
    encode_samples_fn: Callable[[list[TimeGridSample]], dict[str, dict[str, np.ndarray]]],
    *,
    weights: dict[str, float] | None = None,
) -> dict[str, dict]:
    """Evaluate an encoder on Tier 1 synthetic triplets.

    `encode_samples_fn(samples)` must return:
      {
        "one_hand": {axis_name: (N, D) float32 array for side 0},
        "two_hand": {axis_name: (N, D) float32 array},
      }
    """
    triplets = build_synthetic_triplets()
    all_samples: list[TimeGridSample] = []
    for t in triplets:
        all_samples.extend([t.anchor, t.positive, t.negative])

    encoded = encode_samples_fn(all_samples)
    w = weights or DEFAULT_AXIS_WEIGHTS
    results: dict[str, dict] = {}

    for mode in ("one_hand", "two_hand"):
        mode_indices = [i for i, t in enumerate(triplets) if t.mode == mode]
        axes = encoded.get(mode, {})
        if not axes or not mode_indices:
            continue

        mode_report: dict[str, dict] = {}
        axis_list = list(axes.keys())
        eval_configs: list[tuple[str, dict[str, float]]] = [(a, {a: 1.0}) for a in axis_list]
        active_w = {a: w[a] for a in axis_list if a in w and w[a] > 0}
        if len(active_w) > 1:
            eval_configs.append(("combined", active_w))

        for label, cfg_w in eval_configs:
            hits = 0
            margins: list[float] = []
            per_probe: dict[str, dict[str, float | bool]] = {}
            for ti in mode_indices:
                base = ti * 3
                q = {a: axes[a][base : base + 1] for a in cfg_w}
                c = {a: axes[a][base + 1 : base + 3] for a in cfg_w}
                sims = weighted_cosine_matrix(q, c, cfg_w)[0]
                s_pos, s_neg = float(sims[0]), float(sims[1])
                passed = s_pos > s_neg
                hits += int(passed)
                margins.append(s_pos - s_neg)
                per_probe[triplets[ti].name] = {
                    "pass": passed,
                    "sim_pos": round(s_pos, 4),
                    "sim_neg": round(s_neg, 4),
                    "margin": round(s_pos - s_neg, 4),
                }
            mode_report[label] = {
                "accuracy": round(hits / len(mode_indices), 4),
                "passed": hits,
                "total": len(mode_indices),
                "mean_margin": round(float(np.mean(margins)), 4),
                "probes": per_probe,
            }
        results[mode] = mode_report

    return results


def extract_split_passages(
    corpus: Corpus,
    split: str,
    *,
    sources: tuple[str, ...] | None = None,
    bars: int = PASSAGE_BARS,
    stride_bars: int = 2,
    min_events: int = 8,
    max_charts: int | None = None,
) -> tuple[list[PassageSpec], list[TimeGridSample]]:
    """Extract and rasterize bar-aligned passages from a non-test split."""
    if split == "test":
        raise PermissionError("extract_split_passages never runs on the sealed test split")
    table = corpus.table(split)
    indices = corpus.chart_indices(split)
    specs: list[PassageSpec] = []
    samples: list[TimeGridSample] = []

    kept = 0
    for row_pos, chart_idx in enumerate(indices.tolist()):
        src = str(table.iloc[row_pos]["source"])
        if sources is not None and src not in sources:
            continue
        if max_charts is not None and kept >= max_charts:
            break
        ev = corpus.events(chart_idx)
        p_specs = extract_bar_passages(
            ev,
            chart_idx=chart_idx,
            source=src,
            bars=bars,
            stride_bars=stride_bars,
            min_events=min_events,
        )
        for p in p_specs:
            specs.append(p)
            samples.append(rasterize_window(ev, p.start_ms, p.end_ms, frame_ms=FRAME_MS))
        kept += 1

    return specs, samples


def fit_explicit_scalers(
    samples: list[TimeGridSample],
) -> tuple[DescriptorScaler, DescriptorScaler]:
    """Fit 1H and 2H DescriptorScalers on a list of TimeGridSamples (typically `train`)."""
    h1_vecs = [hand_descriptor(s, 0) for s in samples] + [hand_descriptor(s, 1) for s in samples]
    h2_vecs = [two_hand_descriptor(s) for s in samples]
    return DescriptorScaler.fit(np.stack(h1_vecs, axis=0)), DescriptorScaler.fit(np.stack(h2_vecs, axis=0))


def encode_explicit_axes(
    samples: list[TimeGridSample],
    scaler_1h: DescriptorScaler | None = None,
    scaler_2h: DescriptorScaler | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Encode samples using only Axis 3 (explicit descriptors) for B0 baseline evaluation."""
    raw_1h = np.stack([hand_descriptor(s, 0) for s in samples], axis=0)
    raw_2h = np.stack([two_hand_descriptor(s) for s in samples], axis=0)
    e1 = scaler_1h.transform(raw_1h) if scaler_1h is not None else l2_normalize(raw_1h)
    e2 = scaler_2h.transform(raw_2h) if scaler_2h is not None else l2_normalize(raw_2h)
    return {
        "one_hand": {"explicit": e1},
        "two_hand": {"explicit": e2},
    }


def _tempo_controlled_same_chart_metrics(
    specs: list[PassageSpec],
    samples: list[TimeGridSample],
    sim_matrix: np.ndarray,
    *,
    bpm_log_tol: float = 0.10,
    min_beat_gap: float = 16.0,
) -> dict[str, float | int]:
    """Measure retrieval of non-overlapping same-chart passages among +-10% BPM decoys."""
    n = len(specs)
    if n < 2:
        return {"n_queries": 0, "recall@1": 0.0, "recall@5": 0.0, "mrr": 0.0}

    chart_ids = np.array([p.chart_id for p in specs])
    start_beats = np.array([p.start_beat for p in specs], dtype=np.float64)
    mean_log_bpm = np.array([float(s.rhythm[:, 0].mean()) for s in samples], dtype=np.float64)

    r1_hits = 0
    r5_hits = 0
    rr_sum = 0.0
    n_queries = 0

    for i in range(n):
        tempo_ok = np.abs(mean_log_bpm - mean_log_bpm[i]) <= bpm_log_tol
        same_chart = chart_ids == chart_ids[i]
        non_overlap = np.abs(start_beats - start_beats[i]) >= min_beat_gap
        pos_mask = tempo_ok & same_chart & non_overlap
        neg_mask = tempo_ok & (~same_chart)
        if not pos_mask.any() or not neg_mask.any():
            continue

        cand_mask = pos_mask | neg_mask
        cand_idx = np.flatnonzero(cand_mask)
        cand_sims = sim_matrix[i, cand_idx]
        order = np.argsort(-cand_sims, kind="mergesort")
        ranked_pos = pos_mask[cand_idx[order]]

        first_pos = int(np.flatnonzero(ranked_pos)[0]) + 1  # 1-indexed rank
        r1_hits += int(first_pos == 1)
        r5_hits += int(first_pos <= 5)
        rr_sum += 1.0 / first_pos
        n_queries += 1

    if n_queries == 0:
        return {"n_queries": 0, "recall@1": 0.0, "recall@5": 0.0, "mrr": 0.0}
    return {
        "n_queries": n_queries,
        "recall@1": round(r1_hits / n_queries, 4),
        "recall@5": round(r5_hits / n_queries, 4),
        "mrr": round(rr_sum / n_queries, 4),
    }


def evaluate_tier2_val_proxy(
    specs: list[PassageSpec],
    samples: list[TimeGridSample],
    encode_samples_fn: Callable[[list[TimeGridSample]], dict[str, dict[str, np.ndarray]]],
    *,
    weights: dict[str, float] | None = None,
    mirror_subset: int = 256,
) -> dict[str, dict]:
    """Evaluate Tier 2 proxy retrieval metrics on `val` passages, split strictly by source."""
    w = weights or DEFAULT_AXIS_WEIGHTS
    by_source: dict[str, list[int]] = {}
    for i, p in enumerate(specs):
        by_source.setdefault(p.source, []).append(i)

    encoded_all = encode_samples_fn(samples)
    out: dict[str, dict] = {}

    for source, idx_list in sorted(by_source.items()):
        sub_specs = [specs[i] for i in idx_list]
        sub_samples = [samples[i] for i in idx_list]
        src_report: dict[str, dict] = {"n_passages": len(sub_specs)}

        # Compute mirrored queries for a deterministic subset to check 2H mirror consistency.
        m_count = min(len(sub_samples), mirror_subset)
        m_samples = [mirror_sample(sub_samples[j]) for j in range(m_count)]
        m_encoded = encode_samples_fn(m_samples) if m_count > 0 else {"two_hand": {}}

        for mode in ("one_hand", "two_hand"):
            axes_all = encoded_all.get(mode, {})
            if not axes_all:
                continue
            sub_axes = {a: arr[idx_list] for a, arr in axes_all.items()}
            axis_list = list(sub_axes.keys())
            eval_configs: list[tuple[str, dict[str, float]]] = [(a, {a: 1.0}) for a in axis_list]
            active_w = {a: w[a] for a in axis_list if a in w and w[a] > 0}
            if len(active_w) > 1:
                eval_configs.append(("combined", active_w))

            mode_report: dict[str, dict] = {}
            for label, cfg_w in eval_configs:
                sim = weighted_cosine_matrix(sub_axes, sub_axes, cfg_w)
                metrics = _tempo_controlled_same_chart_metrics(sub_specs, sub_samples, sim)
                if mode == "two_hand" and m_count > 0:
                    m_axes = m_encoded.get("two_hand", {})
                    if all(a in m_axes for a in cfg_w):
                        m_sim = weighted_cosine_matrix(m_axes, sub_axes, cfg_w)
                        diag = np.diag(m_sim[:, :m_count])
                        top1 = (np.argmax(m_sim, axis=1) == np.arange(m_count)).mean()
                        metrics["mirror_recall@1"] = round(float(top1), 4)
                        metrics["mirror_mean_cos"] = round(float(diag.mean()), 4)
                mode_report[label] = metrics
            src_report[mode] = mode_report

        out[source] = src_report

    return out
