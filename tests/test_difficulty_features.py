"""Offline synthetic tests for sub-unit difficulty feature extraction and cache safety."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from iidx_dp.beat_time import integrate_bpm_ms
from iidx_dp.corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
    Corpus,
    SealedSplitError,
)
from iidx_dp.difficulty_features import (
    EXPLICIT_DIFF_DIM,
    EXPLICIT_DIFF_NAMES,
    EXPLICIT_PAIR_INDICES,
    EXPLICIT_SIGNED_INDICES,
    SubUnit,
    _count_hand_transitions,
    build_dp12_feature_cache,
    build_subunits,
    compute_chart_soflan_metadata,
    compute_subunit_explicit_features,
    extract_chart_difficulty_features,
    load_feature_cache,
    refresh_explicit_cache,
    save_feature_cache,
)
from iidx_dp.dp_model import DPFusionModel
from iidx_dp.dp_readout import DPReadoutCalibrator
from iidx_dp.dp_segmentation import (
    ChartSegment,
    SegmentationConfig,
    build_atomic_units,
    extract_full_chart_sequences,
    segment_chart,
)
from iidx_dp.hand_model import HandModel
from iidx_dp.hand_readout import HandReadoutCalibrator
from tests.test_corpus import _make_row, _write_synthetic_corpus


def _tiny_model_and_calibrator(seed: int = 0) -> tuple[DPFusionModel, DPReadoutCalibrator]:
    torch.manual_seed(seed)
    hand = HandModel(timing=True, channels=16, transformer_layers=2, heads=2, dropout=0.0)
    model = DPFusionModel(hand, d_model=24, n_layers=2, heads=2, dropout=0.0)
    model.eval()
    h_cal = HandReadoutCalibrator(
        layer="mid",
        mode="ms_rate_resid",
        pattern_mean=np.zeros(32, dtype=np.float64),
        lane_mean=np.full(8, 0.125, dtype=np.float64),
        lane_proj=np.zeros((8, 32), dtype=np.float64),
        resid_alpha=1.0,
        rate_mean=2.0,
        rate_std=0.5,
        rate_weight=0.35,
        hold_mean=np.zeros(8, dtype=np.float64),
        hold_std=np.ones(8, dtype=np.float64),
    )
    dp_cal = DPReadoutCalibrator(
        coord_layer="final",
        hand_calibrator=h_cal,
        coord_mean=np.zeros(6 * 24, dtype=np.float64),
        rate_mean=0.0,
        rate_std=1.0,
        explicit_mean=np.zeros(24, dtype=np.float64),
        explicit_std=np.ones(24, dtype=np.float64),
    )
    return model, dp_cal


def _make_chart(
    rows: list[tuple[float, dict[int, int]]],
    *,
    bpm: float = 150.0,
    chart_id: str = "syn",
) -> ChartEvents:
    rows = sorted(rows, key=lambda r: r[0])
    n = len(rows)
    lanes = np.zeros((n, RAW_DP_LANES), dtype=np.uint8)
    beats = np.zeros(n, dtype=np.float64)
    times = np.zeros(n, dtype=np.float64)
    ms_per_beat = 60_000.0 / bpm
    for i, (b, cols) in enumerate(rows):
        beats[i] = b
        times[i] = b * ms_per_beat
        for col, val in cols.items():
            lanes[i, col] = np.uint8(val)
    return ChartEvents(
        chart_id=chart_id,
        lanes=lanes,
        times_ms=times,
        beats=beats,
        bpm_beats=np.array([0.0], dtype=np.float64),
        bpm_values=np.array([bpm], dtype=np.float64),
        active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
    )


def _mirror_chart(ev: ChartEvents) -> ChartEvents:
    perm = np.arange(RAW_DP_LANES - 1, -1, -1, dtype=np.int64)
    return ChartEvents(
        chart_id=ev.chart_id + "_mirror",
        lanes=ev.lanes[:, perm].copy(),
        times_ms=ev.times_ms.copy(),
        beats=ev.beats.copy(),
        bpm_beats=ev.bpm_beats.copy(),
        bpm_values=ev.bpm_values.copy(),
        active_at_start=ev.active_at_start[perm].copy(),
    )


def _valid_cache_metadata(corpus_fingerprint: str) -> dict:
    return {
        "corpus_fingerprint": corpus_fingerprint,
        "checkpoint_sha256": "b" * 64,
        "calibrator_sha256": "c" * 64,
        "coord_layer": "final",
        "seg_config": asdict(SegmentationConfig(coord_layer="final")),
        "max_subunit_ms": 2500.0,
        "splits": ["train"],
        "levels": [12],
    }


def _make_bpm_chart(
    rows: list[tuple[float, dict[int, int]]],
    *,
    bpm_beats: tuple[float, ...],
    bpm_values: tuple[float, ...],
    chart_id: str = "syn_bpm",
) -> ChartEvents:
    rows = sorted(rows, key=lambda r: r[0])
    n = len(rows)
    lanes = np.zeros((n, RAW_DP_LANES), dtype=np.uint8)
    beats = np.zeros(n, dtype=np.float64)
    for i, (beat, cols) in enumerate(rows):
        beats[i] = beat
        for col, val in cols.items():
            lanes[i, col] = np.uint8(val)
    bpm_b = np.asarray(bpm_beats, dtype=np.float64)
    bpm_v = np.asarray(bpm_values, dtype=np.float64)
    times = integrate_bpm_ms(bpm_b, bpm_v, beats)
    return ChartEvents(
        chart_id=chart_id,
        lanes=lanes,
        times_ms=times,
        beats=beats,
        bpm_beats=bpm_b,
        bpm_values=bpm_v,
        active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
    )


def _write_chart_corpus(
    root: Path,
    ev: ChartEvents,
    *,
    split: str = "train",
    song_group_id: str = "g0",
) -> Path:
    row = _make_row(
        ev.chart_id,
        song_group_id,
        split,
        "Synthetic Song",
        len(ev.lanes),
    )
    return _write_synthetic_corpus(
        root,
        [(row, ev.lanes.copy(), ev.times_ms.copy(), ev.beats.copy(), ev.bpm_beats.copy(), ev.bpm_values.copy())],
    )


def _rewrite_meta(cache_dir: str | Path, mutator) -> None:
    path = Path(cache_dir) / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    mutator(meta)
    path.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")


class TestDifficultyFeatures(unittest.TestCase):
    def test_slow_bar_splits_into_subunits(self) -> None:
        # 60 BPM => 1 bar (4 beats) = 4000 ms > 2500 ms => splits into 2 sub-units.
        rows = [(0.5 * i, {1: int(TAP), 14: int(TAP)}) for i in range(16)]
        ev = _make_chart(rows, bpm=60.0)
        model, cal = _tiny_model_and_calibrator()
        segs, units, _ = segment_chart(ev, model, cal, SegmentationConfig(coord_layer="final"))
        sus = build_subunits(ev, segs, units, max_subunit_ms=2500.0)
        self.assertGreaterEqual(len(sus), 2 * len(units))
        self.assertTrue(all(su.duration_s <= 2.501 for su in sus if not su.is_rest))

    def test_cn_vs_hcn_separation_and_mid_hold_integration(self) -> None:
        idx_cn = EXPLICIT_DIFF_NAMES.index("cn_time_frac_1p")
        idx_hcn = EXPLICIT_DIFF_NAMES.index("hcn_time_frac_1p")
        idx_hcn_lanes = EXPLICIT_DIFF_NAMES.index("hcn_mean_lanes_1p")

        def _build_hold_chart(kind_code: int) -> ChartEvents:
            kb = kind_code << HOLD_KIND_SHIFT
            # Hold on P1 key 1 from beat 0 to beat 12 (3 bars at 150 BPM -> 4.8s),
            # with NO events in middle bar [4, 8), plus a coincident release+start at beat 12 -> 14.
            return _make_chart(
                [
                    (0.0, {1: int(HOLD_START) | kb}),
                    (12.0, {1: int(HOLD_END) | int(HOLD_START) | kb}),
                    (14.0, {1: int(HOLD_END) | kb}),
                ],
                bpm=150.0,
            )

        ev_cn = _build_hold_chart(0)
        ev_hcn = _build_hold_chart(1)
        model, cal = _tiny_model_and_calibrator()
        cfg = SegmentationConfig(coord_layer="final")

        segs_cn, units_cn, _ = segment_chart(ev_cn, model, cal, cfg)
        sus_cn = build_subunits(ev_cn, segs_cn, units_cn)
        segs_hcn, units_hcn, _ = segment_chart(ev_hcn, model, cal, cfg)
        sus_hcn = build_subunits(ev_hcn, segs_hcn, units_hcn)

        # Middle bar [4, 8) has 0 events yet 1.6s of continuous hold.
        mid_cn = [su for su in sus_cn if abs(su.start_beat - 4.0) < 1e-3][0]
        mid_hcn = [su for su in sus_hcn if abs(su.start_beat - 4.0) < 1e-3][0]
        self.assertFalse(mid_cn.is_rest)
        self.assertAlmostEqual(mid_cn.cn_lane_s, 1.6, places=4)
        self.assertAlmostEqual(mid_cn.hcn_lane_s, 0.0, places=5)
        self.assertAlmostEqual(mid_hcn.hcn_lane_s, 1.6, places=4)
        self.assertAlmostEqual(mid_hcn.cn_lane_s, 0.0, places=5)

        f_cn = compute_subunit_explicit_features(ev_cn, mid_cn)
        f_hcn = compute_subunit_explicit_features(ev_hcn, mid_hcn)
        self.assertAlmostEqual(float(f_cn[idx_cn]), 1.0, places=4)
        self.assertAlmostEqual(float(f_cn[idx_hcn]), 0.0, places=5)
        self.assertAlmostEqual(float(f_hcn[idx_hcn]), 1.0, places=4)
        self.assertAlmostEqual(float(f_hcn[idx_hcn_lanes]), 1.0, places=4)

        # Coincident HOLD_END | HOLD_START at beat 12 counts both judgments + end at 14 = 3 in bar 3.
        last_cn = [su for su in sus_cn if abs(su.start_beat - 12.0) < 1e-3][0]
        self.assertEqual(last_cn.n_judged, 3.0)

        # Disjoint half-bar holds on two keys should report union time_frac == 1.0 (not 0.5).
        kb_hcn = 1 << HOLD_KIND_SHIFT
        ev_union = _make_chart(
            [
                (0.0, {1: int(HOLD_START) | kb_hcn}),
                (2.0, {1: int(HOLD_END) | kb_hcn, 2: int(HOLD_START) | kb_hcn}),
                (4.0, {2: int(HOLD_END) | kb_hcn}),
            ],
            bpm=150.0,
        )
        segs_u, units_u, _ = segment_chart(ev_union, model, cal, cfg)
        su_u = build_subunits(ev_union, segs_u, units_u)[0]
        f_u = compute_subunit_explicit_features(ev_union, su_u)
        self.assertAlmostEqual(float(f_u[idx_hcn]), 1.0, places=4)
        self.assertAlmostEqual(float(f_u[idx_hcn_lanes]), 1.0, places=4)

    def test_fractional_bpm_exact_timestamp_alignment(self) -> None:
        # Fractional BPM (137.0 -> 1 bar = 1751.8248... ms) where float32 round-trip can drift.
        rows = [(float(k), {1: int(TAP), 14: int(TAP)}) for k in range(16)]
        ev = _make_chart(rows, bpm=137.0)
        model, cal = _tiny_model_and_calibrator()
        ch = extract_chart_difficulty_features(ev, model, cal, seg_cfg=SegmentationConfig(coord_layer="final"))
        # Every active bar has 1P and 2P events at beat 4k (exact bar boundary); none may shift out.
        self.assertTrue(bool(ch.has_ev_1p.all()))
        self.assertTrue(bool(ch.has_ev_2p.all()))

    def test_extended_mechanical_features_and_soflan_metadata(self) -> None:
        # 1P scratch stream (16th notes at 150 BPM -> 100ms), 2<->3 ring trill, 1+7 wide chord, jump S<->6.
        rows = [
            (0.00, {0: int(TAP), 1: int(TAP), 7: int(TAP)}),
            (0.25, {0: int(TAP), 2: int(TAP)}),
            (0.50, {0: int(TAP), 3: int(TAP)}),
            (0.75, {0: int(TAP), 6: int(TAP)}),
            (1.00, {0: int(TAP), 2: int(TAP)}),
            (1.25, {3: int(TAP)}),
        ]
        ev = _make_chart(rows, bpm=150.0)
        model, cal = _tiny_model_and_calibrator()
        ch = extract_chart_difficulty_features(ev, model, cal, seg_cfg=SegmentationConfig(coord_layer="final"))
        self.assertEqual(ch.x_exp.shape[1], EXPLICIT_DIFF_DIM)
        for name in (
            "log_scr_stream_180_1p",
            "log_scr_fast_120_1p",
            "log_peak_1s_scr_1p",
            "log_scr_with_key_1p",
            "log_jump_scr_250_1p",
            "log_ring_trill_23_1p",
            "log_wide_17_1p",
        ):
            idx = EXPLICIT_DIFF_NAMES.index(name)
            self.assertGreater(float(ch.x_exp[0, idx]), 0.0, f"Expected positive {name}")
        # Constant-BPM chart must have zero soflan metadata.
        self.assertIsNotNone(ch.slow_read_log)
        self.assertIsNotNone(ch.no_rest_bpm_jump)
        self.assertAlmostEqual(float(ch.slow_read_log.max()), 0.0, places=6)
        self.assertAlmostEqual(float(ch.no_rest_bpm_jump.max()), 0.0, places=6)

    def test_home_conflict_and_muri_scratch_rules(self) -> None:
        idx_conf = EXPLICIT_DIFF_NAMES.index("home_conflict_rate_1p")
        idx_muri = EXPLICIT_DIFF_NAMES.index("muri_scratch_rate_1p")

        # 5+6 alone: NOT a conflict; S + key 2: NOT muri.
        ev_clean = _make_chart(
            [(0.0, {5: int(TAP), 6: int(TAP)}), (1.0, {0: int(TAP), 2: int(TAP)})], bpm=150.0
        )
        # 2+3 and 5+6+7: conflicts; S + key 5: muri.
        ev_awkward = _make_chart(
            [
                (0.0, {2: int(TAP), 3: int(TAP)}),
                (1.0, {5: int(TAP), 6: int(TAP), 7: int(TAP)}),
                (2.0, {0: int(TAP), 5: int(TAP)}),
            ],
            bpm=150.0,
        )
        model, cal = _tiny_model_and_calibrator()
        for ev, expect_conf, expect_muri in ((ev_clean, 0.0, 0.0), (ev_awkward, 2.0 / 1.6, 1.0 / 1.6)):
            segs, units, _ = segment_chart(ev, model, cal, SegmentationConfig(coord_layer="final"))
            su = build_subunits(ev, segs, units)[0]
            feat = compute_subunit_explicit_features(ev, su)
            self.assertAlmostEqual(float(feat[idx_conf]), expect_conf, places=4)
            self.assertAlmostEqual(float(feat[idx_muri]), expect_muri, places=4)

    def test_mirror_swap_and_strict_segment_locality(self) -> None:
        # Asymmetric chart across 8 bars with a clear rest separating two active segments.
        rows = []
        for i in range(16):  # bars 0..3: heavy 1P, light 2P
            b = 0.5 * i
            d = {1: int(TAP), 3: int(TAP), 5: int(TAP)}
            if i % 2 == 0:
                d[14] = int(TAP)
            rows.append((b, d))
        # Rest during bars 4..6 (4.8s at 150 BPM).
        for i in range(16):  # bars 7..10
            b = 28.0 + 0.5 * i
            rows.append((b, {10: int(TAP), 12: int(TAP)}))

        ev = _make_chart(rows, bpm=150.0)
        ev_mir = _mirror_chart(ev)
        model, cal = _tiny_model_and_calibrator(seed=3)
        cfg = SegmentationConfig(coord_layer="final")

        c1 = extract_chart_difficulty_features(ev, model, cal, seg_cfg=cfg)
        c2 = extract_chart_difficulty_features(ev_mir, model, cal, seg_cfg=cfg)

        # Mirror swap exchanges h_1p <-> h_2p, d_1p <-> d_2p, paired explicit slots, and negates signed balance.
        self.assertLess(float(np.abs(c1.h_1p - c2.h_2p).max()), 1e-5)
        self.assertLess(float(np.abs(c1.d_1p - c2.d_2p).max()), 1e-5)
        for a, b in EXPLICIT_PAIR_INDICES:
            self.assertLess(float(np.abs(c1.x_exp[:, a] - c2.x_exp[:, b]).max()), 1e-5)
        for s_idx in EXPLICIT_SIGNED_INDICES:
            self.assertLess(float(np.abs(c1.x_exp[:, s_idx] + c2.x_exp[:, s_idx]).max()), 1e-5)

        # Strict segment locality: mutating the second active segment (bars 7..10) leaves segment 0 identical.
        rows_mut = [r for r in rows if r[0] < 16.0]
        for i in range(32):
            rows_mut.append((28.0 + 0.25 * i, {0: int(TAP), 2: int(TAP), 4: int(TAP), 9: int(TAP), 15: int(TAP)}))
        ev_mut = _make_chart(rows_mut, bpm=150.0)
        c_mut = extract_chart_difficulty_features(ev_mut, model, cal, seg_cfg=cfg)

        m0_a = c1.subunit_segment_idx == 0
        m0_b = c_mut.subunit_segment_idx == 0
        self.assertEqual(int(m0_a.sum()), int(m0_b.sum()))
        self.assertLess(float(np.abs(c1.h_1p[m0_a] - c_mut.h_1p[m0_b]).max()), 1e-6)
        self.assertLess(float(np.abs(c1.d_1p[m0_a] - c_mut.d_1p[m0_b]).max()), 1e-6)
        self.assertLess(float(np.abs(c1.x_exp[m0_a] - c_mut.x_exp[m0_b]).max()), 1e-6)

    def test_cache_roundtrip_and_test_sealing(self) -> None:
        rows = [(0.5 * i, {1: int(TAP), 14: int(TAP)}) for i in range(16)]
        ev = _make_chart(rows, bpm=150.0)
        model, cal = _tiny_model_and_calibrator()
        ch = extract_chart_difficulty_features(
            ev, model, cal, split="train", labels={"ec": 5.1, "hc": 8.2, "exh": 11.3, "zasa": 12.2}
        )
        fingerprint = "a" * 64
        with tempfile.TemporaryDirectory() as td:
            save_feature_cache([ch], td, metadata=_valid_cache_metadata(fingerprint))
            loaded, meta = load_feature_cache(td)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(meta["corpus_fingerprint"], fingerprint)
            self.assertEqual(meta["schema_version"], 2)
            self.assertEqual(loaded[0].x_exp.shape[1], EXPLICIT_DIFF_DIM)
            self.assertLess(float(np.abs(loaded[0].x_exp - ch.x_exp).max()), 1e-6)
            self.assertAlmostEqual(loaded[0].labels["hc"], 8.2, places=5)
            loaded_checked, _ = load_feature_cache(
                td, expected_corpus_fingerprint=fingerprint
            )
            self.assertEqual(len(loaded_checked), 1)

            with self.assertRaises(ValueError):
                build_dp12_feature_cache("nonexistent", "nonexistent", Path(td) / "bad", splits=("test",))

    def test_cache_v2_exact_float64_and_event_bounds(self) -> None:
        rows = [(float(k), {1: int(TAP), 14: int(TAP)}) for k in range(16)]
        ev = _make_chart(rows, bpm=137.0)
        model, cal = _tiny_model_and_calibrator()
        ch = extract_chart_difficulty_features(
            ev, model, cal, seg_cfg=SegmentationConfig(coord_layer="final")
        )
        with tempfile.TemporaryDirectory() as td:
            save_feature_cache([ch], td, metadata=_valid_cache_metadata("a" * 64))
            loaded, _ = load_feature_cache(td)
            lc = loaded[0]
            for field in (
                "subunit_start_ms",
                "subunit_end_ms",
                "subunit_start_beat",
                "subunit_end_beat",
                "subunit_eff_bpm",
                "subunit_local_bpm_log_jump",
            ):
                arr = getattr(lc, field)
                self.assertEqual(arr.dtype, np.float64, msg=field)
                np.testing.assert_array_equal(arr, getattr(ch, field))
            for field in (
                "subunit_start_event_idx",
                "subunit_end_event_idx",
            ):
                arr = getattr(lc, field)
                self.assertEqual(arr.dtype, np.int64, msg=field)
                np.testing.assert_array_equal(arr, getattr(ch, field))
            np.testing.assert_array_equal(lc.x_exp, ch.x_exp)
            self.assertEqual(lc.x_exp.dtype, np.float32)
            np.testing.assert_array_equal(
                lc.subunit_start_event_idx,
                np.searchsorted(ev.times_ms, lc.subunit_start_ms, side="left"),
            )
            np.testing.assert_array_equal(
                lc.subunit_end_event_idx,
                np.searchsorted(ev.times_ms, lc.subunit_end_ms, side="left"),
            )
            with np.load(Path(td) / "features.npz", allow_pickle=False) as arrs:
                expected_dtypes = {
                    "offsets": np.int64,
                    "subunit_segment_idx": np.int32,
                    "subunit_start_event_idx": np.int64,
                    "subunit_end_event_idx": np.int64,
                    "subunit_start_ms": np.float64,
                    "subunit_end_ms": np.float64,
                    "subunit_start_beat": np.float64,
                    "subunit_end_beat": np.float64,
                    "subunit_eff_bpm": np.float64,
                    "subunit_local_bpm_log_jump": np.float64,
                    "h_1p": np.float32,
                    "h_2p": np.float32,
                    "d_1p": np.float32,
                    "d_2p": np.float32,
                    "has_ev_1p": np.bool_,
                    "has_ev_2p": np.bool_,
                    "x_exp": np.float32,
                    "n_judged": np.float32,
                    "duration_s": np.float32,
                    "hcn_lane_s": np.float32,
                    "cn_lane_s": np.float32,
                    "is_rest": np.bool_,
                    "has_soflan_meta": np.bool_,
                    "slow_read_log": np.float32,
                    "no_rest_bpm_jump": np.float32,
                }
                self.assertEqual(set(arrs.files), set(expected_dtypes))
                for name, dtype in expected_dtypes.items():
                    self.assertEqual(arrs[name].dtype, np.dtype(dtype), msg=name)

    def test_refresh_matches_fresh_with_local_bpm_jump(self) -> None:
        rows = [
            (
                0.5 * i,
                {1: int(TAP), 14: int(TAP)} if i % 2 == 0 else {4: int(TAP), 10: int(TAP)},
            )
            for i in range(32)
        ]
        ev = _make_bpm_chart(
            rows, bpm_beats=(0.0, 4.0, 8.0), bpm_values=(100.0, 200.0, 100.0)
        )
        model, cal = _tiny_model_and_calibrator()
        cfg = SegmentationConfig(coord_layer="final")
        with tempfile.TemporaryDirectory() as td:
            corpus_dir = _write_chart_corpus(Path(td) / "corpus", ev)
            corpus = Corpus.open(corpus_dir, allow_test=False)
            corpus_ev = corpus.events(0)
            fresh = extract_chart_difficulty_features(
                corpus_ev,
                model,
                cal,
                chart_idx=0,
                song_group_id="g0",
                split="train",
                title="Synthetic Song",
                diftype="ANOTHER",
                level=12,
                seg_cfg=cfg,
            )
            self.assertGreater(float(fresh.subunit_local_bpm_log_jump.max()), 0.5)
            old_dir = Path(td) / "old_cache"
            refreshed_dir = Path(td) / "refreshed_cache"
            save_feature_cache(
                [fresh],
                old_dir,
                metadata=_valid_cache_metadata(corpus.fingerprint),
            )
            refresh_explicit_cache(old_dir, corpus_dir, refreshed_dir)
            refreshed_charts, _ = load_feature_cache(
                refreshed_dir,
                expected_corpus_fingerprint=corpus.fingerprint,
            )
            self.assertEqual(len(refreshed_charts), 1)
            ref = refreshed_charts[0]
            np.testing.assert_array_equal(ref.x_exp, fresh.x_exp)
            np.testing.assert_array_equal(ref.slow_read_log, fresh.slow_read_log)
            np.testing.assert_array_equal(ref.no_rest_bpm_jump, fresh.no_rest_bpm_jump)
            np.testing.assert_array_equal(
                ref.subunit_local_bpm_log_jump, fresh.subunit_local_bpm_log_jump
            )
            np.testing.assert_array_equal(
                ref.subunit_start_ms, fresh.subunit_start_ms
            )
            np.testing.assert_array_equal(ref.subunit_end_ms, fresh.subunit_end_ms)
            np.testing.assert_array_equal(
                ref.subunit_start_event_idx, fresh.subunit_start_event_idx
            )
            np.testing.assert_array_equal(
                ref.subunit_end_event_idx, fresh.subunit_end_event_idx
            )

    def test_refresh_never_resegments_or_runs_backbone(self) -> None:
        rows = [
            (
                0.5 * i,
                {1: int(TAP), 14: int(TAP)} if i % 2 == 0 else {4: int(TAP), 10: int(TAP)},
            )
            for i in range(32)
        ]
        ev = _make_bpm_chart(
            rows, bpm_beats=(0.0, 4.0, 8.0), bpm_values=(100.0, 200.0, 100.0)
        )
        model, cal = _tiny_model_and_calibrator()
        cfg = SegmentationConfig(coord_layer="final")
        with tempfile.TemporaryDirectory() as td:
            corpus_dir = _write_chart_corpus(Path(td) / "corpus", ev)
            corpus = Corpus.open(corpus_dir, allow_test=False)
            fresh = extract_chart_difficulty_features(
                corpus.events(0),
                model,
                cal,
                chart_idx=0,
                song_group_id="g0",
                split="train",
                title="Synthetic Song",
                diftype="ANOTHER",
                level=12,
                seg_cfg=cfg,
            )
            old_dir = Path(td) / "old_cache"
            refreshed_dir = Path(td) / "refreshed_cache"
            save_feature_cache(
                [fresh],
                old_dir,
                metadata=_valid_cache_metadata(corpus.fingerprint),
            )
            with (
                mock.patch(
                    "iidx_dp.difficulty_features.segment_chart",
                    side_effect=AssertionError("segment_chart must not run"),
                ),
                mock.patch(
                    "iidx_dp.difficulty_features.build_atomic_units",
                    side_effect=AssertionError("build_atomic_units must not run"),
                ),
                mock.patch(
                    "iidx_dp.difficulty_features.extract_full_chart_sequences",
                    side_effect=AssertionError("extract_full_chart_sequences must not run"),
                ),
                mock.patch(
                    "iidx_dp.difficulty_features.extract_dp_sequences",
                    side_effect=AssertionError("extract_dp_sequences must not run"),
                ),
            ):
                refresh_explicit_cache(old_dir, corpus_dir, refreshed_dir)
            loaded, _ = load_feature_cache(
                refreshed_dir, expected_corpus_fingerprint=corpus.fingerprint
            )
            self.assertEqual(len(loaded), 1)

    def test_cache_rejects_legacy_or_reordered_schema(self) -> None:
        rows = [(0.5 * i, {1: int(TAP), 14: int(TAP)}) for i in range(16)]
        ev = _make_chart(rows, bpm=150.0)
        model, cal = _tiny_model_and_calibrator()
        ch = extract_chart_difficulty_features(
            ev, model, cal, seg_cfg=SegmentationConfig(coord_layer="final")
        )
        with tempfile.TemporaryDirectory() as td:
            save_feature_cache([ch], td, metadata=_valid_cache_metadata("a" * 64))
            meta_path = Path(td) / "meta.json"
            original = json.loads(meta_path.read_text(encoding="utf-8"))

            legacy = json.loads(json.dumps(original))
            legacy["schema_version"] = 1
            meta_path.write_text(json.dumps(legacy, allow_nan=False), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, r"^Unsupported feature cache schema; rebuild required$"
            ):
                load_feature_cache(td)

            missing_policy = json.loads(json.dumps(original))
            missing_policy.pop("boundary_policy_version")
            meta_path.write_text(
                json.dumps(missing_policy, allow_nan=False), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValueError, r"^Unsupported feature cache schema; rebuild required$"
            ):
                load_feature_cache(td)

            reordered = json.loads(json.dumps(original))
            reordered["explicit_names"] = list(
                reversed(reordered["explicit_names"])
            )
            meta_path.write_text(
                json.dumps(reordered, allow_nan=False), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValueError, r"^Explicit feature schema mismatch$"
            ):
                load_feature_cache(td)

            wrong_width = json.loads(json.dumps(original))
            wrong_width["explicit_dim"] = 40
            meta_path.write_text(
                json.dumps(wrong_width, allow_nan=False), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValueError, r"^Explicit feature width mismatch$"
            ):
                load_feature_cache(td)

    def test_cache_rejects_missing_or_wrong_fingerprint(self) -> None:
        rows = [(0.5 * i, {1: int(TAP), 14: int(TAP)}) for i in range(16)]
        ev = _make_chart(rows, bpm=150.0)
        model, cal = _tiny_model_and_calibrator()
        ch = extract_chart_difficulty_features(
            ev, model, cal, seg_cfg=SegmentationConfig(coord_layer="final")
        )
        fingerprint = "a" * 64
        with tempfile.TemporaryDirectory() as td:
            missing_meta = _valid_cache_metadata(fingerprint)
            missing_meta.pop("corpus_fingerprint")
            with self.assertRaisesRegex(
                ValueError, r"^Missing corpus_fingerprint$"
            ):
                save_feature_cache(
                    [ch], Path(td) / "missing_save", metadata=missing_meta
                )

            save_feature_cache([ch], td, metadata=_valid_cache_metadata(fingerprint))
            meta_path = Path(td) / "meta.json"
            original = json.loads(meta_path.read_text(encoding="utf-8"))

            missing = json.loads(json.dumps(original))
            missing.pop("corpus_fingerprint")
            meta_path.write_text(json.dumps(missing, allow_nan=False), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, r"^Missing corpus_fingerprint$"
            ):
                load_feature_cache(td)

            invalid = json.loads(json.dumps(original))
            invalid["corpus_fingerprint"] = "abc"
            meta_path.write_text(json.dumps(invalid, allow_nan=False), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, r"^Missing corpus_fingerprint$"
            ):
                load_feature_cache(td)

            uppercase = json.loads(json.dumps(original))
            uppercase["corpus_fingerprint"] = "A" * 64
            meta_path.write_text(
                json.dumps(uppercase, allow_nan=False), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValueError, r"^Missing corpus_fingerprint$"
            ):
                load_feature_cache(td)

            meta_path.write_text(
                json.dumps(original, allow_nan=False), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValueError, r"^Cache corpus_fingerprint mismatch$"
            ):
                load_feature_cache(td, expected_corpus_fingerprint="f" * 64)

    def test_cache_rejects_incomplete_mirror_pairs(self) -> None:
        rows = [(0.5 * i, {1: int(TAP), 14: int(TAP)}) for i in range(16)]
        ev = _make_chart(rows, bpm=150.0)
        model, cal = _tiny_model_and_calibrator()
        ch = extract_chart_difficulty_features(
            ev, model, cal, seg_cfg=SegmentationConfig(coord_layer="final")
        )
        with tempfile.TemporaryDirectory() as td:
            save_feature_cache([ch], td, metadata=_valid_cache_metadata("a" * 64))
            meta_path = Path(td) / "meta.json"
            original = json.loads(meta_path.read_text(encoding="utf-8"))
            pairs = original["explicit_pairs"]

            for mutated in (
                [list(p) for p in pairs[1:]],
                [list(pairs[0]), list(pairs[0]), *[list(p) for p in pairs[2:]]],
                [
                    ["log_judged_rate_1p", "not_a_feature_2p"],
                    *[list(p) for p in pairs[1:]],
                ],
                [list(pairs[1]), list(pairs[0]), *[list(p) for p in pairs[2:]]],
            ):
                meta = json.loads(json.dumps(original))
                meta["explicit_pairs"] = mutated
                meta_path.write_text(
                    json.dumps(meta, allow_nan=False), encoding="utf-8"
                )
                with self.assertRaisesRegex(
                    ValueError, r"^Incomplete explicit mirror pairs$"
                ):
                    load_feature_cache(td)

    def test_cache_preserves_missing_vs_zero_soflan(self) -> None:
        rows = [(0.5 * i, {1: int(TAP), 14: int(TAP)}) for i in range(16)]
        ev1 = _make_chart(rows, bpm=150.0, chart_id="zero_soflan")
        ev2 = _make_chart(rows, bpm=150.0, chart_id="missing_soflan")
        model, cal = _tiny_model_and_calibrator()
        cfg = SegmentationConfig(coord_layer="final")
        ch_zero = extract_chart_difficulty_features(ev1, model, cal, seg_cfg=cfg)
        ch_present = extract_chart_difficulty_features(ev2, model, cal, seg_cfg=cfg)
        ch_missing = replace(
            ch_present,
            chart_idx=1,
            has_soflan_meta=False,
            slow_read_log=None,
            no_rest_bpm_jump=None,
        )
        fingerprint = "a" * 64
        with tempfile.TemporaryDirectory() as td:
            save_feature_cache(
                [ch_zero, ch_missing],
                td,
                metadata=_valid_cache_metadata(fingerprint),
            )
            n_zero = len(ch_zero.n_judged)
            with np.load(Path(td) / "features.npz", allow_pickle=False) as arrs:
                self.assertEqual(
                    arrs["has_soflan_meta"].dtype, np.dtype(bool)
                )
                self.assertEqual(
                    arrs["has_soflan_meta"].tolist(), [True, False]
                )
                slow = arrs["slow_read_log"]
                jump = arrs["no_rest_bpm_jump"]
                self.assertTrue(np.isfinite(slow[:n_zero]).all())
                self.assertTrue(np.isfinite(jump[:n_zero]).all())
                self.assertTrue(np.all(slow[:n_zero] == 0.0))
                self.assertTrue(np.all(jump[:n_zero] == 0.0))
                self.assertTrue(np.isnan(slow[n_zero:]).all())
                self.assertTrue(np.isnan(jump[n_zero:]).all())

            loaded, _ = load_feature_cache(td)
            self.assertTrue(loaded[0].has_soflan_meta)
            self.assertIsNotNone(loaded[0].slow_read_log)
            self.assertIsNotNone(loaded[0].no_rest_bpm_jump)
            self.assertFalse(loaded[1].has_soflan_meta)
            self.assertIsNone(loaded[1].slow_read_log)
            self.assertIsNone(loaded[1].no_rest_bpm_jump)

            with tempfile.TemporaryDirectory() as bad_td:
                with self.assertRaisesRegex(
                    ValueError, r"^Invalid soflan metadata presence$"
                ):
                    save_feature_cache(
                        [replace(ch_zero, slow_read_log=None)],
                        bad_td,
                        metadata=_valid_cache_metadata(fingerprint),
                    )
                with self.assertRaisesRegex(
                    ValueError, r"^Invalid soflan metadata presence$"
                ):
                    save_feature_cache(
                        [replace(ch_zero, has_soflan_meta=False)],
                        Path(bad_td) / "false_with_arrays",
                        metadata=_valid_cache_metadata(fingerprint),
                    )

    def test_refresh_rejects_equal_count_wrong_bounds(self) -> None:
        rows = [
            (
                0.5 * i,
                {1: int(TAP), 14: int(TAP)} if i % 2 == 0 else {4: int(TAP), 10: int(TAP)},
            )
            for i in range(32)
        ]
        ev = _make_bpm_chart(
            rows, bpm_beats=(0.0, 4.0, 8.0), bpm_values=(100.0, 200.0, 100.0)
        )
        model, cal = _tiny_model_and_calibrator()
        cfg = SegmentationConfig(coord_layer="final")
        with tempfile.TemporaryDirectory() as td:
            corpus_dir = _write_chart_corpus(Path(td) / "corpus", ev)
            corpus = Corpus.open(corpus_dir, allow_test=False)
            fresh = extract_chart_difficulty_features(
                corpus.events(0),
                model,
                cal,
                chart_idx=0,
                song_group_id="g0",
                split="train",
                title="Synthetic Song",
                diftype="ANOTHER",
                level=12,
                seg_cfg=cfg,
            )
            base_dir = Path(td) / "base_cache"
            save_feature_cache(
                [fresh],
                base_dir,
                metadata=_valid_cache_metadata(corpus.fingerprint),
            )
            loaded, _ = load_feature_cache(
                base_dir, expected_corpus_fingerprint=corpus.fingerprint
            )
            base_chart = loaded[0]

            start_idx = base_chart.subunit_start_event_idx.copy()
            start_idx[0] = int(start_idx[0]) + 1
            corrupted_event = replace(
                base_chart, subunit_start_event_idx=start_idx
            )
            end_ms = base_chart.subunit_end_ms.copy()
            end_ms[0] = float(end_ms[0]) + 25.0
            corrupted_bounds = replace(base_chart, subunit_end_ms=end_ms)
            for name, corrupted in (
                ("bad_event_bounds", corrupted_event),
                ("bad_ms_bounds", corrupted_bounds),
            ):
                old_dir = Path(td) / name
                save_feature_cache(
                    [corrupted],
                    old_dir,
                    metadata=_valid_cache_metadata(corpus.fingerprint),
                )
                out_dir = Path(td) / f"{name}_out"
                with self.assertRaisesRegex(
                    ValueError, r"^Cached subunit alignment mismatch$"
                ):
                    refresh_explicit_cache(old_dir, corpus_dir, out_dir)
                self.assertFalse(out_dir.exists())

    def test_refresh_rejects_unsafe_paths_and_unrelated_output_files(self) -> None:
        rows = [
            (
                0.5 * i,
                {1: int(TAP), 14: int(TAP)} if i % 2 == 0 else {4: int(TAP), 10: int(TAP)},
            )
            for i in range(32)
        ]
        ev = _make_bpm_chart(
            rows, bpm_beats=(0.0, 4.0, 8.0), bpm_values=(100.0, 200.0, 100.0)
        )
        model, cal = _tiny_model_and_calibrator()
        cfg = SegmentationConfig(coord_layer="final")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus_dir = _write_chart_corpus(root / "corpus", ev)
            corpus = Corpus.open(corpus_dir, allow_test=False)
            fresh = extract_chart_difficulty_features(
                corpus.events(0),
                model,
                cal,
                chart_idx=0,
                song_group_id="g0",
                split="train",
                title="Synthetic Song",
                diftype="ANOTHER",
                level=12,
                seg_cfg=cfg,
            )
            old_dir = root / "old_cache"
            save_feature_cache(
                [fresh],
                old_dir,
                metadata=_valid_cache_metadata(corpus.fingerprint),
            )

            for out_dir, message in (
                (old_dir, "Refresh output must differ from input cache"),
                (
                    corpus_dir,
                    "Refresh output overlaps source cache or corpus directory",
                ),
                (
                    old_dir / "nested",
                    "Refresh output overlaps source cache or corpus directory",
                ),
                (
                    corpus_dir / "nested",
                    "Refresh output overlaps source cache or corpus directory",
                ),
                (
                    root,
                    "Refresh output overlaps source cache or corpus directory",
                ),
            ):
                with self.subTest(out_dir=str(out_dir)):
                    with self.assertRaisesRegex(ValueError, f"^{message}$"):
                        refresh_explicit_cache(old_dir, corpus_dir, out_dir)
            self.assertTrue((old_dir / "meta.json").exists())

            not_dir = root / "plain_file"
            not_dir.write_text("x", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, r"^Refresh output must be a directory or replaceable cache$"
            ):
                refresh_explicit_cache(old_dir, corpus_dir, not_dir)
            self.assertEqual(not_dir.read_text(encoding="utf-8"), "x")

            unrelated = root / "unrelated"
            unrelated.mkdir()
            (unrelated / "notes.txt").write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, r"^Refresh output contains unrelated files$"
            ):
                refresh_explicit_cache(old_dir, corpus_dir, unrelated)
            self.assertTrue((unrelated / "notes.txt").exists())

            subdir = root / "with_subdir"
            subdir.mkdir()
            (subdir / "features.npz").mkdir()
            with self.assertRaisesRegex(
                ValueError, r"^Refresh output contains unrelated files$"
            ):
                refresh_explicit_cache(old_dir, corpus_dir, subdir)

            replaceable = root / "replaceable"
            replaceable.mkdir()
            (replaceable / "meta.json").write_text("{}", encoding="utf-8")
            refresh_explicit_cache(old_dir, corpus_dir, replaceable)
            loaded, _ = load_feature_cache(
                replaceable, expected_corpus_fingerprint=corpus.fingerprint
            )
            self.assertEqual(len(loaded), 1)

    def test_cache_sealed_split_rejected_before_features_access(self) -> None:
        rows = [(0.5 * i, {1: int(TAP), 14: int(TAP)}) for i in range(16)]
        ev = _make_chart(rows, bpm=150.0)
        model, cal = _tiny_model_and_calibrator()
        ch = extract_chart_difficulty_features(
            ev, model, cal, seg_cfg=SegmentationConfig(coord_layer="final")
        )
        with tempfile.TemporaryDirectory() as td:
            save_feature_cache([ch], td, metadata=_valid_cache_metadata("a" * 64))
            meta_path = Path(td) / "meta.json"
            original = json.loads(meta_path.read_text(encoding="utf-8"))
            mutators = (
                lambda meta: meta["splits"].append("test"),
                lambda meta: meta["charts"][0].__setitem__("split", "test"),
            )
            for mutate in mutators:
                meta = json.loads(json.dumps(original))
                mutate(meta)
                meta_path.write_text(
                    json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8"
                )
                with (
                    mock.patch(
                        "iidx_dp.difficulty_features._sha256_file",
                        side_effect=AssertionError("sha256 must not run"),
                    ) as sha_mock,
                    mock.patch(
                        "iidx_dp.difficulty_features.np.load",
                        side_effect=AssertionError("np.load must not run"),
                    ) as load_mock,
                ):
                    with self.assertRaises(SealedSplitError):
                        load_feature_cache(td)
                    self.assertEqual(sha_mock.call_count, 0)
                    self.assertEqual(load_mock.call_count, 0)

    def test_refresh_rejects_cached_duration_mismatch(self) -> None:
        rows = [
            (
                0.5 * i,
                {1: int(TAP), 14: int(TAP)} if i % 2 == 0 else {4: int(TAP), 10: int(TAP)},
            )
            for i in range(32)
        ]
        ev = _make_bpm_chart(
            rows, bpm_beats=(0.0, 4.0, 8.0), bpm_values=(100.0, 200.0, 100.0)
        )
        model, cal = _tiny_model_and_calibrator()
        cfg = SegmentationConfig(coord_layer="final")
        with tempfile.TemporaryDirectory() as td:
            corpus_dir = _write_chart_corpus(Path(td) / "corpus", ev)
            corpus = Corpus.open(corpus_dir, allow_test=False)
            fresh = extract_chart_difficulty_features(
                corpus.events(0),
                model,
                cal,
                chart_idx=0,
                song_group_id="g0",
                split="train",
                title="Synthetic Song",
                diftype="ANOTHER",
                level=12,
                seg_cfg=cfg,
            )
            corrupted = replace(
                fresh,
                duration_s=(fresh.duration_s + 0.5).astype(np.float32),
            )
            old_dir = Path(td) / "old_cache"
            save_feature_cache(
                [corrupted],
                old_dir,
                metadata=_valid_cache_metadata(corpus.fingerprint),
            )
            out_dir = Path(td) / "out"
            with self.assertRaisesRegex(
                ValueError,
                r"^Cached subunit alignment mismatch: duration_s mismatch$",
            ):
                refresh_explicit_cache(old_dir, corpus_dir, out_dir)
            self.assertFalse(out_dir.exists())

    def test_cache_roundtrip_empty_chart(self) -> None:
        ev = ChartEvents(
            chart_id="empty",
            lanes=np.zeros((0, RAW_DP_LANES), dtype=np.uint8),
            times_ms=np.zeros((0,), dtype=np.float64),
            beats=np.zeros((0,), dtype=np.float64),
            bpm_beats=np.array([0.0], dtype=np.float64),
            bpm_values=np.array([150.0], dtype=np.float64),
            active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        model, cal = _tiny_model_and_calibrator()
        ch = extract_chart_difficulty_features(
            ev, model, cal, seg_cfg=SegmentationConfig(coord_layer="final")
        )
        c_hand = int(model.hand_encoder.placement.in_features)
        c_dp = int(model.tap_head.in_features)
        self.assertEqual(ch.segments, [])
        self.assertEqual(ch.x_exp.shape, (0, EXPLICIT_DIFF_DIM))
        self.assertEqual(ch.h_1p.shape, (0, c_hand))
        self.assertEqual(ch.h_2p.shape, (0, c_hand))
        self.assertEqual(ch.d_1p.shape, (0, 2 * c_dp))
        self.assertEqual(ch.d_2p.shape, (0, 2 * c_dp))
        for field in (
            "subunit_segment_idx",
            "subunit_start_event_idx",
            "subunit_end_event_idx",
            "subunit_start_ms",
            "subunit_end_ms",
            "subunit_start_beat",
            "subunit_end_beat",
            "subunit_eff_bpm",
            "subunit_local_bpm_log_jump",
            "n_judged",
            "duration_s",
            "hcn_lane_s",
            "cn_lane_s",
            "is_rest",
            "has_ev_1p",
            "has_ev_2p",
        ):
            self.assertEqual(getattr(ch, field).shape, (0,), msg=field)
        self.assertTrue(ch.has_soflan_meta)
        self.assertEqual(ch.slow_read_log.shape, (0,))
        self.assertEqual(ch.no_rest_bpm_jump.shape, (0,))
        self.assertEqual(ch.slow_read_log.dtype, np.float32)
        self.assertEqual(ch.no_rest_bpm_jump.dtype, np.float32)
        self.assertEqual(ch.chart_total_judged, 0.0)

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(
                ValueError, r"^Cannot save an empty feature cache$"
            ):
                save_feature_cache([], td, metadata=_valid_cache_metadata("a" * 64))
            save_feature_cache([ch], td, metadata=_valid_cache_metadata("a" * 64))
            loaded, meta = load_feature_cache(td)
            lc = loaded[0]
            self.assertEqual(lc.segments, [])
            self.assertEqual(lc.x_exp.shape, (0, EXPLICIT_DIFF_DIM))
            self.assertEqual(lc.h_1p.shape, (0, c_hand))
            self.assertEqual(lc.d_1p.shape, (0, 2 * c_dp))
            for field in (
                "subunit_start_event_idx",
                "subunit_end_event_idx",
                "subunit_start_ms",
                "subunit_end_ms",
                "subunit_eff_bpm",
                "subunit_local_bpm_log_jump",
                "n_judged",
            ):
                self.assertEqual(getattr(lc, field).shape, (0,), msg=field)
            self.assertTrue(lc.has_soflan_meta)
            self.assertEqual(lc.slow_read_log.shape, (0,))
            self.assertEqual(lc.slow_read_log.dtype, np.float32)
            self.assertEqual(lc.no_rest_bpm_jump.shape, (0,))
            self.assertEqual(lc.no_rest_bpm_jump.dtype, np.float32)
            self.assertEqual(meta["n_subunits"], 0)

    def test_subunit_event_bounds_match_both_backbone_paths(self) -> None:
        model, cal = _tiny_model_and_calibrator(seed=5)
        cfg = SegmentationConfig(coord_layer="final")

        def _check(ev: ChartEvents) -> None:
            segs, units, _ = segment_chart(ev, model, cal, cfg)
            sus = build_subunits(ev, segs, units)
            ch = extract_chart_difficulty_features(ev, model, cal, seg_cfg=cfg)
            seg_by_idx = {s.segment_index: s for s in segs}
            seq_cache: dict[int, object] = {}
            for su in sus:
                self.assertEqual(
                    su.start_event_idx,
                    int(np.searchsorted(ev.times_ms, su.start_ms, side="left")),
                )
                self.assertEqual(
                    su.end_event_idx,
                    int(np.searchsorted(ev.times_ms, su.end_ms, side="left")),
                )
                self.assertEqual(su.segment_start_event_idx, seg_by_idx[su.segment_index].start_event_idx)
                if su.is_rest:
                    continue
                seg = seg_by_idx[su.segment_index]
                if seg.segment_index not in seq_cache:
                    seq_cache[seg.segment_index] = extract_full_chart_sequences(
                        model,
                        ev,
                        start_ms=seg.start_ms,
                        end_ms=seg.end_ms,
                        coord_layer=cal.coord_layer,
                        window_ms=cfg.window_ms,
                        stride_ms=cfg.stride_ms,
                    )
                seqs = seq_cache[seg.segment_index]
                a1 = int(np.searchsorted(seqs.raw_idx_1p, su.start_event_idx, side="left"))
                b1 = int(np.searchsorted(seqs.raw_idx_1p, su.end_event_idx, side="left"))
                a2 = int(np.searchsorted(seqs.raw_idx_2p, su.start_event_idx, side="left"))
                b2 = int(np.searchsorted(seqs.raw_idx_2p, su.end_event_idx, side="left"))
                if b1 > a1:
                    self.assertTrue(bool(ch.has_ev_1p[su.subunit_index]))
                    self.assertLess(
                        float(
                            np.abs(
                                ch.h_1p[su.subunit_index]
                                - seqs.hand_1p[a1:b1].mean(axis=0)
                            ).max()
                        ),
                        1e-6,
                    )
                if b2 > a2:
                    self.assertTrue(bool(ch.has_ev_2p[su.subunit_index]))
                    self.assertLess(
                        float(
                            np.abs(
                                ch.h_2p[su.subunit_index]
                                - seqs.hand_2p[a2:b2].mean(axis=0)
                            ).max()
                        ),
                        1e-6,
                    )

        # Short direct-encoded chart.
        short_rows = [
            (0.5 * i, {1: int(TAP), 15: int(TAP)} if i % 2 == 0 else {4: int(TAP), 10: int(TAP)})
            for i in range(16)
        ]
        _check(_make_chart(short_rows, bpm=150.0))
        # Very slow single-unit chart -> >16 s segment goes through the long fallback.
        long_rows = [
            (0.5 * i, {1: int(TAP), 15: int(TAP)}) for i in range(1, 8)
        ]
        long_ev = _make_chart(long_rows, bpm=10.0)
        long_segs, long_units, _ = segment_chart(long_ev, model, cal, cfg)
        long_sus = build_subunits(long_ev, long_segs, long_units)
        self.assertTrue(any(s.duration_ms > cfg.window_ms for s in long_segs))
        _check(long_ev)

    def test_soflan_jump_skips_short_empty_unit(self) -> None:
        lanes = np.zeros((2, RAW_DP_LANES), dtype=np.uint8)
        lanes[0, 1] = int(TAP)
        lanes[1, 1] = int(TAP)
        ev = ChartEvents(
            chart_id="soflan_short_empty",
            lanes=lanes,
            times_ms=np.array([990.0, 1050.0], dtype=np.float64),
            beats=np.array([3.5, 4.5], dtype=np.float64),
            bpm_beats=np.array([0.0, 4.0], dtype=np.float64),
            bpm_values=np.array([150.0, 300.0], dtype=np.float64),
            active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        slow_read, jump = compute_chart_soflan_metadata(
            ev,
            np.array([0.0, 4.0, 4.5]),
            np.array([4.0, 4.5, 8.0]),
            np.array([0.0, 1000.0, 1050.0]),
            np.array([1000.0, 1050.0, 2000.0]),
            np.array([False, True, False]),
        )
        self.assertEqual(slow_read.shape, (3,))
        self.assertAlmostEqual(float(jump[0]), 0.0, places=6)
        self.assertAlmostEqual(float(jump[1]), 0.0, places=6)
        self.assertAlmostEqual(float(jump[2]), math.log(2.0), places=6)

    def test_soflan_jump_skips_consecutive_empty_units(self) -> None:
        lanes = np.zeros((2, RAW_DP_LANES), dtype=np.uint8)
        lanes[0, 1] = int(TAP)
        lanes[1, 1] = int(TAP)
        ev = ChartEvents(
            chart_id="soflan_consecutive_empty",
            lanes=lanes,
            times_ms=np.array([990.0, 1050.0], dtype=np.float64),
            beats=np.array([3.5, 4.5], dtype=np.float64),
            bpm_beats=np.array([0.0, 4.0], dtype=np.float64),
            bpm_values=np.array([150.0, 300.0], dtype=np.float64),
            active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        _, jump = compute_chart_soflan_metadata(
            ev,
            np.array([0.0, 4.0, 4.1, 4.2]),
            np.array([4.0, 4.1, 4.2, 8.0]),
            np.array([0.0, 1000.0, 1010.0, 1020.0]),
            np.array([1000.0, 1010.0, 1020.0, 2000.0]),
            np.array([False, True, True, False]),
        )
        self.assertAlmostEqual(float(jump[3]), math.log(2.0), places=6)
        self.assertEqual(float(jump[:3].max()), 0.0)

    def test_soflan_gap_boundary_is_800ms(self) -> None:
        for gap_ms, expected in ((799.999, math.log(2.0)), (800.0, 0.0), (800.001, 0.0)):
            lanes = np.zeros((2, RAW_DP_LANES), dtype=np.uint8)
            lanes[0, 1] = int(TAP)
            lanes[1, 1] = int(TAP)
            ev = ChartEvents(
                chart_id="soflan_gap",
                lanes=lanes,
                times_ms=np.array([1000.0, 1000.0 + gap_ms], dtype=np.float64),
                beats=np.array([3.9, 4.5], dtype=np.float64),
                bpm_beats=np.array([0.0, 4.0], dtype=np.float64),
                bpm_values=np.array([150.0, 300.0], dtype=np.float64),
                active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
            )
            _, jump = compute_chart_soflan_metadata(
                ev,
                np.array([0.0, 4.5]),
                np.array([4.0, 8.0]),
                np.array([0.0, 1000.0]),
                np.array([1000.0, 3000.0]),
                np.array([False, False]),
            )
            self.assertAlmostEqual(float(jump[1]), expected, places=6, msg=f"gap={gap_ms}")
            self.assertAlmostEqual(float(jump[0]), 0.0, places=6)

    def test_soflan_uses_maximum_jump_per_destination(self) -> None:
        lanes = np.zeros((4, RAW_DP_LANES), dtype=np.uint8)
        lanes[:, 1] = int(TAP)
        ev = ChartEvents(
            chart_id="soflan_max",
            lanes=lanes,
            times_ms=np.array([990.0, 1050.0, 1080.0, 1120.0], dtype=np.float64),
            beats=np.array([3.9, 4.5, 4.9, 5.5], dtype=np.float64),
            bpm_beats=np.array([0.0, 4.0, 5.0], dtype=np.float64),
            bpm_values=np.array([100.0, 200.0, 800.0], dtype=np.float64),
            active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        _, jump = compute_chart_soflan_metadata(
            ev,
            np.array([0.0, 4.0]),
            np.array([4.0, 8.0]),
            np.array([0.0, 1000.0]),
            np.array([1000.0, 3000.0]),
            np.array([False, False]),
        )
        self.assertAlmostEqual(float(jump[1]), math.log(4.0), places=6)
        self.assertAlmostEqual(float(jump[0]), 0.0, places=6)

    def test_slow_read_strict_two_percent_threshold(self) -> None:
        lanes = np.zeros((1, RAW_DP_LANES), dtype=np.uint8)
        lanes[0, 1] = int(TAP)
        lanes[0, 15] = int(TAP)
        ev = ChartEvents(
            chart_id="slow_read",
            lanes=lanes,
            times_ms=np.array([0.0], dtype=np.float64),
            beats=np.array([0.0], dtype=np.float64),
            bpm_beats=np.array([0.0, 4.0], dtype=np.float64),
            bpm_values=np.array([100.0, 150.0], dtype=np.float64),
            active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        for ratio, expected in (
            (1.0199, 0.0),
            (1.02, 0.0),
            (1.0201, math.log(1.0201)),
        ):
            slow_read, _ = compute_chart_soflan_metadata(
                ev,
                np.array([0.0]),
                np.array([4.0]),
                np.array([0.0]),
                np.array([1600.0 * ratio]),
                np.array([False]),
            )
            self.assertAlmostEqual(float(slow_read[0]), expected, places=5, msg=f"R={ratio}")

    def test_local_bpm_jump_resets_at_segment_boundary(self) -> None:
        lanes = np.zeros((3, RAW_DP_LANES), dtype=np.uint8)
        lanes[0, 1] = int(TAP)
        lanes[1, 1] = int(TAP)
        lanes[2, 15] = int(TAP)
        ev = ChartEvents(
            chart_id="bpm_boundary",
            lanes=lanes,
            times_ms=np.array([0.0, 2400.0, 3000.0], dtype=np.float64),
            beats=np.array([0.0, 4.0, 6.0], dtype=np.float64),
            bpm_beats=np.array([0.0, 4.0], dtype=np.float64),
            bpm_values=np.array([100.0, 200.0], dtype=np.float64),
            active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        units = build_atomic_units(ev, SegmentationConfig(rest_gap_ms=10000.0))
        self.assertEqual(len(units), 2)
        self.assertAlmostEqual(units[1].start_bpm_log_jump, math.log(2.0), places=6)

        def _segment(idx: int, u0: int, u1: int) -> ChartSegment:
            first, last = units[u0], units[u1 - 1]
            dur_ms = last.end_ms - first.start_ms
            return ChartSegment(
                segment_index=idx,
                unit_start=u0,
                unit_end=u1,
                start_beat=first.start_beat,
                end_beat=last.end_beat,
                start_ms=first.start_ms,
                end_ms=last.end_ms,
                n_events=sum(u.n_events for u in units[u0:u1]),
                events_per_sec=0.0,
                eff_bpm=60_000.0 * (last.end_beat - first.start_beat) / dur_ms,
                has_hold=False,
                is_rest=False,
                split_reason="start",
                boundary_score=0.0,
                axis_deltas={},
                start_event_idx=first.start_event_idx,
                end_event_idx=last.end_event_idx,
            )

        split_sus = build_subunits(ev, [_segment(0, 0, 1), _segment(1, 1, 2)], units)
        first_of_seg1 = [su for su in split_sus if su.segment_index == 1][0]
        self.assertEqual(first_of_seg1.local_bpm_log_jump, 0.0)

        merged_sus = build_subunits(ev, [_segment(0, 0, 2)], units)
        second_in_seg = [su for su in merged_sus if su.segment_index == 0][1]
        self.assertAlmostEqual(second_in_seg.local_bpm_log_jump, math.log(2.0), places=6)

    def test_cross_subunit_transition_counts_destination_only(self) -> None:
        times = np.array([0.0, 100.0, 200.0], dtype=np.float64)
        onsets = np.zeros((3, 8), dtype=bool)
        onsets[:, 1] = True
        counts_from_one = _count_hand_transitions(times, onsets, destination_start=1)
        self.assertEqual(int(counts_from_one[0]), 2)
        counts_from_two = _count_hand_transitions(times, onsets, destination_start=2)
        self.assertEqual(int(counts_from_two[0]), 1)
        counts_from_three = _count_hand_transitions(times, onsets, destination_start=3)
        self.assertEqual(int(counts_from_three[0]), 0)

    def test_transition_thresholds_are_inclusive(self) -> None:
        def _onset(*keys: int) -> np.ndarray:
            row = np.zeros(8, dtype=bool)
            for k in keys:
                row[k] = True
            return row

        cases = (
            (0, 180.0, _onset(1), _onset(1)),
            (1, 150.0, _onset(0), _onset(1)),
            (2, 180.0, _onset(0), _onset(0)),
            (3, 120.0, _onset(0), _onset(0)),
            (4, 250.0, _onset(0), _onset(4)),
            (5, 160.0, _onset(2), _onset(3)),
        )
        for feature_idx, threshold, row_a, row_b in cases:
            observed = []
            for dt in (threshold - 0.001, threshold, threshold + 0.001):
                onsets = np.stack((row_a, row_b), axis=0)
                counts = _count_hand_transitions(
                    np.array([0.0, dt], dtype=np.float64), onsets, destination_start=0
                )
                observed.append(int(counts[feature_idx]))
            self.assertEqual(observed, [1, 1, 0], msg=f"feature={feature_idx}")

    def test_transition_context_never_crosses_segment(self) -> None:
        lanes = np.zeros((3, RAW_DP_LANES), dtype=np.uint8)
        lanes[0, 0] = int(TAP)  # 1P scratch in prior segment
        lanes[1, 1] = int(TAP)  # 1P key1 near boundary
        lanes[2, 1] = int(TAP)  # 1P key1 later in the same segment
        ev = ChartEvents(
            chart_id="context_boundary",
            lanes=lanes,
            times_ms=np.array([0.0, 100.0, 250.0], dtype=np.float64),
            beats=np.array([0.0, 1.0, 1.5], dtype=np.float64),
            bpm_beats=np.array([0.0], dtype=np.float64),
            bpm_values=np.array([150.0], dtype=np.float64),
            active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )

        def _su(segment_start: int) -> SubUnit:
            return SubUnit(
                subunit_index=0,
                segment_index=1,
                start_event_idx=1,
                end_event_idx=3,
                segment_start_event_idx=segment_start,
                start_beat=1.0,
                end_beat=2.0,
                start_ms=100.0,
                end_ms=400.0,
                eff_bpm=150.0,
                local_bpm_log_jump=0.0,
                is_rest=False,
                n_judged=2.0,
                duration_s=0.3,
                hcn_lane_s=0.0,
                cn_lane_s=0.0,
            )

        idx_jack = EXPLICIT_DIFF_NAMES.index("jack_rate_1p")
        idx_fast = EXPLICIT_DIFF_NAMES.index("fast_landing_rate_1p")
        bounded = compute_subunit_explicit_features(ev, _su(1))
        unbounded = compute_subunit_explicit_features(ev, _su(0))
        self.assertAlmostEqual(float(bounded[idx_jack]), 1.0 / 0.3, places=5)
        self.assertAlmostEqual(float(bounded[idx_fast]), 0.0, places=6)
        self.assertGreater(float(unbounded[idx_fast]), 0.0)

    def test_jack_and_scratch_ignore_intervening_other_keys(self) -> None:
        times = np.array([0.0, 50.0, 100.0], dtype=np.float64)
        jack_onsets = np.zeros((3, 8), dtype=bool)
        jack_onsets[0, 1] = True
        jack_onsets[1, 2] = True
        jack_onsets[2, 1] = True
        jack_counts = _count_hand_transitions(times, jack_onsets, destination_start=0)
        self.assertEqual(int(jack_counts[0]), 1)

        scr_onsets = np.zeros((3, 8), dtype=bool)
        scr_onsets[0, 0] = True
        scr_onsets[1, 2] = True
        scr_onsets[2, 0] = True
        scr_counts = _count_hand_transitions(times, scr_onsets, destination_start=0)
        self.assertEqual(int(scr_counts[2]), 1)
        self.assertEqual(int(scr_counts[3]), 1)

    def test_ring_trill_requires_exclusive_two_three(self) -> None:
        def _row(*keys: int) -> np.ndarray:
            row = np.zeros(8, dtype=bool)
            for k in keys:
                row[k] = True
            return row

        cases = (
            ((2,), (3,), 1),
            ((3,), (2,), 1),
            ((2,), (2, 3), 0),
            ((2, 3), (3,), 0),
            ((2, 5), (3,), 1),
            ((0, 2), (3,), 1),
        )
        for keys_a, keys_b, expected in cases:
            onsets = np.stack((_row(*keys_a), _row(*keys_b)), axis=0)
            counts = _count_hand_transitions(
                np.array([0.0, 100.0], dtype=np.float64), onsets, destination_start=0
            )
            self.assertEqual(int(counts[5]), expected, msg=f"{keys_a}->{keys_b}")

    def test_wide_17_requires_both_outer_keys(self) -> None:
        lanes = np.zeros((4, RAW_DP_LANES), dtype=np.uint8)
        lanes[0, 1] = int(TAP)
        lanes[0, 6] = int(TAP)
        lanes[1, 2] = int(TAP)
        lanes[1, 7] = int(TAP)
        lanes[2, 1] = int(TAP)
        lanes[2, 7] = int(TAP)
        lanes[3, 1] = int(TAP)
        lanes[3, 4] = int(TAP)
        lanes[3, 7] = int(TAP)
        ev = ChartEvents(
            chart_id="wide17",
            lanes=lanes,
            times_ms=np.array([0.0, 500.0, 1000.0, 1500.0], dtype=np.float64),
            beats=np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
            bpm_beats=np.array([0.0], dtype=np.float64),
            bpm_values=np.array([150.0], dtype=np.float64),
            active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        su = SubUnit(
            subunit_index=0,
            segment_index=0,
            start_event_idx=0,
            end_event_idx=4,
            segment_start_event_idx=0,
            start_beat=0.0,
            end_beat=4.0,
            start_ms=0.0,
            end_ms=2000.0,
            eff_bpm=150.0,
            local_bpm_log_jump=0.0,
            is_rest=False,
            n_judged=9.0,
            duration_s=2.0,
            hcn_lane_s=0.0,
            cn_lane_s=0.0,
        )
        feat = compute_subunit_explicit_features(ev, su)
        idx = EXPLICIT_DIFF_NAMES.index("log_wide_17_1p")
        self.assertAlmostEqual(float(feat[idx]), math.log1p(2.0 / 2.0), places=5)

    def test_release_tap_counts_two_judgments_one_onset(self) -> None:
        lanes = np.zeros((2, RAW_DP_LANES), dtype=np.uint8)
        lanes[0, 1] = int(HOLD_START)
        lanes[1, 1] = int(HOLD_END)
        lanes[1, 2] = int(TAP)
        ev = ChartEvents(
            chart_id="release_tap",
            lanes=lanes,
            times_ms=np.array([0.0, 100.0], dtype=np.float64),
            beats=np.array([0.0, 0.25], dtype=np.float64),
            bpm_beats=np.array([0.0], dtype=np.float64),
            bpm_values=np.array([150.0], dtype=np.float64),
            active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        su = SubUnit(
            subunit_index=0,
            segment_index=0,
            start_event_idx=1,
            end_event_idx=2,
            segment_start_event_idx=0,
            start_beat=0.25,
            end_beat=0.5,
            start_ms=100.0,
            end_ms=400.0,
            eff_bpm=150.0,
            local_bpm_log_jump=0.0,
            is_rest=False,
            n_judged=2.0,
            duration_s=0.3,
            hcn_lane_s=0.0,
            cn_lane_s=0.0,
        )
        feat = compute_subunit_explicit_features(ev, su)
        idx_judged = EXPLICIT_DIFF_NAMES.index("log_judged_rate_1p")
        idx_groups = EXPLICIT_DIFF_NAMES.index("log_onset_group_rate")
        self.assertAlmostEqual(float(feat[idx_judged]), math.log1p(2.0 / 0.3), places=5)
        self.assertAlmostEqual(float(feat[idx_groups]), math.log1p(1.0 / 0.3), places=5)


if __name__ == "__main__":
    unittest.main()
