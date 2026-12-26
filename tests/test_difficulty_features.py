"""Offline synthetic tests for sub-unit difficulty feature extraction and cache safety."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from iidx_dp.corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
)
from iidx_dp.difficulty_features import (
    EXPLICIT_DIFF_DIM,
    EXPLICIT_DIFF_NAMES,
    EXPLICIT_PAIR_INDICES,
    EXPLICIT_SIGNED_INDICES,
    build_dp12_feature_cache,
    build_subunits,
    compute_subunit_explicit_features,
    extract_chart_difficulty_features,
    load_feature_cache,
    save_feature_cache,
)
from iidx_dp.dp_model import DPFusionModel
from iidx_dp.dp_readout import DPReadoutCalibrator
from iidx_dp.dp_segmentation import SegmentationConfig, build_atomic_units, segment_chart
from iidx_dp.hand_model import HandModel
from iidx_dp.hand_readout import HandReadoutCalibrator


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
        with tempfile.TemporaryDirectory() as td:
            save_feature_cache([ch], td, metadata={"corpus_fingerprint": "abc"})
            loaded, meta = load_feature_cache(td)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(meta["corpus_fingerprint"], "abc")
            self.assertEqual(loaded[0].x_exp.shape[1], EXPLICIT_DIFF_DIM)
            self.assertLess(float(np.abs(loaded[0].x_exp - ch.x_exp).max()), 1e-6)
            self.assertAlmostEqual(loaded[0].labels["hc"], 8.2, places=5)

            with self.assertRaises(ValueError):
                build_dp12_feature_cache("nonexistent", "nonexistent", Path(td) / "bad", splits=("test",))


if __name__ == "__main__":
    unittest.main()
