"""Offline synthetic unit tests for Stage 2 two-hand DP chart segmentation."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
from types import SimpleNamespace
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
    SealedSplitError,
    time_at_beat,
)
from iidx_dp.dp_masking import extract_dp_window, mask_dp, unmasked_dp_inputs
from iidx_dp.dp_model import DPFusionModel
from iidx_dp.dp_readout import (
    DPReadoutCalibrator,
    dp_explicit_features,
    extract_dp_sequences,
    grouped_event_log_rate,
)
from iidx_dp.dp_segmentation import (
    AtomicUnit,
    SegmentationConfig,
    UnitFeatures,
    build_atomic_units,
    compute_unit_features,
    encode_segments,
    extract_full_chart_sequences,
    segment_chart,
    segment_units_dp,
)
from iidx_dp.hand_model import HandModel
from iidx_dp.hand_readout import HandReadoutCalibrator
from iidx_dp.readout_cache import (
    dp_calibrator_key,
    load_or_fit_dp_calibrator,
    sha256_file,
)
from iidx_dp.build_seg_index import INDEX_AXES, index_chart_segments
from iidx_dp.dp_search_server import SearchIndex, render_passage_ms_svg
from iidx_dp.preview_segmentation import summarize_segmentation_stats


def _mirror_chart(ev: ChartEvents) -> ChartEvents:
    return ChartEvents(
        chart_id=ev.chart_id + "_mir",
        lanes=ev.lanes[:, ::-1].copy(),
        times_ms=ev.times_ms.copy(),
        beats=ev.beats.copy(),
        bpm_beats=ev.bpm_beats.copy(),
        bpm_values=ev.bpm_values.copy(),
        active_at_start=ev.active_at_start[::-1].copy(),
    )


def _chart_from_events(
    beat_rows: list[tuple[float, dict[int, int]]],
    *,
    bpm_beats: tuple[float, ...] = (0.0,),
    bpm_values: tuple[float, ...] = (150.0,),
    active_at_start: dict[int, int] | None = None,
    time_jitter_ms: float = 0.0,
    chart_id: str = "syn",
) -> ChartEvents:
    b_arr = np.asarray(bpm_beats, dtype=np.float64)
    v_arr = np.asarray(bpm_values, dtype=np.float64)
    init = np.zeros(RAW_DP_LANES, dtype=np.uint8)
    if active_at_start:
        for col, mask in active_at_start.items():
            init[col] = np.uint8(mask)
    stub = ChartEvents(
        chart_id,
        np.zeros((0, RAW_DP_LANES), dtype=np.uint8),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        b_arr,
        v_arr,
        init,
    )
    beat_rows = sorted(beat_rows, key=lambda x: x[0])
    n = len(beat_rows)
    lanes = np.zeros((n, RAW_DP_LANES), dtype=np.uint8)
    beats = np.zeros(n, dtype=np.float64)
    times = np.zeros(n, dtype=np.float64)
    for i, (b, cols) in enumerate(beat_rows):
        beats[i] = float(b)
        times[i] = max(0.0, time_at_beat(stub, float(b)) + time_jitter_ms)
        for col, mask in cols.items():
            lanes[i, col] = np.uint8(mask)
    return ChartEvents(chart_id, lanes, times, beats, b_arr, v_arr, init)


def _dummy_calibrator(c_hand: int = 16, c_dp: int = 24) -> DPReadoutCalibrator:
    hand_cal = HandReadoutCalibrator(
        layer="mid",
        mode="ms_rate_resid",
        pattern_mean=np.zeros(2 * c_hand, dtype=np.float64),
        lane_mean=np.full(8, 0.125, dtype=np.float64),
        lane_proj=np.zeros((8, 2 * c_hand), dtype=np.float64),
        resid_alpha=1.0,
        rate_mean=2.0,
        rate_std=0.5,
        rate_weight=0.35,
        hold_mean=np.zeros(8, dtype=np.float64),
        hold_std=np.ones(8, dtype=np.float64),
    )
    return DPReadoutCalibrator(
        coord_layer="final",
        hand_calibrator=hand_cal,
        coord_mean=np.zeros(6 * c_dp, dtype=np.float64),
        rate_mean=2.0,
        rate_std=0.5,
        explicit_mean=np.zeros(24, dtype=np.float64),
        explicit_std=np.ones(24, dtype=np.float64),
        rate_weight=0.35,
    )


class TestDPSegmentation(unittest.TestCase):
    def test_unmasked_encoding_preserves_release_tap(self) -> None:
        ev = _chart_from_events([
            (0.0, {1: int(TAP)}),
            (1.0, {3: int(HOLD_START)}),
            (2.0, {3: int(HOLD_ACTIVE)}),
            (4.0, {3: int(HOLD_END | TAP)}),
        ])
        c1, c2 = extract_dp_window(ev, 0.0, time_at_beat(ev, 5.0))
        dp = unmasked_dp_inputs(c1, c2)
        release_rows = np.flatnonzero(dp.hand_1p.holds[:, 3, 4] > 0)
        self.assertEqual(len(release_rows), 1)
        row = int(release_rows[0])
        self.assertEqual(dp.hand_1p.holds[row, 3, 4], 1.0)
        self.assertEqual(dp.hand_1p.taps[row, 3], 1.0)

    @classmethod
    def setUpClass(cls) -> None:
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self) -> None:
        torch.manual_seed(17)
        hand = HandModel(timing=True, channels=16, transformer_layers=2, dropout=0.1)
        self.model = DPFusionModel(hand, d_model=24, n_layers=3, heads=4, dropout=0.1).eval()
        self.calibrator = _dummy_calibrator(c_hand=16, c_dp=24)

    def test_build_atomic_units_empty_standard_and_boundary_rounding(self) -> None:
        empty = _chart_from_events([])
        self.assertEqual(build_atomic_units(empty), [])

        # Empty event list with active entering hold creates a single 1-bar hold unit (not 2 bars).
        init_hold = _chart_from_events([], active_at_start={2: int(HOLD_ACTIVE)})
        init_units = build_atomic_units(init_hold)
        self.assertEqual(len(init_units), 1)
        self.assertEqual((init_units[0].start_beat, init_units[0].end_beat), (0.0, 4.0))
        self.assertTrue(init_units[0].has_hold)
        self.assertFalse(init_units[0].is_rest)

        # Notes starting at beat 4 and ending at beat 16 with -1e-7 ms float rounding:
        # first note must NOT be dropped and trailing empty bar must be trimmed.
        rows = [(b, {1: int(TAP), 14: int(TAP)}) for b in np.linspace(4.0, 16.0, 13)]
        ev = _chart_from_events(rows, bpm_values=(150.0,), time_jitter_ms=-1e-7)
        units = build_atomic_units(ev)
        self.assertEqual(
            [(u.start_beat, u.end_beat) for u in units],
            [(4, 8), (8, 12), (12, 16), (16, 20)],
        )
        self.assertEqual(sum(u.n_events for u in units), 13)
        self.assertTrue(all(not u.is_rest for u in units))

    def test_build_atomic_units_exact_barline_boundaries(self) -> None:
        # 150 BPM => 4 beats = 1600 ms. Events on every bar line must start the next bar,
        # including an exact terminal bar-line event which receives its own trailing bar.
        rows = [(float(b), {1: int(TAP), 14: int(TAP)}) for b in (0.0, 4.0, 8.0, 12.0, 16.0)]
        ev = _chart_from_events(rows, bpm_values=(150.0,))
        units = build_atomic_units(ev)
        self.assertEqual(
            [(u.start_beat, u.end_beat) for u in units],
            [(0.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0)],
        )
        self.assertEqual([(u.start_event_idx, u.end_event_idx) for u in units], [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])
        self.assertEqual([u.n_events for u in units], [1, 1, 1, 1, 1])
        for k, unit in enumerate(units):
            self.assertAlmostEqual(unit.start_ms, k * 1600.0, places=9)
            self.assertAlmostEqual(unit.end_ms, (k + 1) * 1600.0, places=9)

    def test_build_atomic_units_soflan_rest_and_bridged_hold(self) -> None:
        # Mid-bar BPM jump at beat 6.0 (120 -> 180) plus a hold-free long rest from beat 10 to 16.
        rows: list[tuple[float, dict[int, int]]] = [
            (0.0, {1: int(TAP)}),
            (2.0, {2: int(TAP)}),
            (5.0, {3: int(TAP)}),
            (6.0, {4: int(TAP)}),
            (8.0, {5: int(TAP)}),
            (9.0, {6: int(TAP)}),
            # Hold-free silence from beat 9.0 to 16.0 at 180 BPM = 2333 ms >= 1500 ms.
            (16.0, {1: int(TAP)}),
            (18.0, {2: int(TAP)}),
        ]
        ev = _chart_from_events(rows, bpm_beats=(0.0, 6.0), bpm_values=(120.0, 180.0))
        units = build_atomic_units(ev)
        starts = [u.start_beat for u in units]
        self.assertIn(6.0, starts)
        bpm_unit = next(u for u in units if abs(u.start_beat - 6.0) < 1e-6)
        self.assertGreater(bpm_unit.start_bpm_log_jump, 0.20)
        rest_units = [u for u in units if u.is_rest]
        self.assertTrue(len(rest_units) >= 1)
        self.assertTrue(all(u.start_beat >= 10.0 and u.end_beat <= 16.0 for u in rest_units))

        # Now bridge a >2.0 s gap (beat 4 -> 12 at 120 BPM = 4.0 s) with an active CN hold.
        cn_start = int(HOLD_START) | (0 << HOLD_KIND_SHIFT)
        cn_end = int(HOLD_END) | (0 << HOLD_KIND_SHIFT)
        held_rows = [
            (0.0, {1: int(TAP)}),
            (4.0, {2: cn_start}),
            (12.0, {2: cn_end, 10: int(TAP)}),
            (15.0, {11: int(TAP)}),
        ]
        ev_held = _chart_from_events(held_rows, bpm_values=(120.0,))
        held_units = build_atomic_units(ev_held)
        mid_bar = next(u for u in held_units if u.start_beat == 8.0 and u.end_beat == 12.0)
        self.assertTrue(mid_bar.has_hold)
        self.assertFalse(mid_bar.is_rest)

    def test_extract_full_chart_sequences_single_parity_and_multi_window(self) -> None:
        # Short chart (8 s <= 16 s): exact parity with direct extract_dp_sequences.
        short_rows = [(i * 0.5, {1 + (i % 7): int(TAP), 8 + ((i * 2) % 7): int(TAP)}) for i in range(32)]
        ev_short = _chart_from_events(short_rows, bpm_values=(120.0,))
        end_ms = time_at_beat(ev_short, 16.0)
        stitched = extract_full_chart_sequences(
            self.model, ev_short, start_ms=0.0, end_ms=end_ms, coord_layer="final"
        )
        c1, c2 = extract_dp_window(ev_short, 0.0, end_ms)
        dp_in = mask_dp(c1, c2, target_side=-1, task="none").inputs
        hands, coords = extract_dp_sequences(self.model, [dp_in], coord_layer="final")
        np.testing.assert_allclose(stitched.hand_1p, hands[0][0], atol=1e-6)
        np.testing.assert_allclose(stitched.hand_2p, hands[0][1], atol=1e-6)
        np.testing.assert_allclose(stitched.coord_1p, coords[0][0], atol=1e-6)
        np.testing.assert_allclose(stitched.coord_2p, coords[0][1], atol=1e-6)

        # Long chart (~48 s > 16 s) with a CN hold spanning the 16 s window boundary
        # plus a coincident release+start (HOLD_END | HOLD_START) on lane 7.
        long_rows: list[tuple[float, dict[int, int]]] = []
        cn_start = int(HOLD_START) | (0 << HOLD_KIND_SHIFT)
        cn_active = int(HOLD_ACTIVE) | (0 << HOLD_KIND_SHIFT)
        cn_end = int(HOLD_END) | (0 << HOLD_KIND_SHIFT)
        cn_junction = int(HOLD_END | HOLD_START) | (0 << HOLD_KIND_SHIFT)
        for i in range(192):  # 96 beats at 120 BPM = 48.0 s
            b = i * 0.5
            cols: dict[int, int] = {}
            if i % 2 == 0:
                cols[1 + (i % 6)] = int(TAP)
            if i % 3 == 0:
                cols[9 + (i % 6)] = int(TAP)
            if i == 60:  # beat 30.0 (15.0 s)
                cols[7] = cn_start
            elif 60 < i < 66:
                cols[7] = cn_active
            elif i == 66:  # beat 33.0 (16.5 s): coincident release + re-start
                cols[7] = cn_junction
            elif 66 < i < 70:
                cols[7] = cn_active
            elif i == 70:  # beat 35.0 (17.5 s)
                cols[7] = cn_end
            if cols:
                long_rows.append((b, cols))
        ev_long = _chart_from_events(long_rows, bpm_values=(120.0,))
        full_end = time_at_beat(ev_long, 96.0)
        seqs = extract_full_chart_sequences(
            self.model, ev_long, start_ms=0.0, end_ms=full_end, coord_layer="final"
        )
        full_c1, full_c2 = extract_dp_window(ev_long, 0.0, full_end)
        self.assertEqual(len(seqs.hand_1p), len(full_c1.taps))
        self.assertEqual(len(seqs.hand_2p), len(full_c2.taps))
        self.assertTrue(np.isfinite(seqs.coord_1p).all())
        self.assertTrue(np.isfinite(seqs.coord_2p).all())

        # Sliding-window tail epsilon regression: event at 24000.0000001 inside [0, 24000.0000005).
        tail_ev = ChartEvents(
            "tail",
            np.array([[1] + [0] * 15, [0, 1] + [0] * 14], dtype=np.uint8),
            np.array([100.0, 24_000.0000001], dtype=np.float64),
            np.array([0.2, 48.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([120.0], dtype=np.float64),
            np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        tail_seqs = extract_full_chart_sequences(
            self.model, tail_ev, start_ms=0.0, end_ms=24_000.0000005, coord_layer="final"
        )
        self.assertEqual(len(tail_seqs.hand_1p), 2)

    def test_exact_mirror_invariance_end_to_end(self) -> None:
        # Asymmetric 1P (scratch + CN with HOLD_ACTIVE on interior rows) vs 2P (dense keys).
        rows: list[tuple[float, dict[int, int]]] = []
        cn_s = int(HOLD_START) | (0 << HOLD_KIND_SHIFT)
        cn_a = int(HOLD_ACTIVE) | (0 << HOLD_KIND_SHIFT)
        cn_e = int(HOLD_END) | (0 << HOLD_KIND_SHIFT)
        for bar in range(16):
            for step in range(4):
                b = bar * 4.0 + step
                cols: dict[int, int] = {}
                if bar < 8:
                    cols[0 if step == 0 else 1 + step] = int(TAP)
                    cols[14 - step] = int(TAP)
                else:
                    cols[2 + (step % 4)] = int(TAP)
                    cols[15 if step == 2 else 8 + step] = int(TAP)
                if bar == 4 and step == 0:
                    cols[6] = cn_s
                elif (bar == 4 and step > 0) or bar == 5:
                    cols[6] = cn_a
                elif bar == 6 and step == 0:
                    cols[6] = cn_e
                rows.append((b, cols))
        ev = _chart_from_events(rows, bpm_values=(150.0,))
        ev_mir = _mirror_chart(ev)
        cfg = SegmentationConfig(coord_layer="final", split_penalty=0.55)

        segs_a, units_a, feats_a = segment_chart(ev, self.model, self.calibrator, cfg)
        segs_b, units_b, feats_b = segment_chart(ev_mir, self.model, self.calibrator, cfg)

        self.assertEqual(
            [(u.start_beat, u.end_beat, u.is_rest) for u in units_a],
            [(u.start_beat, u.end_beat, u.is_rest) for u in units_b],
        )
        np.testing.assert_allclose(feats_a.combined, feats_b.combined, atol=1e-5, rtol=0)
        self.assertEqual(
            [(s.start_beat, s.end_beat, s.is_rest, s.split_reason) for s in segs_a],
            [(s.start_beat, s.end_beat, s.is_rest, s.split_reason) for s in segs_b],
        )

        emb_a = encode_segments(ev, segs_a, self.model, self.calibrator)
        emb_b = encode_segments(ev_mir, segs_b, self.model, self.calibrator)
        for key in ("hand_pattern", "dp_coord", "dp_explicit"):
            np.testing.assert_allclose(emb_a[key], emb_b[key], atol=1e-5, rtol=0)

    def test_unit_intensity_uses_calibrator_rate_definition(self) -> None:
        # Synchronous two-hand taps where two rows fall inside one 0.5 ms group:
        # n_events = 4 rows but only G = 3 event groups.
        rows = [
            (float(beat), {1: int(TAP), 9: int(TAP)})
            for beat in (0.0, 0.001, 1.0, 3.0)
        ]
        ev = _chart_from_events(rows, bpm_values=(150.0,))
        units = build_atomic_units(ev, SegmentationConfig(coord_layer="final"))
        self.assertEqual(len(units), 1)
        unit = units[0]
        self.assertEqual(unit.n_events, 4)

        seqs = extract_full_chart_sequences(
            self.model,
            ev,
            start_ms=unit.start_ms,
            end_ms=unit.end_ms,
            coord_layer="final",
        )
        feats = compute_unit_features(
            ev,
            units,
            seqs,
            self.calibrator,
            SegmentationConfig(coord_layer="final"),
        )
        c1, c2 = extract_dp_window(ev, unit.start_ms, unit.end_ms)
        dp_in = unmasked_dp_inputs(c1, c2)
        raw_e = dp_explicit_features(dp_in)
        all_times = np.concatenate(
            (
                dp_in.hand_1p.visible_times_ms,
                dp_in.hand_2p.visible_times_ms,
            )
        ).astype(np.float64)
        self.assertEqual(len(all_times), 8)
        self.assertEqual(len(np.unique(all_times)), 4)
        self.assertAlmostEqual(
            float(raw_e[22]), grouped_event_log_rate(all_times), places=6
        )
        self.assertNotAlmostEqual(
            float(raw_e[22]),
            math.log1p(
                unit.n_events / ((unit.end_ms - unit.start_ms) / 1000.0)
            ),
            places=6,
        )
        np.testing.assert_array_equal(feats.explicit_raw[0], raw_e)

        cal = self.calibrator
        expected_rate_z = float(
            np.clip(
                (float(raw_e[22]) - cal.rate_mean) / cal.rate_std, -3.0, 3.0
            )
        )
        cfg = SegmentationConfig(coord_layer="final")
        w_total = (
            cfg.weight_hand_pattern
            + cfg.weight_dp_coord
            + cfg.weight_dp_explicit
            + cfg.weight_intensity
        )
        s_int = math.sqrt(cfg.weight_intensity / w_total)
        actual_rate_component = float(
            feats.combined[0, feats.slices["intensity"]][0]
        )
        self.assertAlmostEqual(actual_rate_component, s_int * 0.5 * expected_rate_z)
        # Descriptive metadata remains n_events / duration_s.
        self.assertAlmostEqual(
            float(feats.events_per_sec[0]),
            4.0 / ((unit.end_ms - unit.start_ms) / 1000.0),
        )

    def test_calibrator_key_and_provenance_sidecar(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_a = root / "a.pt"
            ckpt_a.write_bytes(b"checkpoint-bytes")
            ckpt_copy = root / "copy.pt"
            ckpt_copy.write_bytes(b"checkpoint-bytes")
            ckpt_b = root / "b.pt"
            ckpt_b.write_bytes(b"different-bytes")
            corpus_fp = "f" * 64
            common = dict(
                corpus_fingerprint=corpus_fp,
                coord_layer="final",
                center_crops=512,
                seed=20261226,
            )
            key_a = dp_calibrator_key(
                checkpoint_sha256=sha256_file(ckpt_a), **common
            )
            key_copy = dp_calibrator_key(
                checkpoint_sha256=sha256_file(ckpt_copy), **common
            )
            key_b = dp_calibrator_key(
                checkpoint_sha256=sha256_file(ckpt_b), **common
            )
            self.assertEqual(len(key_a), 64)
            self.assertEqual(key_a, key_copy)
            self.assertNotEqual(key_a, key_b)

            cache_path = root / "calibrator_final.npz"
            self.calibrator.save(cache_path)
            payload = {
                "calibrator_key": key_a,
                "calibrator_sha256": sha256_file(cache_path),
                "schema_version": 2,
                "checkpoint_sha256": sha256_file(ckpt_a),
                "corpus_fingerprint": corpus_fp,
                "coord_layer": "final",
                "center_crops": 512,
                "seed": 20261226,
                "rate_policy": "group_span_250ms_v1",
                "boundary_policy_version": 2,
                "transition_policy_version": 2,
            }
            sidecar = cache_path.with_suffix(".json")
            sidecar.write_text(json.dumps(payload), encoding="utf-8")
            corpus = SimpleNamespace(fingerprint=corpus_fp)
            loaded = load_or_fit_dp_calibrator(
                self.model,
                corpus,
                checkpoint_path=ckpt_a,
                cache_path=cache_path,
                coord_layer="final",
            )
            self.assertEqual(loaded.coord_layer, self.calibrator.coord_layer)

            bad = dict(payload, calibrator_sha256="0" * 64)
            sidecar.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "Calibrator provenance mismatch"
            ):
                load_or_fit_dp_calibrator(
                    self.model,
                    corpus,
                    checkpoint_path=ckpt_a,
                    cache_path=cache_path,
                    coord_layer="final",
                )

            sidecar.unlink()
            with self.assertRaisesRegex(
                ValueError, "Calibrator provenance mismatch"
            ):
                load_or_fit_dp_calibrator(
                    self.model,
                    corpus,
                    checkpoint_path=ckpt_a,
                    cache_path=cache_path,
                    coord_layer="final",
                )

    def test_segment_units_dp_planted_transitions_caps_and_slow_bar(self) -> None:
        # Build 18 synthetic 1-bar units: [0..4) A, [4..8) B, [8..10) rest, [10..14) C, [14..18) D (BPM jump).
        units: list[AtomicUnit] = []
        d = 6
        z = np.zeros((18, d), dtype=np.float64)
        t = 0.0
        for i in range(18):
            is_rest = 8 <= i < 10
            bpm = 200.0 if i >= 14 else 150.0
            dur = 4.0 * 60_000.0 / bpm
            jump = abs(math.log(200.0 / 150.0)) if i == 14 else 0.0
            units.append(
                AtomicUnit(i, i * 4.0, (i + 1) * 4.0, t, t + dur, 0 if is_rest else 24, False, is_rest, bpm, True, jump)
            )
            t += dur
            if i < 4:
                z[i] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            elif i < 8:
                z[i] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
            elif is_rest:
                z[i] = 0.0
            elif i < 14:
                z[i] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            else:
                z[i] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.5]

        slices = {
            "hand_pattern": slice(0, 2),
            "dp_coord": slice(2, 4),
            "dp_explicit": slice(4, 5),
            "dp_hold": slice(4, 5),
            "dp_sync": slice(4, 5),
            "intensity": slice(5, 6),
        }
        feats = UnitFeatures(z, slices, np.zeros((18, 24), dtype=np.float32), np.full(18, 12.0))
        cfg = SegmentationConfig(split_penalty=0.70, short_segment_penalty=0.35)
        segs = segment_units_dp(units, feats, cfg)
        self.assertEqual(
            [(s.unit_start, s.unit_end, s.is_rest) for s in segs],
            [(0, 4, False), (4, 8, False), (8, 10, True), (10, 14, False), (14, 18, False)],
        )
        self.assertEqual(segs[2].split_reason, "rest")
        self.assertEqual(segs[3].split_reason, "rest")
        self.assertEqual(segs[4].split_reason, "bpm")

        # Homogeneous 12-bar block must split to satisfy max_segment_beats=32 (8 bars).
        hom_units = [
            AtomicUnit(i, i * 4.0, (i + 1) * 4.0, i * 1600.0, (i + 1) * 1600.0, 20, False, False, 150.0, True, 0.0)
            for i in range(12)
        ]
        hom_feats = UnitFeatures(np.ones((12, d)), slices, np.zeros((12, 24), dtype=np.float32), np.full(12, 12.5))
        hom_segs = segment_units_dp(hom_units, hom_feats, cfg)
        self.assertGreaterEqual(len(hom_segs), 2)
        self.assertTrue(all(s.n_bars <= 8.0 + 1e-6 and s.duration_ms <= 16_000.0 + 1e-6 for s in hom_segs))

        # Extreme slow single bar (> 16 s at 10 BPM) remains feasible without crashing.
        slow_units = [AtomicUnit(0, 0.0, 4.0, 0.0, 24_000.0, 10, False, False, 10.0, True, 0.0)]
        slow_feats = UnitFeatures(np.ones((1, d)), slices, np.zeros((1, 24), dtype=np.float32), np.array([0.4]))
        slow_segs = segment_units_dp(slow_units, slow_feats, cfg)
        self.assertEqual(len(slow_segs), 1)
        self.assertAlmostEqual(slow_segs[0].duration_ms, 24_000.0)

    def test_encode_segments_variable_length_rest_hold_only_and_long_fallback(self) -> None:
        # 10 BPM dense slow bar (24 s > 16 s fallback, events every 0.2 beats = 1.2 s < rest_gap)
        # + 150 BPM active bar + rest + hold-only bar + 150 BPM 2-bar section.
        cn_s = int(HOLD_START) | (0 << HOLD_KIND_SHIFT)
        cn_e = int(HOLD_END) | (0 << HOLD_KIND_SHIFT)
        rows: list[tuple[float, dict[int, int]]] = [
            (k * 0.2, {1 + (k % 7): int(TAP), 14 - (k % 7): int(TAP)}) for k in range(20)
        ]
        rows.extend([
            # Beat 4..8 at 150 BPM (1.6 s) active
            (4.5, {4: int(TAP), 11: int(TAP)}),
            (6.0, {5: int(TAP), 10: int(TAP)}),
            # Beat 8..16 at 150 BPM (3.2 s) hold-free rest
            # Beat 16..28 at 150 BPM: start CN at 16, sustain hold-only through [20, 24), end at 24.5
            (16.0, {2: cn_s, 13: int(TAP)}),
            (24.5, {2: cn_e, 12: int(TAP)}),
            (26.0, {3: int(TAP), 11: int(TAP)}),
        ])
        ev = _chart_from_events(rows, bpm_beats=(0.0, 4.0), bpm_values=(10.0, 150.0))
        cfg = SegmentationConfig(coord_layer="final", split_penalty=0.40)
        segs, _, _ = segment_chart(ev, self.model, self.calibrator, cfg)
        self.assertTrue(any(s.is_rest for s in segs))
        self.assertTrue(any(not s.is_rest and s.duration_ms > 16_000.0 for s in segs))
        self.assertTrue(any(not s.is_rest and s.duration_ms <= 16_000.0 for s in segs))

        emb = encode_segments(ev, segs, self.model, self.calibrator)
        for i, seg in enumerate(segs):
            for key in ("hand_pattern", "dp_coord", "dp_explicit"):
                vec = emb[key][i]
                self.assertTrue(np.isfinite(vec).all())
                norm = float(np.linalg.norm(vec))
                if seg.is_rest:
                    self.assertEqual(norm, 0.0)
                elif seg.n_events == 0 and seg.has_hold:
                    self.assertAlmostEqual(norm, 1.0 if key == "dp_explicit" else 0.0, places=5)
                else:
                    self.assertAlmostEqual(norm, 1.0, places=5)

        # Direct hold-only segment encoding preserves non-zero explicit hold vector.
        hold_only = _chart_from_events([], active_at_start={2: int(HOLD_ACTIVE)})
        ho_segs, _, _ = segment_chart(hold_only, self.model, self.calibrator, cfg)
        ho_emb = encode_segments(hold_only, ho_segs, self.model, self.calibrator)
        self.assertEqual(len(ho_segs), 1)
        self.assertAlmostEqual(float(np.linalg.norm(ho_emb["dp_explicit"][0])), 1.0, places=5)

        # Calibrator layer mismatch must raise ValueError.
        with self.assertRaises(ValueError):
            segment_chart(ev, self.model, self.calibrator, SegmentationConfig(coord_layer="mid"))

        stats = summarize_segmentation_stats([segs])
        self.assertEqual(stats["n_charts"], 1)
        self.assertEqual(stats["n_rest_segments"], sum(s.is_rest for s in segs))

        # Verify index_chart_segments returns aligned 4+1 L2-normalized axes and records.
        all_s, recs, idx_axes = index_chart_segments(
            ev,
            split="val",
            chart_idx=7,
            meta_row={"title": "Syn", "diftype": "[DP ANOTHER]", "level": 12, "song_group_id": "g0"},
            model=self.model,
            calibrator=self.calibrator,
            cfg=cfg,
        )
        self.assertEqual(len(all_s), len(segs))
        self.assertEqual(len(recs), sum(not s.is_rest for s in segs))
        for key in INDEX_AXES:
            self.assertEqual(idx_axes[key].shape[0], len(recs))
            self.assertEqual(idx_axes[key].dtype, np.float32)
            self.assertTrue(np.isfinite(idx_axes[key]).all())
        self.assertEqual(idx_axes["dp_hold"].shape[1], 16)
        self.assertEqual(idx_axes["dp_sync"].shape[1], 8)
        self.assertEqual(idx_axes["dp_explicit"].shape[1], 24)
        for i, rec in enumerate(recs):
            self.assertEqual(rec["split"], "val")
            self.assertEqual(rec["level"], 12)
            if rec["n_events"] > 0:
                for key in ("hand_pattern", "dp_coord", "dp_sync", "dp_explicit"):
                    self.assertAlmostEqual(float(np.linalg.norm(idx_axes[key][i])), 1.0, places=5)
                hold_norm = float(np.linalg.norm(idx_axes["dp_hold"][i]))
                if rec["has_hold"]:
                    self.assertAlmostEqual(hold_norm, 1.0, places=5)
                else:
                    self.assertIn(round(hold_norm, 4), (0.0, 1.0))

    def test_search_index_and_ms_svg_renderer(self) -> None:
        ev = _chart_from_events(
            [(0.0, {0: int(TAP), 14: int(TAP)}), (2.0, {3: int(HOLD_START)}), (4.0, {3: int(HOLD_END), 15: int(TAP)})],
            bpm_values=(150.0,),
        )
        svg = render_passage_ms_svg(ev, 0.0, 2000.0, start_beat=0.0, end_beat=5.0, mirror=False)
        svg_mir = render_passage_ms_svg(ev, 0.0, 2000.0, start_beat=0.0, end_beat=5.0, mirror=True)
        svg_past = render_passage_ms_svg(ev, 5000.0, 7000.0, mirror=False)
        self.assertIn("<svg", svg)
        self.assertIn("<svg", svg_past)
        self.assertIn("MIRROR", svg_mir)
        self.assertNotEqual(svg, svg_mir)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = [
                {
                    "id": 0, "split": "val", "chart_idx": 0, "chart_id": "c0", "song_group_id": "s0",
                    "title": "Song A", "diftype": "ANOTHER", "level": 12, "start_beat": 0.0, "end_beat": 16.0,
                    "start_bar": 0.0, "end_bar": 4.0, "n_bars": 4.0, "start_ms": 0.0, "end_ms": 6000.0,
                    "bpm": 160.0, "log_bpm": math.log(160.0), "n1": 20, "n2": 20, "n_events": 40,
                    "events_per_sec": 6.7, "has_hold": False, "sync": 0.5, "alt": 0.2, "balance": 0.9, "scratch": 0.1,
                },
                {
                    "id": 1, "split": "train", "chart_idx": 1, "chart_id": "c1", "song_group_id": "s1",
                    "title": "Song B", "diftype": "ANOTHER", "level": 12, "start_beat": 0.0, "end_beat": 8.0,
                    "start_bar": 0.0, "end_bar": 2.0, "n_bars": 2.0, "start_ms": 0.0, "end_ms": 3000.0,
                    "bpm": 162.0, "log_bpm": math.log(162.0), "n1": 15, "n2": 15, "n_events": 30,
                    "events_per_sec": 10.0, "has_hold": True, "sync": 0.6, "alt": 0.1, "balance": 0.9, "scratch": 0.0,
                },
            ]
            np.savez(
                root / "index.npz",
                hand_pattern=np.array([[1.0, 0.0], [0.9, math.sqrt(0.19)]], dtype=np.float32),
                dp_coord=np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
                dp_hold=np.eye(2, 16, dtype=np.float32),
                dp_sync=np.eye(2, 8, dtype=np.float32),
                dp_explicit=np.eye(2, 24, dtype=np.float32),
            )
            (root / "meta.json").write_text(
                json.dumps(
                    {
                        "index_schema_version": 2,
                        "test_sealed": True,
                        "corpus_fingerprint": "fp",
                        "records": records,
                    }
                ),
                encoding="utf-8",
            )
            idx = SearchIndex("seg", "Segmented", root, "fp")
            q, hits = idx.search(0, k=5, bpm_tol=0.10, exclude_same_song=True)
            self.assertEqual(q["title"], "Song A")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["title"], "Song B")

            # Must refuse unsealed test records.
            records[1]["split"] = "test"
            (root / "meta.json").write_text(
                json.dumps(
                    {
                        "index_schema_version": 2,
                        "test_sealed": True,
                        "corpus_fingerprint": "fp",
                        "records": records,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(SealedSplitError):
                SearchIndex("seg", "Segmented", root, "fp")


if __name__ == "__main__":
    unittest.main()
