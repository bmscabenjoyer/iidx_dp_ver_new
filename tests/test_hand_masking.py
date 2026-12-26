"""Synthetic acceptance tests starting from raw DP rows."""

import unittest

import numpy as np

from iidx_dp.corpus import HOLD_ACTIVE, HOLD_END, HOLD_KIND_SHIFT, HOLD_START, TAP, ChartEvents
from iidx_dp.hand_masking import TapConflictError, extract_hand, mask_hand, sample_mask


def chart(times, lanes=None):
    ms = np.asarray(times, dtype=np.float64)
    if lanes is None:
        lanes = np.zeros((len(ms), 16), dtype=np.uint8)
        lanes[:, 1] = TAP
    # Switch from 120 to 240 BPM at 250 ms.
    beats = ms / 500 + np.maximum(ms - 250, 0) / 500
    return ChartEvents(
        "synthetic", lanes, ms, beats, np.array([0., 0.5]),
        np.array([120., 240.]), np.zeros(16, dtype=np.uint8),
    )


class TestHandMasking(unittest.TestCase):
    def assert_same_inputs(self, a, b):
        for name, value in vars(a.inputs).items():
            np.testing.assert_array_equal(value, getattr(b.inputs, name), err_msg=name)

    def test_silent_hand_preserves_entering_holds_and_window(self):
        lanes = np.zeros((2, 16), dtype=np.uint8)
        lanes[0, 14] = HOLD_START | (1 << HOLD_KIND_SHIFT)
        lanes[0, 15] = HOLD_START | (2 << HOLD_KIND_SHIFT)
        lanes[1, 1] = TAP
        empty = chart([])
        empty.active_at_start[14] = HOLD_ACTIVE | (1 << HOLD_KIND_SHIFT)
        empty.active_at_start[15] = HOLD_ACTIVE | (2 << HOLD_KIND_SHIFT)
        expected = np.zeros((8, 2), dtype=np.float32)
        expected[1, 1] = expected[0, 0] = 1
        for ev in (empty, chart([0], lanes[:1]), chart([0, 100], lanes)):
            crop = extract_hand(ev, 1, 25.5, 150.75)
            self.assertEqual(len(crop.taps), 0)
            inputs = mask_hand(crop, "placement", np.zeros(0, dtype=bool)).inputs
            for item in (crop, inputs):
                self.assertEqual(item.duration_ms, 125.25)
                self.assertEqual(item.active_hold_at_start.dtype, np.float32)
                np.testing.assert_array_equal(item.active_hold_at_start, expected)

    def test_hidden_chord_and_hold_only_restart(self):
        def example(chord):
            lanes = np.zeros((5, 16), dtype=np.uint8)
            lanes[0, 2] = HOLD_START
            lanes[1, 3] = TAP
            lanes[2, 2] = HOLD_END | HOLD_START | 0x10
            lanes[2, chord] = TAP
            lanes[3, 4] = TAP
            lanes[4, 2] = HOLD_END | 0x10
            crop = extract_hand(chart([0, 100, 200, 300, 400], lanes), 0, 50, 350)
            return mask_hand(crop, "placement", np.array([False, True, False]))

        empty = example([])
        for chord in ([1], [0, 5, 7]):
            other = example(chord)
            self.assert_same_inputs(empty, other)
            np.testing.assert_array_equal(empty.score_lanes, other.score_lanes)
            self.assertEqual(other.tap_labels[1].sum(), len(chord))
        self.assertEqual(empty.tap_labels[1].sum(), 0)
        self.assertEqual(empty.score_lanes.sum(), 7)
        self.assertFalse(empty.score_lanes[1, 2])
        holds = empty.inputs.holds[:, 2]
        np.testing.assert_array_equal(holds[1], [1, 0, 0, 1, 1])
        self.assertEqual(holds[0, 0], 1)
        self.assertEqual(holds[2, 1], 1)

    def test_scratch_bss_to_mss_restart_and_inherited_active_at_start(self):
        lanes = np.zeros((3, 16), dtype=np.uint8)
        lanes[0, 15] = HOLD_END | HOLD_START | 0x30  # 2P scratch: BSS end -> MSS start
        lanes[1, 14] = TAP  # 2P canonical key 1 while MSS active
        lanes[2, 15] = HOLD_END | 0x30
        active_start = np.zeros(16, dtype=np.uint8)
        active_start[15] = int(HOLD_ACTIVE) | (2 << HOLD_KIND_SHIFT)  # BSS active at start
        ev = ChartEvents(
            "syn_scr", lanes, np.array([10.0, 110.0, 210.0]),
            np.array([0.02, 0.22, 0.42]), np.array([0.0]), np.array([120.0]),
            active_start,
        )
        crop = extract_hand(ev, 1, 0.0, 300.0)
        np.testing.assert_array_equal(crop.holds[0, 0], [1, 0, 0, 1, 1])
        np.testing.assert_array_equal(crop.holds[1, 0], [0, 1, 0, 0, 0])
        np.testing.assert_array_equal(crop.holds[2, 0], [0, 1, 0, 0, 1])
        self.assertEqual(crop.taps[1, 1], 1.0)

    def test_timing_rebuilds_both_neighbors(self):
        def example(interior):
            ev = chart([0, 100, *interior, 500, 600])
            hidden = np.array([0, 0, 1, 1, 1, 0, 0], dtype=bool)
            return mask_hand(extract_hand(ev, 0, 0, 700), "timing", hidden)

        a = example([150, 250, 300])
        b = example([200, 210, 450])
        self.assert_same_inputs(a, b)
        span, = a.spans
        self.assertEqual((span.left, span.duration_ms), (1, 400))
        np.testing.assert_allclose(span.shares, [0.125, 0.25, 0.125, 0.5])
        self.assertFalse(np.array_equal(span.shares, b.spans[0].shares))
        valid = a.inputs.gap_valid
        np.testing.assert_array_equal(valid[:, 0], [0, 1, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(valid[:-1, 1], valid[1:, 0])
        np.testing.assert_allclose(a.inputs.gaps[valid], np.log(2))
        self.assertFalse(a.inputs.gaps[~valid].any())
        expected_dur = np.float32(np.log1p(400.0 / 100.0))
        np.testing.assert_allclose(
            a.inputs.span_dur[:, 0], [0, 0, expected_dur, expected_dur, expected_dur, expected_dur, 0]
        )
        np.testing.assert_allclose(
            a.inputs.span_dur[:, 1], [0, expected_dur, expected_dur, expected_dur, expected_dur, 0, 0]
        )
        np.testing.assert_allclose(a.inputs.visible_times_ms, [0, 100, 0, 0, 0, 500, 600])

    def test_mirror_and_dense_opposite_hand(self):
        lanes = np.zeros((301, 16), dtype=np.uint8)
        lanes[0, [0, 1, 7]] = TAP
        lanes[-1, 2] = TAP
        sparse = chart([0, 300], lanes[[0, -1]])
        lanes[:, 12] = TAP
        for side, raw in enumerate((lanes, lanes[:, ::-1])):
            dense = extract_hand(chart(range(301), raw), side, 0, 301)
            for task in ("placement", "timing"):
                mask = np.zeros(2, dtype=bool)
                self.assert_same_inputs(
                    mask_hand(extract_hand(sparse, 0, 0, 301), task, mask),
                    mask_hand(dense, task, mask),
                )

    def test_short_and_separate_spans(self):
        rng = np.random.default_rng(42)
        for n in range(3):
            hidden = sample_mask(n, "timing", rng)
            crop = extract_hand(chart(range(n)), 0, 0, 5)
            self.assertFalse(mask_hand(crop, "timing", hidden).spans)
        crop = extract_hand(chart([0, 100, 300, 350, 900]), 0, 0, 1000)
        mask = np.array([0, 1, 0, 1, 0], dtype=bool)
        ex = mask_hand(crop, "timing", mask)
        spans = ex.spans
        self.assertEqual([s.left for s in spans], [0, 2])
        # Shared middle anchor keeps distinct durations for its left and right hidden spans.
        self.assertAlmostEqual(ex.inputs.span_dur[2, 0], float(np.log1p(300.0 / 100.0)), places=6)
        self.assertAlmostEqual(ex.inputs.span_dur[2, 1], float(np.log1p(600.0 / 100.0)), places=6)
        with self.assertRaisesRegex(ValueError, "anchors"):
            mask_hand(crop, "timing", ~mask)
        for task in ("placement", "timing"):
            hidden = sample_mask(100, task, rng)
            self.assertEqual(hidden.sum(), 30)
            if task == "timing":
                self.assertFalse(hidden[[0, -1]].any())

    def test_no_available_lane(self):
        lanes = np.zeros((1, 16), dtype=np.uint8)
        lanes[0, :8] = HOLD_START
        hidden = np.ones(1, dtype=bool)
        crop = extract_hand(chart([0], lanes), 0, 0, 200)
        self.assertFalse(mask_hand(crop, "placement", hidden).score_lanes.any())

    def test_release_tap_is_available_without_target_leakage(self):
        def example(release_tap):
            lanes = np.zeros((2, 16), dtype=np.uint8)
            lanes[0, 1] = HOLD_START
            lanes[1, 1] = HOLD_END | (TAP if release_tap else 0)
            crop = extract_hand(chart([0, 100], lanes), 0, 0, 200)
            return mask_hand(crop, "placement", np.ones(2, dtype=bool))

        without_tap = example(False)
        with_tap = example(True)
        self.assert_same_inputs(without_tap, with_tap)
        np.testing.assert_array_equal(without_tap.score_lanes, with_tap.score_lanes)
        self.assertTrue(with_tap.score_lanes[1, 1])

    def test_start_tap_and_body_tap_remain_conflicts(self):
        cases = {
            "start": [
                (0, HOLD_START | TAP),
                (1, HOLD_END),
            ],
            "body": [
                (0, HOLD_START),
                (1, HOLD_ACTIVE | TAP),
                (2, HOLD_END),
            ],
        }
        for name, rows in cases.items():
            with self.subTest(name=name):
                lanes = np.zeros((len(rows), 16), dtype=np.uint8)
                for row, value in rows:
                    lanes[row, 1] = value
                crop = extract_hand(chart([0, 100, 200][:len(rows)], lanes), 0, 0, 300)
                with self.assertRaises(TapConflictError):
                    mask_hand(crop, "placement", np.ones(len(rows), dtype=bool))
