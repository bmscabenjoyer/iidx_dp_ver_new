"""Synthetic zero-leakage and edge-case tests for iidx_dp.dp_masking."""

import unittest

import numpy as np

from iidx_dp.corpus import HOLD_ACTIVE, HOLD_END, HOLD_START, TAP, ChartEvents
from iidx_dp.dp_masking import (
    extract_dp_window,
    mask_dp,
    opposite_hold_occupancy,
    swap_dp_inputs,
)
from iidx_dp.hand_masking import extract_hand, mask_hand

SIDE_RAW = (np.arange(8, dtype=np.int64), np.arange(15, 7, -1, dtype=np.int64))


def make_chart(events, active_at_start=None):
    """Build a chart from (time_ms, side, canonical_lane, value) events."""
    by_time = {}
    for t, side, lane, value in events:
        row = by_time.setdefault(float(t), np.zeros(16, dtype=np.uint8))
        row[SIDE_RAW[side][lane]] |= np.uint8(value)
    times = np.array(sorted(by_time), dtype=np.float64)
    lanes = np.stack([by_time[t] for t in times]) if len(times) else np.zeros((0, 16), np.uint8)
    active = np.zeros(16, dtype=np.uint8) if active_at_start is None else active_at_start
    return ChartEvents("synthetic", lanes, times, times / 500.0, np.array([0.0]), np.array([120.0]), active)


def _hand_equal(a, b):
    if set(vars(a)) != set(vars(b)):
        return False
    for name, va in vars(a).items():
        vb = getattr(b, name)
        if isinstance(va, np.ndarray):
            if (va.dtype, va.shape) != (vb.dtype, vb.shape) or not np.array_equal(va, vb):
                return False
        elif va != vb:
            return False
    return True


def _dp_equal(a, b):
    if not (_hand_equal(a.hand_1p, b.hand_1p) and _hand_equal(a.hand_2p, b.hand_2p)):
        return False
    for name in ("opp_hold_1p", "opp_hold_2p", "opp_hold_valid_1p", "opp_hold_valid_2p"):
        va, vb = getattr(a, name), getattr(b, name)
        if (va.dtype, va.shape) != (vb.dtype, vb.shape) or not np.array_equal(va, vb):
            return False
    return True


def placement_dp(side, hidden_kind, visible_mutation=False):
    chord = [(200, side, lane, TAP) for lane in (1, 3, 5)] + [(300, side, lane, TAP) for lane in (2, 4, 6)]
    hidden = {
        "tap": [(200, side, 1, TAP), (300, side, 2, TAP)],
        "chord": chord,
        "scratch": [(200, side, 0, TAP), (300, side, 0, TAP)],
    }[hidden_kind]
    events = [(100, side, 1, TAP), (400, side, 2, TAP),
              (100, 1 - side, 1, HOLD_START), (400, 1 - side, 1, HOLD_END), *hidden]
    if visible_mutation:
        events.append((400, side, 5, TAP))
    c1, c2 = extract_dp_window(make_chart(events), 0.0, 500.0)
    return mask_dp(c1, c2, target_side=side, task="placement",
                   mask=np.array([False, True, True, False])).inputs


class TestDPMasking(unittest.TestCase):
    def test_placement_zero_leakage_and_positive_control(self):
        for side in (0, 1):
            base = placement_dp(side, "tap")
            for kind in ("chord", "scratch"):
                self.assertTrue(_dp_equal(base, placement_dp(side, kind)), (side, kind))
            self.assertFalse(_dp_equal(base, placement_dp(side, "tap", visible_mutation=True)),
                             f"visible mutation on side {side} must change DPInputs")

    def test_coincident_release_tap_mask_invariance(self):
        for side in (0, 1):
            variants = []
            for release_tap in (False, True):
                release = HOLD_END | (TAP if release_tap else 0)
                events = [
                    (100, side, 1, HOLD_START), (200, side, 1, release),
                    (300, side, 1, TAP),
                    (100, 1 - side, 1, HOLD_START), (200, 1 - side, 1, HOLD_END),
                    (300, 1 - side, 1, TAP),
                ]
                c1, c2 = extract_dp_window(make_chart(events), 0.0, 400.0)
                variants.append(mask_dp(
                    c1, c2, target_side=side, task="placement",
                    mask=np.array([False, True, False]),
                ).inputs)
            self.assertTrue(_dp_equal(variants[0], variants[1]), side)

    def test_timing_zero_leakage_across_opposite_hold_boundaries(self):
        for side in (0, 1):
            examples = []
            for interior in ([150, 300, 350], [200, 420, 480]):
                events = [(100, side, 1, TAP), (500, side, 2, TAP)]
                events += [(t, side, 1, TAP) for t in interior]
                events += [(250, 1 - side, 1, HOLD_START), (400, 1 - side, 1, HOLD_END)]
                c1, c2 = extract_dp_window(make_chart(events), 0.0, 600.0)
                examples.append(mask_dp(c1, c2, target_side=side, task="timing",
                                        mask=np.array([False, True, True, True, False])))
            a, b = examples
            self.assertTrue(_dp_equal(a.inputs, b.inputs), side)
            target = a.inputs.hand_1p if side == 0 else a.inputs.hand_2p
            hidden = target.time_hidden
            np.testing.assert_array_equal(hidden, [False, True, True, True, False])
            occ = a.inputs.opp_hold_1p if side == 0 else a.inputs.opp_hold_2p
            valid = a.inputs.opp_hold_valid_1p if side == 0 else a.inputs.opp_hold_valid_2p
            self.assertTrue(np.all(occ[hidden] == 0.0))
            self.assertFalse(valid[hidden].any())
            self.assertTrue(valid[~hidden].all())
            self.assertFalse(np.array_equal(a.target_hand.spans[0].shares, b.target_hand.spans[0].shares))

    def test_hidden_hold_start_and_release_do_not_leak_to_opposite_hand(self):
        for side in (0, 1):
            for kind, t_pair in (("start", (150, 350)), ("release", (150, 350))):
                results = []
                for t_hidden in t_pair:
                    if kind == "start":
                        events = [
                            (100, side, 1, TAP), (t_hidden, side, 2, HOLD_START), (500, side, 2, HOLD_END),
                            (50, 1 - side, 1, TAP), (100, 1 - side, 1, TAP), (250, 1 - side, 1, TAP),
                            (500, 1 - side, 1, TAP), (600, 1 - side, 1, TAP),
                        ]
                    else:
                        events = [
                            (100, side, 2, HOLD_START), (t_hidden, side, 2, HOLD_END), (500, side, 1, TAP),
                            (50, 1 - side, 1, TAP), (100, 1 - side, 1, TAP), (250, 1 - side, 1, TAP),
                            (500, 1 - side, 1, TAP), (600, 1 - side, 1, TAP),
                        ]
                    c1, c2 = extract_dp_window(make_chart(events), 0.0, 700.0)
                    results.append(mask_dp(
                        c1, c2, target_side=side, task="timing",
                        mask=np.array([False, True, False]),
                    ))
                a, b = results
                self.assertTrue(_dp_equal(a.inputs, b.inputs), (side, kind))
                opp_occ = a.inputs.opp_hold_2p if side == 0 else a.inputs.opp_hold_1p
                opp_val = a.inputs.opp_hold_valid_2p if side == 0 else a.inputs.opp_hold_valid_1p
                # Opposite event at 250 ms lies inside hidden span (100, 500) -> invalid & zero.
                np.testing.assert_array_equal(opp_val, [True, True, False, True, True])
                self.assertEqual(opp_occ[2].sum(), 0.0)
                self.assertFalse(np.array_equal(a.target_hand.spans[0].shares, b.target_hand.spans[0].shares))

    def test_opposite_hold_occupancy_edges(self):
        def _as_inputs(crop):
            return mask_hand(crop, "placement", np.zeros(len(crop.taps), dtype=bool)).inputs

        crop = extract_hand(make_chart([(100, 0, 1, HOLD_START), (300, 0, 1, HOLD_END)]), 0, 0.0, 600.0)
        q = np.array([50, 100, 200, 300, 350], dtype=np.float32)
        occ, valid = opposite_hold_occupancy(_as_inputs(crop), q, np.zeros(5, dtype=bool))
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(occ[:, 1], [0.0, 1.0, 1.0, 1.0, 0.0])
        np.testing.assert_array_equal(occ.sum(axis=1), [0.0, 1.0, 1.0, 1.0, 0.0])

        restart = extract_hand(make_chart([
            (100, 0, 1, HOLD_START),
            (300, 0, 1, HOLD_END | HOLD_START),
            (500, 0, 1, HOLD_END),
        ]), 0, 0.0, 700.0)
        q2 = np.array([250, 300, 400, 500, 600], dtype=np.float32)
        occ2, _ = opposite_hold_occupancy(_as_inputs(restart), q2, np.zeros(5, dtype=bool))
        np.testing.assert_array_equal(occ2[:, 1], [1.0, 1.0, 1.0, 1.0, 0.0])

        active = np.zeros(16, dtype=np.uint8)
        active[SIDE_RAW[1][1]] = HOLD_ACTIVE
        silent = extract_hand(make_chart([], active_at_start=active), 1, 0.0, 600.0)
        self.assertEqual(len(silent.times_ms), 0)
        q3 = np.array([0, 100, 250, 599], dtype=np.float32)
        occ3, _ = opposite_hold_occupancy(_as_inputs(silent), q3, np.zeros(4, dtype=bool))
        np.testing.assert_array_equal(occ3[:, 1], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(occ3[:, [0, 2, 3, 4, 5, 6, 7]].sum(), 0.0)

    def test_unmasked_swap_empty_and_invalid_args(self):
        chart = make_chart([
            (100, 0, 1, TAP), (250, 0, 2, TAP), (400, 0, 1, TAP),
            (150, 1, 1, HOLD_START), (350, 1, 1, HOLD_END),
        ])
        c1, c2 = extract_dp_window(chart, 0.0, 500.0)
        ex = mask_dp(c1, c2, task="none", target_side=-1, mask=None)
        self.assertEqual((ex.task, ex.target_side, ex.target_hand), ("none", -1, None))
        self.assertFalse(ex.inputs.hand_1p.time_hidden.any())
        self.assertFalse(ex.inputs.hand_2p.tap_hidden.any())
        np.testing.assert_array_equal(ex.inputs.hand_1p.taps, c1.taps)
        np.testing.assert_array_equal(ex.inputs.opp_hold_1p[:, 1], [0.0, 1.0, 0.0])
        self.assertTrue(ex.inputs.opp_hold_valid_1p.all())

        swapped = swap_dp_inputs(ex.inputs)
        self.assertTrue(_hand_equal(swapped.hand_1p, ex.inputs.hand_2p))
        self.assertTrue(_hand_equal(swapped.hand_2p, ex.inputs.hand_1p))
        np.testing.assert_array_equal(swapped.opp_hold_1p, ex.inputs.opp_hold_2p)
        np.testing.assert_array_equal(swapped.opp_hold_valid_2p, ex.inputs.opp_hold_valid_1p)
        self.assertTrue(_dp_equal(swap_dp_inputs(swapped), ex.inputs))

        empty = extract_hand(make_chart([]), 1, 0.0, 500.0)
        dp0 = mask_dp(c1, empty, target_side=0, task="placement", mask=np.zeros(3, dtype=bool))
        self.assertEqual(dp0.inputs.hand_2p.taps.shape, (0, 8))
        self.assertEqual(dp0.inputs.opp_hold_2p.shape, (0, 8))
        self.assertEqual(dp0.inputs.opp_hold_valid_2p.shape, (0,))
        self.assertEqual(dp0.inputs.opp_hold_1p.shape, (3, 8))
        dp1 = mask_dp(c1, empty, target_side=1, task="placement", mask=np.zeros(0, dtype=bool))
        self.assertEqual(dp1.target_hand.inputs.taps.shape, (0, 8))
        self.assertEqual(dp1.inputs.opp_hold_valid_2p.shape, (0,))

        cases = [
            dict(task="none", target_side=0, mask=None),
            dict(task="none", target_side=-1, mask=np.zeros(3, dtype=bool)),
            dict(task="bogus", target_side=0, mask=np.zeros(3, dtype=bool)),
            dict(task="placement", target_side=-1, mask=np.zeros(3, dtype=bool)),
            dict(task="placement", target_side=2, mask=np.zeros(3, dtype=bool)),
            dict(task="timing", target_side=0, mask=None),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                mask_dp(c1, c2, **kwargs)


if __name__ == "__main__":
    unittest.main()
