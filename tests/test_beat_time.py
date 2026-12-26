"""Offline synthetic unit tests for canonical beat-time integration and boundaries."""

from __future__ import annotations

import unittest

import numpy as np

from iidx_dp.beat_time import (
    BeatBoundary,
    beat_and_bpm_at_times,
    event_bounds_ms,
    integrate_bpm_ms,
    resolve_beat_boundary,
    time_at_beat,
)
from iidx_dp.build_corpus import ROWS_PER_BEAT, ROWS_PER_UNIT, decode_iidx_dense
from iidx_dp.corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
)
from iidx_dp.dp_segmentation import build_atomic_units
from iidx_dp.hand_masking import extract_hand
from iidx_dp.time_grid import extract_bar_passages


def _kind(flag: np.uint8, kind: int) -> np.uint8:
    return np.uint8(int(flag) | (kind << HOLD_KIND_SHIFT))


def _chart_events(
    beat_rows: list[tuple[float, dict[int, int]]],
    *,
    bpm_beats: tuple[float, ...] = (0.0,),
    bpm_values: tuple[float, ...] = (150.0,),
    times_override: np.ndarray | None = None,
    active_at_start: np.ndarray | None = None,
    chart_id: str = "bt",
) -> ChartEvents:
    b_arr = np.asarray(bpm_beats, dtype=np.float64)
    v_arr = np.asarray(bpm_values, dtype=np.float64)
    init = (
        active_at_start.astype(np.uint8)
        if active_at_start is not None
        else np.zeros(RAW_DP_LANES, dtype=np.uint8)
    )
    empty = ChartEvents(
        chart_id,
        np.zeros((0, RAW_DP_LANES), dtype=np.uint8),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        b_arr,
        v_arr,
        init,
    )
    rows = sorted(beat_rows, key=lambda item: item[0])
    n = len(rows)
    lanes = np.zeros((n, RAW_DP_LANES), dtype=np.uint8)
    beats = np.zeros(n, dtype=np.float64)
    times = np.zeros(n, dtype=np.float64)
    if times_override is not None:
        times = np.asarray(times_override, dtype=np.float64)
    for i, (beat, cols) in enumerate(rows):
        beats[i] = float(beat)
        if times_override is None:
            times[i] = time_at_beat(empty, float(beat))
        for col, mask in cols.items():
            lanes[i, col] = np.uint8(mask)
    return ChartEvents(chart_id, lanes, times, beats, b_arr, v_arr, init)


class TestBeatTime(unittest.TestCase):
    def test_dense_barline_membership_at_common_bpms(self) -> None:
        for bpm in (137.0, 150.0, 180.0):
            arr = np.zeros((8 * ROWS_PER_UNIT, 17), dtype=np.uint32)
            arr[:, 16] = int(round(bpm * 100.0))
            for bar in range(9):
                row = bar * ROWS_PER_UNIT
                if row < len(arr):
                    arr[row, 1] = 1
                    arr[row, 14] = 1
            lanes, times_ms, beats, bpm_beats, bpm_values, total_ms = decode_iidx_dense(arr)
            ev = ChartEvents(
                f"dense_{int(bpm)}",
                lanes,
                times_ms,
                beats,
                bpm_beats,
                bpm_values,
                np.zeros(RAW_DP_LANES, dtype=np.uint8),
            )
            self.assertAlmostEqual(total_ms, time_at_beat(ev, 32.0), places=9)
            for bar in range(8):
                b0 = resolve_beat_boundary(ev, float(bar * 4))
                b1 = resolve_beat_boundary(ev, float((bar + 1) * 4))
                self.assertEqual(b0.event_idx, bar)
                self.assertEqual(b1.event_idx, bar + 1)
                self.assertEqual(float(ev.beats[b0.event_idx]), float(bar * 4))
                self.assertEqual(float(ev.times_ms[b0.event_idx]), float(b0.time_ms))
                c1 = extract_hand(ev, 0, b0.time_ms, b1.time_ms)
                c2 = extract_hand(ev, 1, b0.time_ms, b1.time_ms)
                self.assertEqual(len(c1.taps), 1)
                self.assertEqual(len(c2.taps), 1)

    def test_dense_decode_uses_identical_segment_integration(self) -> None:
        # Silent tempo changes at beats 4 (137 -> 150) and 8 (150 -> 180).
        arr = np.zeros((3 * ROWS_PER_UNIT, 17), dtype=np.uint32)
        arr[0:ROWS_PER_UNIT, 16] = 13700
        arr[ROWS_PER_UNIT : 2 * ROWS_PER_UNIT, 16] = 15000
        arr[2 * ROWS_PER_UNIT :, 16] = 18000
        for row in (0, 2 * ROWS_PER_BEAT + 5, 3 * ROWS_PER_BEAT + 12, len(arr) - 3):
            arr[row, 1] = 1
            arr[row, 14] = 1
        lanes, times_ms, beats, bpm_beats, bpm_values, total_ms = decode_iidx_dense(arr)
        ev = ChartEvents(
            "bpm_segments",
            lanes,
            times_ms,
            beats,
            bpm_beats,
            bpm_values,
            np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        expected = np.asarray([time_at_beat(ev, float(b)) for b in ev.beats], dtype=np.float64)
        np.testing.assert_array_equal(ev.times_ms, expected)
        self.assertEqual(
            float(total_ms),
            time_at_beat(ev, len(arr) / ROWS_PER_BEAT),
        )

    def test_legacy_cumulative_drift_is_resolved_by_beat(self) -> None:
        # Legacy row-cumsum timestamps accumulate tiny drift; bar membership must follow beats.
        bar_beats = [float(b) for b in range(0, 17, 4)]
        n = len(bar_beats)
        drift = np.arange(1, n + 1, dtype=np.float64) * 1e-12
        times = np.asarray(bar_beats, dtype=np.float64) * 400.0 + drift
        ev = _chart_events(
            [(b, {1: int(TAP), 14: int(TAP)}) for b in bar_beats],
            bpm_values=(150.0,),
            times_override=times,
        )
        for bar in range(4):
            b0 = resolve_beat_boundary(ev, float(bar * 4))
            b1 = resolve_beat_boundary(ev, float((bar + 1) * 4))
            self.assertEqual((b0.event_idx, b1.event_idx), (bar, bar + 1))
            self.assertEqual(b0.time_ms, float(times[bar]))
            self.assertEqual(b1.time_ms, float(times[bar + 1]))
            c1 = extract_hand(ev, 0, b0.time_ms, b1.time_ms)
            c2 = extract_hand(ev, 1, b0.time_ms, b1.time_ms)
            self.assertEqual(len(c1.taps), 1)
            self.assertEqual(len(c2.taps), 1)
            np.testing.assert_array_equal(c1.times_ms, np.array([0.0], dtype=np.float32))
            np.testing.assert_array_equal(c2.times_ms, np.array([0.0], dtype=np.float32))

    def test_boundary_does_not_swallow_nearby_real_event(self) -> None:
        rows = [
            (3.9999, {1: int(TAP)}),
            (4.0, {2: int(TAP)}),
            (4.0001, {3: int(TAP)}),
        ]
        ev = _chart_events(rows, bpm_values=(150.0,))
        before = time_at_beat(ev, 3.9999)
        at = time_at_beat(ev, 4.0)
        after = time_at_beat(ev, 4.0001)
        bound = resolve_beat_boundary(ev, 4.0)
        self.assertEqual(bound, BeatBoundary(beat=4.0, time_ms=at, event_idx=1))
        self.assertEqual(event_bounds_ms(ev, before, at), (0, 1))
        self.assertEqual(event_bounds_ms(ev, at, after), (1, 2))
        left = extract_hand(ev, 0, 0.0, bound.time_ms)
        right = extract_hand(ev, 0, bound.time_ms, after + 1.0)
        self.assertEqual(len(left.taps), 1)
        self.assertEqual(int(np.flatnonzero(left.taps[0])[0]), 1)
        self.assertEqual(len(right.taps), 2)
        self.assertEqual(int(np.flatnonzero(right.taps[0])[0]), 2)
        self.assertEqual(int(np.flatnonzero(right.taps[1])[0]), 3)

    def test_tied_times_across_distinct_beats_are_rejected(self) -> None:
        ev = _chart_events(
            [(3.0, {1: int(TAP)}), (4.0, {2: int(TAP)})],
            bpm_values=(150.0,),
            times_override=np.array([1500.0, 1500.0], dtype=np.float64),
        )
        with self.assertRaisesRegex(ValueError, "Beat boundary cannot separate tied timestamps"):
            resolve_beat_boundary(ev, 4.0)

    def test_hold_release_and_restart_at_interior_barline(self) -> None:
        cn_start = int(_kind(HOLD_START, 0))
        cn_active = int(_kind(HOLD_ACTIVE, 0))
        cn_end_hcn_start = int(HOLD_END | HOLD_START) | (1 << HOLD_KIND_SHIFT)
        hcn_active = int(_kind(HOLD_ACTIVE, 1))
        hcn_end = int(_kind(HOLD_END, 1))
        rows = [
            (0.0, {1: cn_start}),
            (2.0, {1: cn_active, 2: int(TAP)}),
            (4.0, {1: cn_end_hcn_start}),
            (6.0, {1: hcn_active, 2: int(TAP)}),
            (8.0, {1: hcn_end}),
        ]
        ev = _chart_events(rows, bpm_values=(150.0,))
        b0 = resolve_beat_boundary(ev, 0.0)
        b4 = resolve_beat_boundary(ev, 4.0)
        b10 = resolve_beat_boundary(ev, 10.0)
        self.assertEqual(b4.event_idx, 2)

        left = extract_hand(ev, 0, b0.time_ms, b4.time_ms)
        # Left crop keeps CN active through its last interior event and excludes the junction.
        self.assertEqual(len(left.taps), 2)
        self.assertEqual(left.holds[-1, 1, 0], 1.0)  # CN active entering last left event
        self.assertEqual(left.holds[-1, 1, 4], 0.0)  # no release yet

        right = extract_hand(ev, 0, b4.time_ms, b10.time_ms)
        # Right crop begins with coincident CN release and HCN start.
        self.assertEqual(len(right.taps), 3)
        np.testing.assert_array_equal(right.times_ms, np.array([0.0, 800.0, 1600.0], dtype=np.float32))
        self.assertEqual(right.holds[0, 1, 0], 1.0)  # ending CN active
        self.assertEqual(right.holds[0, 1, 4], 1.0)  # CN release
        self.assertEqual(right.holds[0, 1, 3], 1.0)  # HCN start (alt channel)
        self.assertEqual(right.holds[1, 1, 1], 1.0)  # HCN active on next event

    def test_grid_and_segmentation_share_exact_bar_bounds(self) -> None:
        # 4 bars (16 beats) with notes on every bar line through beat 12.
        rows = [(float(b), {1: int(TAP), 14: int(TAP)}) for b in (0.0, 2.0, 4.0, 8.0, 12.0)]
        ev = _chart_events(rows, bpm_beats=(0.0, 8.0), bpm_values=(150.0, 180.0))
        passages = extract_bar_passages(ev, bars=4, stride_bars=2, min_events=1)
        passage = next(p for p in passages if p.start_beat == 0.0 and p.end_beat == 16.0)
        units = build_atomic_units(ev)
        self.assertEqual((units[0].start_beat, units[-1].end_beat), (0.0, 16.0))
        self.assertEqual(units[0].start_event_idx, passage.start_event_idx)
        self.assertEqual(units[-1].end_event_idx, passage.end_event_idx)
        self.assertEqual(units[0].start_ms, passage.start_ms)
        self.assertEqual(units[-1].end_ms, passage.end_ms)
        self.assertEqual(sum(u.n_events for u in units), passage.end_event_idx - passage.start_event_idx)

    def test_integrate_and_invert_validation(self) -> None:
        beats = np.array([0.0, 4.0], dtype=np.float64)
        values = np.array([120.0, 240.0], dtype=np.float64)
        np.testing.assert_array_equal(
            integrate_bpm_ms(beats, values, np.array([2.0, 4.0, 6.0])),
            np.array([1000.0, 2000.0, 2500.0]),
        )
        out_beats, out_bpms = beat_and_bpm_at_times(beats, values, np.array([1000.0, 2000.0, 2500.0]))
        np.testing.assert_array_equal(out_beats, np.array([2.0, 4.0, 6.0]))
        np.testing.assert_array_equal(out_bpms, np.array([120.0, 240.0, 240.0]))
        with self.assertRaises(ValueError):
            integrate_bpm_ms(beats, values, np.array([-1.0]))
        with self.assertRaises(ValueError):
            beat_and_bpm_at_times(beats, values, np.array([np.nan]))
        with self.assertRaises(ValueError):
            beat_and_bpm_at_times(beats, values, np.array([-1.0]))


if __name__ == "__main__":
    unittest.main()
