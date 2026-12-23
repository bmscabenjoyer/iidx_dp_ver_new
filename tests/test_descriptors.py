"""Offline synthetic unit tests for iidx_dp.descriptors."""

from __future__ import annotations

import unittest

import numpy as np

from iidx_dp.corpus import HOLD_ACTIVE, HOLD_END, HOLD_KIND_SHIFT, HOLD_START, RAW_DP_LANES, TAP, ChartEvents, time_at_beat
from iidx_dp.descriptors import (
    HAND_DESCRIPTOR_DIM,
    HAND_DESCRIPTOR_NAMES,
    TWO_HAND_DESCRIPTOR_DIM,
    TWO_HAND_DESCRIPTOR_NAMES,
    DescriptorScaler,
    hand_descriptor,
    l2_normalize,
    two_hand_descriptor,
)
from iidx_dp.time_grid import mirror_sample, rasterize_window


def _make_ev(lanes: np.ndarray, beats: np.ndarray, bpm: float = 150.0) -> ChartEvents:
    bpm_b = np.array([0.0], dtype=np.float64)
    bpm_v = np.array([bpm], dtype=np.float64)
    ev0 = ChartEvents(
        chart_id="syn",
        lanes=lanes.astype(np.uint8),
        times_ms=np.zeros(len(lanes), dtype=np.float64),
        beats=beats.astype(np.float64),
        bpm_beats=bpm_b,
        bpm_values=bpm_v,
        active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
    )
    times = np.asarray([time_at_beat(ev0, float(b)) for b in beats], dtype=np.float64)
    return ChartEvents("syn", ev0.lanes, times, ev0.beats, bpm_b, bpm_v, ev0.active_at_start)


class TestDescriptors(unittest.TestCase):
    def test_two_hand_descriptor_exact_mirror_invariance(self) -> None:
        beats = np.arange(0.0, 8.0, 0.25, dtype=np.float64)
        lanes = np.zeros((len(beats), 16), dtype=np.uint8)
        for i in range(len(beats)):
            lanes[i, 1 + (i % 7)] = TAP  # 1P stair
            if i % 2 == 0:
                lanes[i, 14] = TAP  # 2P canonical key 1
                lanes[i, 15] = TAP if i % 4 == 0 else 0  # 2P scratch
        ev = _make_ev(lanes, beats, bpm=160.0)
        sample = rasterize_window(ev, 0.0, time_at_beat(ev, 8.0))
        d_orig = two_hand_descriptor(sample)
        d_mir = two_hand_descriptor(mirror_sample(sample))
        self.assertEqual(d_orig.shape, (TWO_HAND_DESCRIPTOR_DIM,))
        np.testing.assert_allclose(d_orig, d_mir, atol=1e-6)

    def test_distinguishes_axis_vs_chord_jack_and_landing_vs_bare_scratch(self) -> None:
        beats = np.arange(0.0, 8.0, 0.25, dtype=np.float64)  # 16ths at 150 BPM = 100 ms

        # Anchored axis on key 1: (1+3), (1+5), (1+7), (1+3)...
        lanes_axis = np.zeros((len(beats), 16), dtype=np.uint8)
        alt_keys = [3, 5, 7]
        for i in range(len(beats)):
            lanes_axis[i, 1] = TAP
            lanes_axis[i, alt_keys[i % 3]] = TAP
        s_axis = rasterize_window(_make_ev(lanes_axis, beats, 150.0), 0.0, 3200.0)
        d_axis = hand_descriptor(s_axis, 0)

        # Chord jack: identical (1+3) repeated.
        lanes_cj = np.zeros((len(beats), 16), dtype=np.uint8)
        lanes_cj[:, 1] = TAP
        lanes_cj[:, 3] = TAP
        s_cj = rasterize_window(_make_ev(lanes_cj, beats, 150.0), 0.0, 3200.0)
        d_cj = hand_descriptor(s_cj, 0)

        idx_cj = HAND_DESCRIPTOR_NAMES.index("chord_jack_rate")
        idx_axis = HAND_DESCRIPTOR_NAMES.index("anchored_axis_rate")
        self.assertGreater(d_axis[idx_axis], 0.9)
        self.assertLess(d_axis[idx_cj], 0.05)
        self.assertGreater(d_cj[idx_cj], 0.9)
        self.assertLess(d_cj[idx_axis], 0.05)

        # Fast key<->scratch landing (100 ms apart) vs. isolated scratches (400 ms apart, no keys).
        lanes_land = np.zeros((len(beats), 16), dtype=np.uint8)
        for i in range(len(beats)):
            lanes_land[i, 0 if i % 2 == 0 else 2] = TAP
        s_land = rasterize_window(_make_ev(lanes_land, beats, 150.0), 0.0, 3200.0)
        d_land = hand_descriptor(s_land, 0)

        lanes_bare = np.zeros((len(beats), 16), dtype=np.uint8)
        lanes_bare[::4, 0] = TAP
        s_bare = rasterize_window(_make_ev(lanes_bare, beats, 150.0), 0.0, 3200.0)
        d_bare = hand_descriptor(s_bare, 0)

        idx_land = HAND_DESCRIPTOR_NAMES.index("fast_scratch_landing_rate")
        self.assertGreater(d_land[idx_land], 0.4)
        self.assertEqual(d_bare[idx_land], 0.0)

    def test_same_key_jack_rate_excludes_anchored_axis(self) -> None:
        beats = np.arange(0.0, 8.0, 0.25, dtype=np.float64)  # 100 ms steps

        lanes_axis = np.zeros((len(beats), 16), dtype=np.uint8)
        alt_keys = [3, 5, 7]
        for i in range(len(beats)):
            lanes_axis[i, 1] = TAP
            lanes_axis[i, alt_keys[i % 3]] = TAP
        d_axis = hand_descriptor(
            rasterize_window(_make_ev(lanes_axis, beats, 150.0), 0.0, 3200.0), 0
        )

        lanes_jack = np.zeros((len(beats), 16), dtype=np.uint8)
        lanes_jack[:, 1] = TAP  # repeated single key 1 every 100 ms
        d_jack = hand_descriptor(
            rasterize_window(_make_ev(lanes_jack, beats, 150.0), 0.0, 3200.0), 0
        )

        idx_jack = HAND_DESCRIPTOR_NAMES.index("same_key_jack_rate")
        idx_axis = HAND_DESCRIPTOR_NAMES.index("anchored_axis_rate")
        self.assertGreater(d_axis[idx_axis], 0.9)
        self.assertLess(d_axis[idx_jack], 0.05)
        self.assertGreater(d_jack[idx_jack], 0.9)

    def test_scaler_and_l2_reject_nan_and_inf(self) -> None:
        good = np.zeros((2, 4), dtype=np.float32)
        for bad_value in (np.nan, np.inf, -np.inf):
            bad_fit = good.copy()
            bad_fit[0, 0] = bad_value
            with self.assertRaises(ValueError):
                DescriptorScaler.fit(bad_fit)
            with self.assertRaises(ValueError):
                l2_normalize(bad_fit)

        scaler = DescriptorScaler.fit(good)
        for bad_value in (np.nan, np.inf, -np.inf):
            bad_transform = good.copy()
            bad_transform[1, 2] = bad_value
            with self.assertRaises(ValueError):
                scaler.transform(bad_transform)

    def test_distinguishes_holds_and_cross_hand_sync_vs_async(self) -> None:
        beats = np.arange(0.0, 8.0, 0.5, dtype=np.float64)  # 8ths at 150 BPM = 200 ms

        # Sync 1P+2P vs staggered 1P+2P (+100 ms offset).
        lanes_sync = np.zeros((len(beats), 16), dtype=np.uint8)
        lanes_sync[:, 1] = TAP
        lanes_sync[:, 14] = TAP
        s_sync = rasterize_window(_make_ev(lanes_sync, beats, 150.0), 0.0, 3200.0)

        beats_async = np.arange(0.0, 8.0, 0.25, dtype=np.float64)
        lanes_async = np.zeros((len(beats_async), 16), dtype=np.uint8)
        lanes_async[0::2, 1] = TAP
        lanes_async[1::2, 14] = TAP
        s_async = rasterize_window(_make_ev(lanes_async, beats_async, 150.0), 0.0, 3200.0)

        d_sync = two_hand_descriptor(s_sync)
        d_async = two_hand_descriptor(s_async)
        idx_sync = TWO_HAND_DESCRIPTOR_NAMES.index("sync_ratio")
        idx_stag = TWO_HAND_DESCRIPTOR_NAMES.index("async_stagger_ratio")
        self.assertGreater(d_sync[idx_sync], 0.9)
        self.assertLess(d_async[idx_sync], 0.05)
        self.assertGreater(d_async[idx_stag], 0.9)

        # HCN hold detection.
        lanes_h = np.zeros((2, 16), dtype=np.uint8)
        lanes_h[0, 2] = np.uint8(int(HOLD_START) | (1 << HOLD_KIND_SHIFT))
        lanes_h[1, 2] = np.uint8(int(HOLD_END) | (1 << HOLD_KIND_SHIFT))
        s_h = rasterize_window(_make_ev(lanes_h, np.array([0.0, 4.0]), 150.0), 0.0, 2000.0)
        d_h = hand_descriptor(s_h, 0)
        self.assertGreater(d_h[HAND_DESCRIPTOR_NAMES.index("hold_hcn_ratio")], 0.7)
        self.assertEqual(d_h[HAND_DESCRIPTOR_NAMES.index("hold_cn_ratio")], 0.0)

    def test_empty_passage_and_scaler_are_finite(self) -> None:
        ev = _make_ev(np.zeros((0, 16), dtype=np.uint8), np.zeros(0), 150.0)
        s = rasterize_window(ev, 0.0, 1000.0)
        d1 = hand_descriptor(s, 0)
        d2 = two_hand_descriptor(s)
        self.assertEqual(d1.shape, (HAND_DESCRIPTOR_DIM,))
        self.assertTrue(np.isfinite(d1).all() and np.isfinite(d2).all())

        scaler = DescriptorScaler.fit(np.stack([d2, d2 + 1.0], axis=0))
        normed = scaler.transform(np.stack([d2, d2 + 1.0], axis=0))
        self.assertTrue(np.isfinite(normed).all())
        np.testing.assert_allclose(np.linalg.norm(normed, axis=1), [1.0, 1.0], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
