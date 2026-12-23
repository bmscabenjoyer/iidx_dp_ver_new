"""Offline synthetic unit tests for iidx_dp.time_grid."""

from __future__ import annotations

import unittest

import numpy as np

from iidx_dp.corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
    slice_events,
    time_at_beat,
)
from iidx_dp.time_grid import (
    CH_HOLD_ACTIVE,
    CH_HOLD_END,
    CH_HOLD_KIND_START,
    CH_HOLD_START,
    CH_SUB_OFFSET,
    CH_TAP,
    CROP_FRAMES,
    FRAME_MS,
    HAND_FLAT_CHANNELS,
    RHYTHM_CHANNELS,
    TOKEN_STRIDE,
    beat_and_bpm_at_times,
    extract_bar_passages,
    mirror_sample,
    pad_grid_batch,
    rasterize_window,
    raw_hand_columns,
    sample_random_crop,
)


def _kind(flag: np.uint8, kind: int) -> np.uint8:
    return np.uint8(int(flag) | (kind << HOLD_KIND_SHIFT))


def _make_events(
    lanes: np.ndarray,
    beats: np.ndarray,
    bpm_beats: np.ndarray,
    bpm_values: np.ndarray,
    *,
    chart_id: str = "syn",
) -> ChartEvents:
    ev = ChartEvents(
        chart_id=chart_id,
        lanes=lanes.astype(np.uint8),
        times_ms=np.zeros(len(lanes), dtype=np.float64),
        beats=beats.astype(np.float64),
        bpm_beats=bpm_beats.astype(np.float64),
        bpm_values=bpm_values.astype(np.float64),
        active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
    )
    times = np.asarray([time_at_beat(ev, float(b)) for b in beats], dtype=np.float64)
    return ChartEvents(
        chart_id=chart_id,
        lanes=ev.lanes,
        times_ms=times,
        beats=ev.beats,
        bpm_beats=ev.bpm_beats,
        bpm_values=ev.bpm_values,
        active_at_start=ev.active_at_start,
    )


class TestTimeGrid(unittest.TestCase):
    def test_bpm_roundtrip_across_silent_rest(self) -> None:
        # 120 BPM on [0, 4) -> 2000 ms; 240 BPM on [4, 8) -> +1000 ms (3000 ms); 150 BPM at beat 8+
        bpm_beats = np.array([0.0, 4.0, 8.0], dtype=np.float64)
        bpm_values = np.array([120.0, 240.0, 150.0], dtype=np.float64)
        ev = _make_events(np.zeros((0, 16), dtype=np.uint8), np.zeros(0), bpm_beats, bpm_values)

        query_beats = np.array([0.0, 2.5, 4.0, 6.0, 8.0, 10.5], dtype=np.float64)
        query_ms = np.array([time_at_beat(ev, float(b)) for b in query_beats], dtype=np.float64)
        got_beats, got_bpms = beat_and_bpm_at_times(bpm_beats, bpm_values, query_ms)
        np.testing.assert_allclose(got_beats, query_beats, atol=1e-9)
        np.testing.assert_allclose(got_bpms, [120.0, 120.0, 240.0, 240.0, 150.0, 150.0])

        # Rasterizing an empty chart still populates the BPM change in silent rest.
        sample = rasterize_window(ev, 0.0, 3500.0, frame_ms=FRAME_MS)
        self.assertEqual(sample.n_frames, 350)
        self.assertAlmostEqual(float(sample.rhythm[0, 0]), np.log(120.0 / 150.0), places=5)
        self.assertAlmostEqual(float(sample.rhythm[250, 0]), np.log(240.0 / 150.0), places=5)
        self.assertAlmostEqual(float(sample.rhythm[320, 0]), np.log(150.0 / 150.0), places=5)

    def test_holds_across_crop_boundaries_and_coincident_release_start(self) -> None:
        # 150 BPM => 1 beat = 400 ms.
        # Raw col 1 (1P canonical 1): HCN (kind=1) starts beat 0.25 (100ms), ends beat 1.25 (500ms)
        #   and simultaneously starts a CN (kind=0) at 500ms that ends at beat 2.5 (1000ms).
        # Raw col 14 (2P canonical 1): BSS (kind=2) starts beat 0.0 (0ms), ends beat 2.5 (1000ms).
        lanes = np.zeros((4, 16), dtype=np.uint8)
        beats = np.array([0.0, 0.25, 1.25, 2.5], dtype=np.float64)
        lanes[0, 14] = _kind(HOLD_START, 2)
        lanes[1, 1] = _kind(HOLD_START, 1)
        lanes[1, 14] = _kind(HOLD_ACTIVE, 2)
        lanes[2, 1] = np.uint8(int(HOLD_END) | int(_kind(HOLD_START, 0)))
        lanes[2, 14] = _kind(HOLD_ACTIVE, 2)
        lanes[3, 1] = _kind(HOLD_END, 0)
        lanes[3, 14] = _kind(HOLD_END, 2)

        ev = _make_events(lanes, beats, np.array([0.0]), np.array([150.0]))

        # Crop starting mid-hold at 300ms (inside both 1P HCN and 2P BSS) through 700ms.
        sample = rasterize_window(ev, 300.0, 700.0, frame_ms=10.0)
        self.assertEqual(sample.n_frames, 40)

        # 1P canonical 1: frames [0..19] = 300..490ms -> HCN active.
        self.assertTrue(np.all(sample.hand_1p[:20, 1, CH_HOLD_ACTIVE] == 1.0))
        self.assertTrue(np.all(sample.hand_1p[:20, 1, CH_HOLD_KIND_START + 1] == 1.0))
        # Frame 20 = 500ms: coincident HOLD_END (HCN) + HOLD_START (CN).
        self.assertEqual(sample.hand_1p[20, 1, CH_HOLD_END], 1.0)
        self.assertEqual(sample.hand_1p[20, 1, CH_HOLD_START], 1.0)
        self.assertEqual(sample.hand_1p[20, 1, CH_HOLD_KIND_START + 1], 1.0)
        self.assertEqual(sample.hand_1p[20, 1, CH_HOLD_KIND_START + 0], 1.0)
        # Frames [21..39] = 510..690ms -> CN active, continuing past crop end.
        self.assertTrue(np.all(sample.hand_1p[21:, 1, CH_HOLD_ACTIVE] == 1.0))
        self.assertTrue(np.all(sample.hand_1p[21:, 1, CH_HOLD_KIND_START + 0] == 1.0))
        self.assertTrue(np.all(sample.hand_1p[21:, 1, CH_HOLD_KIND_START + 1] == 0.0))

        # 2P canonical 1 (raw col 14): BSS active across ALL 40 frames with zero events inside crop!
        self.assertTrue(np.all(sample.hand_2p[:, 1, CH_HOLD_ACTIVE] == 1.0))
        self.assertTrue(np.all(sample.hand_2p[:, 1, CH_HOLD_KIND_START + 2] == 1.0))

        # Pre-sliced ChartEvents via slice_events must produce identical rasterization.
        sliced = slice_events(ev, 2, 4)
        sample_from_sliced = rasterize_window(sliced, 300.0, 700.0, frame_ms=10.0)
        np.testing.assert_array_equal(sample.hand_1p, sample_from_sliced.hand_1p)
        np.testing.assert_array_equal(sample.hand_2p, sample_from_sliced.hand_2p)

    def test_canonical_mirroring_and_subframe_offset(self) -> None:
        # 150 BPM -> 1 beat = 400 ms. Event at beat 0.0125 = 5.0 ms (sub-frame offset 0.5 inside frame 0).
        lanes = np.zeros((2, 16), dtype=np.uint8)
        beats = np.array([0.0125, 0.25], dtype=np.float64)
        lanes[0, 0] = TAP   # 1P scratch -> canonical 0
        lanes[0, 15] = TAP  # 2P scratch -> canonical 0
        lanes[1, 1] = TAP   # 1P K1 -> canonical 1
        lanes[1, 14] = TAP  # 2P K7 -> canonical 1 (mirrored!)
        ev = _make_events(lanes, beats, np.array([0.0]), np.array([150.0]))

        sample = rasterize_window(ev, 0.0, 200.0, frame_ms=10.0)
        np.testing.assert_allclose(sample.hand_1p, sample.hand_2p)
        self.assertEqual(sample.hand_1p[0, 0, CH_TAP], 1.0)
        self.assertAlmostEqual(float(sample.hand_1p[0, 0, CH_SUB_OFFSET]), 0.5, places=5)
        self.assertEqual(sample.hand_1p[10, 1, CH_TAP], 1.0)

        swapped = mirror_sample(sample)
        np.testing.assert_array_equal(swapped.hand_1p, sample.hand_2p)
        np.testing.assert_array_equal(swapped.hand_2p, sample.hand_1p)

    def test_terminal_boundary_and_beat_zero_passages(self) -> None:
        # 150 BPM: beat 16 = 6400 ms. An event exactly on beat 16 must be covered and rasterizable.
        lanes = np.zeros((2, 16), dtype=np.uint8)
        lanes[:, 1] = TAP
        beats = np.array([0.0, 16.0], dtype=np.float64)
        ev = _make_events(lanes, beats, np.array([0.0]), np.array([150.0]))
        passages = extract_bar_passages(ev, bars=4, stride_bars=2, min_events=1)
        self.assertEqual([(p.start_beat, p.end_beat) for p in passages], [(0.0, 16.0), (8.0, 24.0)])
        self.assertEqual(passages[1].start_event_idx, 1)
        self.assertEqual(passages[1].end_event_idx, 2)
        s_last = rasterize_window(ev, passages[1].start_ms, passages[1].end_ms)
        self.assertEqual(float(s_last.hand_1p[:, 1, CH_TAP].sum()), 1.0)

        # Beat-0 single-event chart still yields a passage when gated on len(ev) > 0.
        lanes_zero = np.zeros((1, 16), dtype=np.uint8)
        lanes_zero[0, 1] = TAP
        ev_zero = _make_events(lanes_zero, np.array([0.0]), np.array([0.0]), np.array([150.0]))
        passages_zero = extract_bar_passages(ev_zero, bars=4, stride_bars=2, min_events=1)
        self.assertEqual(len(passages_zero), 1)
        self.assertEqual((passages_zero[0].start_beat, passages_zero[0].end_beat), (0.0, 16.0))
        self.assertEqual(passages_zero[0].n_active_events, 1)

    def test_invalid_side_raises_value_error(self) -> None:
        ev = _make_events(
            np.zeros((1, 16), dtype=np.uint8),
            np.array([0.5]),
            np.array([0.0]),
            np.array([150.0]),
        )
        sample = rasterize_window(ev, 0.0, 200.0)
        for bad in (-1, 2):
            with self.assertRaises(ValueError):
                sample.hand_flat(bad)
            with self.assertRaises(ValueError):
                raw_hand_columns(bad)
        self.assertEqual(raw_hand_columns(0).shape[0], 8)
        self.assertEqual(raw_hand_columns(1).shape[0], 8)

    def test_bar_passages_random_crop_and_batch_padding(self) -> None:
        # 120 BPM -> 4 bars = 16 beats = 8000 ms. Create 8 bars (32 beats) of 8th notes.
        beats = np.arange(0.0, 32.0, 0.5, dtype=np.float64)
        lanes = np.zeros((len(beats), 16), dtype=np.uint8)
        lanes[:, 1] = TAP
        ev = _make_events(lanes, beats, np.array([0.0]), np.array([120.0]))

        passages = extract_bar_passages(ev, chart_idx=0, source="iidx_dp", bars=4, stride_bars=2, min_events=8)
        # 8 bars with 4-bar window and 2-bar stride -> starts at beats 0, 8, 16.
        self.assertEqual([(p.start_beat, p.end_beat) for p in passages], [(0.0, 16.0), (8.0, 24.0), (16.0, 32.0)])

        rng = np.random.default_rng(7)
        crop = sample_random_crop(ev, rng, n_frames=CROP_FRAMES, frame_ms=FRAME_MS)
        self.assertEqual(crop.n_frames, CROP_FRAMES)

        s1 = rasterize_window(ev, 0.0, 5050.0, frame_ms=10.0)  # 505 frames
        s2 = rasterize_window(ev, 0.0, 6400.0, frame_ms=10.0)  # 640 frames
        batch = pad_grid_batch([s1, s2], multiple_of=TOKEN_STRIDE)
        self.assertEqual(batch["hand_1p"].shape, (2, 640, HAND_FLAT_CHANNELS))
        self.assertEqual(batch["rhythm"].shape, (2, 640, RHYTHM_CHANNELS))
        self.assertEqual(batch["token_mask"].shape, (2, 640 // TOKEN_STRIDE))
        self.assertEqual(int(batch["frame_mask"][0].sum()), 505)
        self.assertEqual(int(batch["frame_mask"][1].sum()), 640)


if __name__ == "__main__":
    unittest.main()
