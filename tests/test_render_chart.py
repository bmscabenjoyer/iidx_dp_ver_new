"""Offline synthetic unit tests for iidx_dp.render_chart."""

from __future__ import annotations

import unittest

import numpy as np

from iidx_dp.corpus import HOLD_ACTIVE, HOLD_END, HOLD_KIND_SHIFT, HOLD_START, RAW_DP_LANES, TAP, ChartEvents, time_at_beat
from iidx_dp.render_chart import (
    render_passage_ms_svg,
    render_passage_svg,
)


def _make_chart() -> ChartEvents:
    beats = np.array([0.0, 1.0, 4.0, 8.0, 12.0], dtype=np.float64)
    lanes = np.zeros((5, 16), dtype=np.uint8)
    lanes[0, 0] = TAP  # 1P scratch
    lanes[0, 1] = np.uint8(int(HOLD_START) | (1 << HOLD_KIND_SHIFT))  # HCN
    lanes[1, 1] = np.uint8(int(HOLD_ACTIVE) | (1 << HOLD_KIND_SHIFT))
    lanes[1, 14] = TAP
    lanes[2, 1] = np.uint8(int(HOLD_END) | (1 << HOLD_KIND_SHIFT))
    lanes[3, 15] = TAP  # 2P scratch
    lanes[4, 7] = TAP
    bpm_b = np.array([0.0, 8.0], dtype=np.float64)
    bpm_v = np.array([150.0, 180.0], dtype=np.float64)
    ev0 = ChartEvents("c1", lanes, np.zeros(5), beats, bpm_b, bpm_v, np.zeros(RAW_DP_LANES, dtype=np.uint8))
    times = np.array([time_at_beat(ev0, float(b)) for b in beats], dtype=np.float64)
    return ChartEvents("c1", lanes, times, beats, bpm_b, bpm_v, ev0.active_at_start)


class TestRenderChart(unittest.TestCase):
    def test_svg_rendering_hides_title_when_blind_and_shows_bpm_change(self) -> None:
        ev = _make_chart()
        svg = render_passage_svg(ev, 0.0, 16.0, title="SECRET_SONG_TITLE", blind=True)
        self.assertTrue(svg.startswith("<svg "))
        self.assertTrue(svg.endswith("</svg>"))
        self.assertNotIn("SECRET_SONG_TITLE", svg)
        self.assertIn("BPM 150→180", svg)
        # HCN magenta body present.
        self.assertIn("#ec4899", svg)

        svg_non_blind = render_passage_svg(ev, 0.0, 16.0, title="VISIBLE_TITLE", blind=False)
        self.assertIn("VISIBLE_TITLE", svg_non_blind)

    def test_bpm_sequence_fractional_precision_mid_hold_and_coincident_junction(self) -> None:
        beats = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
        lanes = np.zeros((len(beats), RAW_DP_LANES), dtype=np.uint8)
        lanes[0, 1] = np.uint8(int(HOLD_START) | (0 << HOLD_KIND_SHIFT))
        lanes[1, 1] = np.uint8(int(HOLD_ACTIVE) | (0 << HOLD_KIND_SHIFT))
        lanes[2, 1] = np.uint8(int(HOLD_END) | int(HOLD_START) | (0 << HOLD_KIND_SHIFT))
        lanes[3, 1] = np.uint8(int(HOLD_ACTIVE) | (0 << HOLD_KIND_SHIFT))
        lanes[4, 1] = np.uint8(int(HOLD_END) | (0 << HOLD_KIND_SHIFT))
        lanes[5, 7] = TAP
        bpm_b = np.array([0.0, 4.0, 8.0], dtype=np.float64)
        bpm_v = np.array([150.5, 180.0, 150.5], dtype=np.float64)
        zeros = np.zeros(RAW_DP_LANES, dtype=np.uint8)
        ev0 = ChartEvents("c2", lanes, np.zeros(len(beats)), beats, bpm_b, bpm_v, zeros)
        times = np.array([time_at_beat(ev0, float(b)) for b in beats], dtype=np.float64)
        ev = ChartEvents("c2", lanes, times, beats, bpm_b, bpm_v, zeros)

        svg = render_passage_svg(ev, 0.0, 12.0, blind=True)
        self.assertIn("BPM 150.5→180→150.5", svg)
        self.assertIn("data-role=\"hold-junction\"", svg)
        self.assertIn("#f59e0b", svg)

        # Render starting mid-hold so the open hold spans into the window.
        mid_svg = render_passage_svg(ev, 1.5, 3.5, blind=True)
        self.assertIn("BPM 150.5", mid_svg)
        self.assertIn("#f59e0b", mid_svg)
        self.assertIn("data-role=\"hold-junction\"", mid_svg)

    def test_physical_time_ms_renderer_blind_metadata_and_mirror(self) -> None:
        ev = _make_chart()
        svg = render_passage_ms_svg(
            ev,
            0.0,
            4000.0,
            start_beat=0.0,
            end_beat=8.0,
            px_per_sec=72.0,
            title="SECRET_TITLE",
            blind=True,
        )
        self.assertTrue(svg.startswith("<svg "))
        self.assertTrue(svg.endswith("</svg>"))
        self.assertNotIn("SECRET_TITLE", svg)
        self.assertNotIn("c1", svg)
        self.assertIn('data-mirrored="false"', svg)
        self.assertIn("BPM 150→180", svg)
        self.assertIn("#ec4899", svg)

        svg_mirror = render_passage_ms_svg(
            ev,
            0.0,
            4000.0,
            start_beat=0.0,
            end_beat=8.0,
            mirror=True,
            blind=True,
        )
        self.assertIn('data-mirrored="true"', svg_mirror)
        self.assertIn("MIRROR", svg_mirror)
        self.assertNotEqual(svg, svg_mirror)

        svg_named = render_passage_ms_svg(
            ev,
            0.0,
            4000.0,
            start_beat=0.0,
            end_beat=8.0,
            title="VISIBLE_TITLE",
            blind=False,
        )
        self.assertIn("VISIBLE_TITLE", svg_named)


if __name__ == "__main__":
    unittest.main()
