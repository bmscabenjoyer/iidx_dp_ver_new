"""Offline synthetic unit tests for iidx_dp.render_chart."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from iidx_dp.corpus import HOLD_ACTIVE, HOLD_END, HOLD_KIND_SHIFT, HOLD_START, RAW_DP_LANES, TAP, ChartEvents, time_at_beat
from iidx_dp.render_chart import BlindABItem, render_passage_svg, write_blind_ab_packet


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

    def test_blind_ab_packet_writes_html_and_separate_key(self) -> None:
        ev = _make_chart()
        svg = render_passage_svg(ev, 0.0, 16.0, blind=True)
        item = BlindABItem(
            item_id="q0",
            query_svg=svg,
            cand_a_svg=svg,
            cand_b_svg=svg,
            query_meta={"chart_id": "c1"},
            cand_a_meta={"chart_id": "c2"},
            cand_b_meta={"chart_id": "c3"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            html_path, key_path = write_blind_ab_packet(
                [item],
                system_a_name="explicit_b0",
                system_b_name="mae_stage1",
                out_dir=Path(tmp),
                seed=7,
            )
            html_text = html_path.read_text(encoding="utf-8")
            key_data = json.loads(key_path.read_text(encoding="utf-8"))
            self.assertIn("Candidate Left", html_text)
            self.assertNotIn("explicit_b0", html_text)
            self.assertNotIn("mae_stage1", html_text)
            self.assertEqual(len(key_data["items"]), 1)
            self.assertEqual(
                {key_data["items"][0]["left_system"], key_data["items"][0]["right_system"]},
                {"explicit_b0", "mae_stage1"},
            )


if __name__ == "__main__":
    unittest.main()
