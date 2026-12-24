"""Offline synthetic unit tests for iidx_dp.render_chart."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from iidx_dp.corpus import HOLD_ACTIVE, HOLD_END, HOLD_KIND_SHIFT, HOLD_START, RAW_DP_LANES, TAP, ChartEvents, time_at_beat
from iidx_dp.render_chart import (
    BlindABItem,
    build_blind_ab_packet_from_rankings,
    render_passage_svg,
    score_blind_ab_votes,
    write_blind_ab_packet,
)
from iidx_dp.time_grid import PassageSpec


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
            # Raw item IDs stay out of HTML; public opaque labels are used instead.
            self.assertNotIn('"q0"', html_text)
            self.assertNotIn(">q0<", html_text)
            self.assertIn('data-item="item_001"', html_text)
            self.assertIn("item_001", html_text)
            self.assertEqual(len(key_data["items"]), 1)
            self.assertEqual(key_data["items"][0]["item_id"], "q0")
            self.assertEqual(
                {key_data["items"][0]["left_system"], key_data["items"][0]["right_system"]},
                {"explicit_b0", "mae_stage1"},
            )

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

    def test_build_from_rankings_and_score_votes_round_trip(self) -> None:
        ev = _make_chart()

        class FakeCorpus:
            def events(self, idx: int) -> ChartEvents:
                return ev

        specs = [
            PassageSpec(
                chart_id="c1",
                chart_idx=0,
                source="iidx_dp",
                start_beat=float(i * 4),
                end_beat=float(i * 4 + 8),
                start_ms=0.0,
                end_ms=1000.0,
                start_event_idx=0,
                end_event_idx=4,
                n_active_events=4,
            )
            for i in range(5)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            html_path, key_path = build_blind_ab_packet_from_rankings(
                FakeCorpus(),
                specs,
                specs,
                specs,
                system_a_name="sys_a",
                system_b_name="sys_b",
                out_dir=Path(tmp),
                seed=11,
            )
            html_text = html_path.read_text(encoding="utf-8")
            key_data = json.loads(key_path.read_text(encoding="utf-8"))
            self.assertNotIn("c1", html_text)
            self.assertNotIn("sys_a", html_text)
            self.assertNotIn("sys_b", html_text)
            for i in range(5):
                self.assertIn(f'data-item="item_{i + 1:03d}"', html_text)
            self.assertEqual(len(key_data["items"]), 5)
            self.assertIn("c1", key_data["items"][0]["item_id"])

            votes_path = Path(tmp) / "votes.jsonl"
            records = key_data["items"]
            chosen = ["left", "right", "tie", "neither", None]
            lines = []
            for record, choice in zip(records, chosen):
                lines.append(
                    json.dumps({"item_id": record["public_item_id"], "choice": choice})
                )
            votes_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            summary = score_blind_ab_votes(votes_path, key_path)
            self.assertEqual(set(summary.keys()), {"wins_a", "wins_b", "ties", "neither", "unanswered"})
            self.assertEqual(summary["ties"], 1)
            self.assertEqual(summary["neither"], 1)
            self.assertEqual(summary["unanswered"], 1)
            expected_a = sum(
                1
                for record, choice in zip(records[:2], chosen[:2])
                if (choice == "left" and record["left_system"] == "sys_a")
                or (choice == "right" and record["right_system"] == "sys_a")
            )
            self.assertEqual(summary["wins_a"], expected_a)
            self.assertEqual(summary["wins_b"], 2 - expected_a)

    def test_mirror_and_highlight_side_rendering(self) -> None:
        # Single tap on 1P scratch (col 0) and 1P key 1 (col 1) only.
        beats = np.array([0.0, 2.0], dtype=np.float64)
        lanes = np.zeros((2, RAW_DP_LANES), dtype=np.uint8)
        lanes[0, 0] = TAP  # 1P scratch -> mirrors to 2P scratch (col 15)
        lanes[1, 1] = TAP  # 1P key 1   -> mirrors to 2P key 7 (col 14)
        bpm_b = np.array([0.0], dtype=np.float64)
        bpm_v = np.array([150.0], dtype=np.float64)
        ev0 = ChartEvents("c_m", lanes, np.zeros(2), beats, bpm_b, bpm_v, np.zeros(RAW_DP_LANES, dtype=np.uint8))
        times = np.array([time_at_beat(ev0, float(b)) for b in beats], dtype=np.float64)
        ev = ChartEvents("c_m", lanes, times, beats, bpm_b, bpm_v, ev0.active_at_start)

        svg_orig = render_passage_svg(ev, 0.0, 4.0, title="SECRET", blind=True, mirror=False)
        svg_mirr = render_passage_svg(ev, 0.0, 4.0, title="SECRET", blind=True, mirror=True)
        self.assertNotIn("SECRET", svg_mirr)
        self.assertIn('data-mirrored="false"', svg_orig)
        self.assertIn('data-mirrored="true"', svg_mirr)
        self.assertIn("| MIRROR", svg_mirr)

        # Original 1P scratch sits at x=34+1=35.0; mirrored 2P scratch sits at x=272+1=273.0.
        self.assertIn('x="35.0"', svg_orig)
        self.assertNotIn('x="273.0"', svg_orig)
        self.assertIn('x="273.0"', svg_mirr)
        self.assertNotIn('x="35.0"', svg_mirr)

        # Highlighting 2P dims notes coming from 1P (source side 0).
        svg_dim = render_passage_svg(ev, 0.0, 4.0, blind=True, highlight_side=1)
        self.assertIn('fill-opacity="0.25"', svg_dim)
        with self.assertRaises(ValueError):
            render_passage_svg(ev, 0.0, 4.0, highlight_side=2)


if __name__ == "__main__":
    unittest.main()
