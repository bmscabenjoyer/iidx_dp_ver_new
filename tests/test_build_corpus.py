"""Offline synthetic unit tests for iidx_dp.build_corpus."""

from __future__ import annotations

import math
import unittest

import numpy as np

from iidx_dp.build_corpus import (
    assign_song_groups_and_splits,
    decode_bms_events_json,
    decode_iidx_dense,
    normalize_diftype,
)
from iidx_dp.corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_SHIFT,
    HOLD_START,
    TAP,
    extract_holds,
    validate_hold_state,
)


class TestBuildCorpusHelpers(unittest.TestCase):
    def test_decode_iidx_dense_chained_mss_and_bpm_in_rest(self) -> None:
        arr = np.zeros((192, 17), dtype=np.uint32)
        arr[:96, 16] = 15000  # 150 BPM for beats 0..2
        arr[96:, 16] = 7500   # 75 BPM for beats 2..4 (changes during silent rest)
        # Chained MSS on P1 scratch (col 0): rows 0..24, 24..48
        arr[0, 0] = 8
        arr[1:24, 0] = 9
        arr[24, 0] = 8
        arr[25:48, 0] = 9
        arr[48, 0] = 8
        # Tap on P2 key 7 (col 14) at row 144 (beat 3.0)
        arr[144, 14] = 1

        lanes, times_ms, beats, bpm_beats, bpm_values, total_ms = decode_iidx_dense(arr)
        validate_hold_state(lanes)
        self.assertEqual(bpm_beats.tolist(), [0.0, 2.0])
        self.assertEqual(bpm_values.tolist(), [150.0, 75.0])
        self.assertEqual(beats.tolist(), [0.0, 0.5, 1.0, 3.0])
        # Beat 3.0: 2 beats @ 150 BPM (800 ms) + 1 beat @ 75 BPM (800 ms) = 1600 ms.
        self.assertAlmostEqual(times_ms[-1], 1600.0)
        self.assertAlmostEqual(total_ms, 2400.0)
        # Junction row 1 has both END and START with MSS kind (3).
        self.assertEqual(int(lanes[1, 0]), int(HOLD_END | HOLD_START) | (3 << HOLD_KIND_SHIFT))
        holds = extract_holds(lanes, times_ms, beats)
        self.assertEqual([(h.start_idx, h.end_idx, h.kind) for h in holds], [(0, 1, "MSS"), (1, 2, "MSS")])

    def test_decode_bms_events_json_strict_and_holds(self) -> None:
        doc = {
            "metadata": {"bpm": "120", "total_beats": 4.0, "has_random": False},
            "notes": [
                {"beat_fraction": "0/1", "time_ms": 0.0, "lane": 1, "note_type": "charge_start"},
                {"beat_fraction": "1/1", "time_ms": 500.0, "lane": 8, "note_type": "tap"},
                {"beat_fraction": "2/1", "time_ms": 1000.0, "lane": 1, "note_type": "charge_end"},
            ],
            "bpm_changes": [
                {"beat_fraction": "0/1", "bpm": 120.0},
                {"beat_fraction": "3/1", "bpm": 60.0},
            ],
            "stops": [],
            "mines": [],
        }
        lanes, times_ms, beats, bpm_beats, bpm_values, total_ms = decode_bms_events_json(doc)
        validate_hold_state(lanes)
        self.assertEqual(lanes.shape, (3, 16))
        self.assertEqual(int(lanes[1, 1]), int(HOLD_ACTIVE))
        self.assertEqual(int(lanes[1, 8]), int(TAP))
        self.assertEqual(bpm_beats.tolist(), [0.0, 3.0])
        self.assertEqual(bpm_values.tolist(), [120.0, 60.0])
        # 3 beats @ 120 BPM (1500 ms) + 1 beat @ 60 BPM (1000 ms) = 2500 ms.
        self.assertAlmostEqual(total_ms, 2500.0)
        self.assertTrue(math.isclose(times_ms[2], 1000.0))

        # Reject non-strict BMS charts with stops.
        bad_doc = dict(doc, stops=[{"beat_fraction": "1/1", "stop_units": 48.0}])
        with self.assertRaises(ValueError):
            decode_bms_events_json(bad_doc)

    def test_song_grouping_inherits_most_held_out_v14_split(self) -> None:
        rows = [
            {"chart_id": "iidx:a_dp12", "title": "Song A", "_song_id": "s1", "_v14_key": "a_dp12", "_bms_song_url": ""},
            {"chart_id": "iidx:a_dp10", "title": "Song A", "_song_id": "s1", "_v14_key": "a_dp10", "_bms_song_url": ""},
            {"chart_id": "bms:sha", "title": "Song A [DP14]", "_song_id": "sha", "_v14_key": "bms:sha", "_bms_song_url": ""},
            {"chart_id": "iidx:new_dp10", "title": "Brand New", "_song_id": "s2", "_v14_key": "new_dp10", "_bms_song_url": ""},
        ]
        assign_song_groups_and_splits(rows, {"a_dp12": "test", "bms:sha": "train"})
        # DP10 and BMS charts belonging to a test song inherit 'test'.
        self.assertEqual(rows[0]["split"], "test")
        self.assertEqual(rows[1]["split"], "test")
        self.assertEqual(rows[2]["split"], "test")
        self.assertEqual(len({r["song_group_id"] for r in rows[:3]}), 1)
        self.assertNotEqual(rows[3]["song_group_id"], rows[0]["song_group_id"])
        self.assertIn(rows[3]["split"], ("train", "val", "test"))

    def test_normalize_diftype(self) -> None:
        self.assertEqual(normalize_diftype("[DP ANOTHER]"), "ANOTHER")
        self.assertEqual(normalize_diftype("[DP LEGGENDARIA]"), "LEGGENDARIA")
        self.assertEqual(normalize_diftype("HYPER"), "HYPER")
        self.assertEqual(normalize_diftype(""), "")

    def test_opt_int_handles_unknown_markers(self) -> None:
        from iidx_dp.build_corpus import _opt_int

        self.assertIsNone(_opt_int(""))
        self.assertIsNone(_opt_int("？"))
        self.assertIsNone(_opt_int("?"))
        self.assertIsNone(_opt_int("-"))
        self.assertEqual(_opt_int("12"), 12)


if __name__ == "__main__":
    unittest.main()
