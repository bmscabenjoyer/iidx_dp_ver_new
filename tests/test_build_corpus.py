"""Offline synthetic unit tests for iidx_dp.build_corpus."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from iidx_dp.build_corpus import (
    assign_song_groups_and_splits,
    build_corpus,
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
    Corpus,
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

    def test_decode_bms_events_json_total_ms_covers_last_event(self) -> None:
        def _doc(metadata: dict, notes: list[dict]) -> dict:
            return {
                "metadata": metadata,
                "notes": notes,
                "bpm_changes": [{"beat_fraction": "0/1", "bpm": 120.0}],
                "stops": [],
                "mines": [],
            }

        notes = [
            {"beat_fraction": "0/1", "time_ms": 0.0, "lane": 1, "note_type": "tap"},
            {"beat_fraction": "1/1", "time_ms": 500.0, "lane": 8, "note_type": "tap"},
        ]
        for metadata in (
            {"bpm": "120", "has_random": False},
            {"bpm": "120", "total_beats": 0.0, "has_random": False},
        ):
            _, times_ms, _, _, _, total_ms = decode_bms_events_json(
                _doc(metadata, notes)
            )
            self.assertGreaterEqual(total_ms, float(times_ms[-1]))
            self.assertAlmostEqual(total_ms, 500.0)

        # Event times beyond the integrated total_beats still bound total_ms.
        long_notes = [
            {"beat_fraction": "0/1", "time_ms": 0.0, "lane": 1, "note_type": "tap"},
            {"beat_fraction": "2/1", "time_ms": 1000.0, "lane": 8, "note_type": "tap"},
        ]
        _, times_ms, _, _, _, total_ms = decode_bms_events_json(
            _doc({"bpm": "120", "total_beats": 1.0, "has_random": False}, long_notes)
        )
        self.assertGreaterEqual(total_ms, float(times_ms[-1]))
        self.assertAlmostEqual(total_ms, 1000.0)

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

    def test_build_corpus_ereter_dir_override_supports_htm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            iidx_root = root / "iidx_data"
            bms_root = root / "bms_data"
            ereter_dir = root / "ereter_new"
            out_dir = root / "corpus_out"
            (iidx_root / "dp12_active").mkdir(parents=True)
            (iidx_root / "ereter_sources").mkdir(parents=True)
            (bms_root / "events").mkdir(parents=True)
            ereter_dir.mkdir(parents=True)

            arr = np.zeros((192, 17), dtype=np.uint32)
            arr[:, 16] = 15000
            arr[0, 1] = 1
            np.save(iidx_root / "dp12_active" / "song1.npy", arr)
            (iidx_root / "labeled_manifest.csv").write_text(
                "status,level,file_path,url,title,diftype,ereter_url,match_method,matched_ereter_title,match_score\n"
                "ok,12,song1.npy,https://example.invalid/s1?a,Song One,[DP ANOTHER],"
                "https://ereter.net/iidxranking/1/,exact,Song One,1.0\n",
                encoding="utf-8",
            )
            (iidx_root / "zasa_ratings.csv").write_text(
                "level,file_path,zasa_rating\n12,song1.npy,12.1\n", encoding="utf-8"
            )

            # Empty fallback dir ensures override is actually used.
            ratings_hdr = (
                "<table><thead><tr><th>☆</th><th>Title</th><th>EC diff</th><th>HC diff</th>"
                "<th>EXH diff</th><th>EC count</th><th>HC count</th><th>EXH count</th></tr></thead><tbody>"
            )
            stats_hdr = (
                "<table><thead><tr><th>☆</th><th>Title</th><th>FC</th><th>EXH</th>"
                "<th>HC</th><th>EC</th><th>AAA</th><th>AA</th><th>A</th>"
                "<th>MAXSC</th><th>MAXCL</th></tr></thead><tbody>"
            )
            (ereter_dir / "ratings.htm").write_text(
                "\ufeff" + ratings_hdr
                + "<tr><td>☆12.0</td><td><a href='/iidxranking/1/'>Song One (ANOTHER)</a></td>"
                "<td sort-value='9.123456'>★9.1</td><td sort-value='10.234567'>★10.2</td>"
                "<td sort-value='11.345678'>★11.3</td><td>150</td><td>120</td><td>30</td></tr>"
                "</tbody></table>",
                encoding="utf-8",
            )
            (ereter_dir / "stats_10.htm").write_text(
                stats_hdr
                + "<tr><td>☆10</td><td><a href='/iidxranking/10/'>Ten Song (HYPER)</a></td>"
                "<td>1</td><td>10</td><td>20</td><td>30</td><td>5</td><td>15</td><td>25</td>"
                "<td sort-value='90.0'>90.00%</td><td sort-value='7'>FULLCOMBO</td></tr>"
                "</tbody></table>",
                encoding="utf-8",
            )
            (ereter_dir / "stats_11.htm").write_text(
                stats_hdr
                + "<tr><td>☆11</td><td><a href='/iidxranking/11/'>Eleven Song (ANOTHER)</a></td>"
                "<td>1</td><td>10</td><td>20</td><td>30</td><td>5</td><td>15</td><td>25</td>"
                "<td sort-value='91.0'>91.00%</td><td sort-value='7'>FULLCOMBO</td></tr>"
                "</tbody></table>",
                encoding="utf-8",
            )
            (ereter_dir / "stats_12.htm").write_text(
                stats_hdr
                + "<tr><td>☆12</td><td><a href='/iidxranking/1/'>Song One (ANOTHER)</a></td>"
                "<td>2</td><td>30</td><td>120</td><td>150</td><td>10</td><td>50</td><td>100</td>"
                "<td sort-value='94.5'>94.50%</td><td sort-value='7'>FULLCOMBO</td></tr>"
                "</tbody></table>",
                encoding="utf-8",
            )
            (ereter_dir / "dpbms_perlevel.htm").write_text(
                "\ufeff<table><thead><tr><th>★</th><th>Title</th><th>IR</th>"
                "<th>EC diff</th><th>HC diff</th><th>EC count</th><th>HC count</th></tr></thead><tbody>"
                "<tr><td>★5</td><td><a href='/bmsranking/9/'>BMS One [DP]</a></td>"
                "<td><a href='http://example.invalid/?bmsid=9'>IR</a></td>"
                "<td sort-value='7.654321'>★7.7</td><td sort-value='-'>-</td>"
                "<td title='75.25%'>90</td><td title='50.0%'>60</td></tr></tbody></table>",
                encoding="utf-8",
            )

            (bms_root / "events" / "b1.json").write_text(
                json.dumps(
                    {
                        "metadata": {"bpm": "120", "total_beats": 4.0, "has_random": False},
                        "notes": [{"beat_fraction": "0/1", "time_ms": 0.0, "lane": 1, "note_type": "tap"}],
                        "bpm_changes": [{"beat_fraction": "0/1", "bpm": 120.0}],
                        "stops": [],
                        "mines": [],
                    }
                ),
                encoding="utf-8",
            )
            (bms_root / "ereter_labeled_manifest.csv").write_text(
                "status,has_stops,num_mines,has_random,events_path,chart_id,url,title,delta_level,"
                "gauge_total,ereter_rating_ec,ereter_rating_hc,ereter_count_ec,ereter_count_hc,"
                "ereter_rate_ec_pct,ereter_rate_hc_pct,ereter_match_method,matched_ereter_title,"
                "ereter_match_score,ereter_url,table_song_url\n"
                "ok,false,0,false,events/b1.json,b1,https://example.invalid/b1,BMS One,5,"
                "400,1.0,2.0,10,5,50.0,25.0,exact,BMS One,1.0,"
                "https://ereter.net/bmsranking/9/,https://example.invalid/bms_song\n",
                encoding="utf-8",
            )

            from iidx_dp.corpus import sha256_file

            info = build_corpus(iidx_root, bms_root, out_dir, ereter_dir=ereter_dir)
            self.assertEqual(
                info["sources"]["ereter_html_sha256"]["ratings.htm"],
                sha256_file(ereter_dir / "ratings.htm"),
            )
            self.assertEqual(
                info["sources"]["dpbms_html_sha256"]["dpbms_perlevel.htm"],
                sha256_file(ereter_dir / "dpbms_perlevel.htm"),
            )

            corpus = Corpus.open(out_dir, allow_test=True)
            df = corpus.table(split=None)
            iidx_row = df[df["source"] == "iidx_dp"].iloc[0]
            bms_row = df[df["source"] == "bms_delta"].iloc[0]
            self.assertEqual(iidx_row["title"], "Song One")
            self.assertEqual(iidx_row["diftype"], "ANOTHER")
            self.assertAlmostEqual(float(iidx_row["iidx_rating_ec"]), 9.123456, places=6)
            self.assertEqual(int(iidx_row["iidx_count_ec"]), 150)
            self.assertEqual(bms_row["title"], "BMS One")
            self.assertAlmostEqual(float(bms_row["bms_rating_ec"]), 7.654321, places=6)
            # Missing HC rating in override HTML preserves manifest value (2.0).
            self.assertAlmostEqual(float(bms_row["bms_rating_hc"]), 2.0, places=6)
            self.assertEqual(int(bms_row["bms_count_ec"]), 90)
            self.assertEqual(int(bms_row["bms_count_hc"]), 60)
            self.assertAlmostEqual(float(bms_row["bms_rate_ec_pct"]), 75.25, places=6)
            self.assertAlmostEqual(float(bms_row["bms_rate_hc_pct"]), 50.0, places=6)

            # Fallback path: missing ereter_sources raises FileNotFoundError.
            with self.assertRaises(FileNotFoundError):
                build_corpus(iidx_root, bms_root, root / "corpus_missing")

            # Fallback path: omitting ereter_dir uses <iidx-data>/ereter_sources for both IIDX and DPBMS.
            for p in ereter_dir.iterdir():
                (iidx_root / "ereter_sources" / p.name).write_bytes(p.read_bytes())
            fb_info = build_corpus(iidx_root, bms_root, root / "corpus_fallback")
            self.assertIn("ratings.htm", fb_info["sources"]["ereter_html_sha256"])
            self.assertIn("dpbms_perlevel.htm", fb_info["sources"]["dpbms_html_sha256"])


if __name__ == "__main__":
    unittest.main()
