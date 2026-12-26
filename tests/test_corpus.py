"""Offline synthetic unit tests for iidx_dp.corpus."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from iidx_dp.corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    REQUIRED_TABLE_COLUMNS,
    SCHEMA_VERSION,
    STRING_COLUMNS,
    TAP,
    ChartEvents,
    Corpus,
    SealedSplitError,
    canonical_hand_lanes,
    extract_holds,
    slice_events,
    time_at_beat,
    validate_hold_state,
)


def _kind_byte(flag: np.uint8, kind: int) -> np.uint8:
    return np.uint8(int(flag) | (kind << HOLD_KIND_SHIFT))


def _make_row(
    chart_id: str,
    song_group_id: str,
    split: str,
    title: str,
    n_events: int,
    *,
    source: str = "iidx_dp",
    has_holds: bool = False,
) -> dict:
    row: dict = {col: np.nan for col in REQUIRED_TABLE_COLUMNS}
    for col in STRING_COLUMNS:
        row[col] = ""
    row.update(
        {
            "chart_id": chart_id,
            "song_group_id": song_group_id,
            "source": source,
            "source_uri": f"synthetic://{chart_id}",
            "split": split,
            "title": title,
            "diftype": "ANOTHER",
            "level": 12,
            "delta_level": pd.NA,
            "dbr_level": np.float32(np.nan),
            "bpm_min": np.float32(150.0),
            "bpm_max": np.float32(150.0),
            "total_ms": 2000.0,
            "duration_ms": 1500.0,
            "n_events": np.int32(n_events),
            "has_holds": has_holds,
            "has_stops": False,
            "has_mines": False,
            "has_random": False,
            "gauge_total": np.float32(np.nan),
            "iidx_count_fc": pd.NA,
            "iidx_count_exh": pd.NA,
            "iidx_count_hc": pd.NA,
            "iidx_count_ec": pd.NA,
            "iidx_count_aaa": pd.NA,
            "iidx_count_aa": pd.NA,
            "iidx_count_a": pd.NA,
            "iidx_analytics_count_ec": pd.NA,
            "iidx_analytics_count_hc": pd.NA,
            "iidx_analytics_count_exh": pd.NA,
            "iidx_max_clear_code": pd.NA,
            "bms_count_ec": pd.NA,
            "bms_count_hc": pd.NA,
            "label_match_method": "unmatched",
            "label_match_score": np.float32(np.nan),
        }
    )
    return row


def _write_synthetic_corpus(root: Path, charts: list[tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    offsets = [0]
    bpm_offsets = [0]
    all_lanes, all_times, all_beats = [], [], []
    all_bpm_beats, all_bpm_values = [], []
    for meta, lanes, times, beats, bpm_b, bpm_v in charts:
        rows.append(meta)
        all_lanes.append(lanes)
        all_times.append(times)
        all_beats.append(beats)
        all_bpm_beats.append(bpm_b)
        all_bpm_values.append(bpm_v)
        offsets.append(offsets[-1] + len(lanes))
        bpm_offsets.append(bpm_offsets[-1] + len(bpm_b))

    df = pd.DataFrame(rows)
    for col in ("level", "delta_level"):
        df[col] = df[col].astype("Int16")
    for col in (
        "iidx_count_fc",
        "iidx_count_exh",
        "iidx_count_hc",
        "iidx_count_ec",
        "iidx_count_aaa",
        "iidx_count_aa",
        "iidx_count_a",
        "iidx_analytics_count_ec",
        "iidx_analytics_count_hc",
        "iidx_analytics_count_exh",
        "bms_count_ec",
        "bms_count_hc",
    ):
        df[col] = df[col].astype("Int64")
    df["iidx_max_clear_code"] = df["iidx_max_clear_code"].astype("Int8")
    df.to_parquet(root / "charts.parquet", index=False)

    np.savez_compressed(
        root / "events.npz",
        offsets=np.array(offsets, dtype=np.int64),
        lanes=np.concatenate(all_lanes, axis=0) if all_lanes else np.zeros((0, RAW_DP_LANES), dtype=np.uint8),
        times_ms=np.concatenate(all_times) if all_times else np.zeros((0,), dtype=np.float64),
        beats=np.concatenate(all_beats) if all_beats else np.zeros((0,), dtype=np.float64),
        bpm_offsets=np.array(bpm_offsets, dtype=np.int64),
        bpm_beats=np.concatenate(all_bpm_beats),
        bpm_values=np.concatenate(all_bpm_values),
    )
    info = {"schema_version": SCHEMA_VERSION, "charts": len(charts)}
    (root / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    lines = []
    for name in sorted(p.name for p in root.iterdir() if p.is_file()):
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}\n")
    (root / "MANIFEST.sha256").write_text("".join(lines), encoding="utf-8")
    return root


class TestCorpusLoader(unittest.TestCase):
    def _build_default(self, tmpdir: Path) -> Path:
        # Chart 0 (train): literal "n/a" title, holds including CN->HCN chained junction,
        # simultaneous 1P+2P notes, and a BPM change during a rest between beat 1 and beat 4.
        lanes0 = np.zeros((5, RAW_DP_LANES), dtype=np.uint8)
        lanes0[0, 1] = _kind_byte(HOLD_START, 0)         # CN start on P1 K1
        lanes0[0, 14] = TAP                               # simultaneous tap on P2 K7 (canonical 1)
        lanes0[1, 1] = _kind_byte(HOLD_ACTIVE, 0)        # CN active
        lanes0[1, 2] = TAP                               # P1 K2 tap while holding K1
        lanes0[2, 1] = _kind_byte(HOLD_END | HOLD_START, 1)  # CN ends, HCN starts immediately
        lanes0[3, 1] = _kind_byte(HOLD_ACTIVE, 1)        # HCN active
        lanes0[4, 1] = _kind_byte(HOLD_END, 1)           # HCN ends
        times0 = np.array([0.0, 200.0, 400.0, 1600.0, 2000.0], dtype=np.float64)
        beats0 = np.array([0.0, 0.5, 1.0, 3.0, 4.0], dtype=np.float64)
        bpm_b0 = np.array([0.0, 2.0], dtype=np.float64)  # BPM changes at beat 2.0 (silent rest)
        bpm_v0 = np.array([150.0, 75.0], dtype=np.float64)
        meta0 = _make_row("c0", "g0", "train", "n/a", 5, has_holds=True)

        # Chart 1 (val): single event chart.
        lanes1 = np.zeros((1, RAW_DP_LANES), dtype=np.uint8)
        lanes1[0, 15] = TAP  # P2 scratch
        meta1 = _make_row("c1", "g1", "val", "NULL", 1)

        # Chart 2 (test): empty chart (0 events), sealed by default.
        lanes2 = np.zeros((0, RAW_DP_LANES), dtype=np.uint8)
        meta2 = _make_row("c2", "g2", "test", "secret_test_title", 0)

        return _write_synthetic_corpus(
            tmpdir / "corpus",
            [
                (meta0, lanes0, times0, beats0, bpm_b0, bpm_v0),
                (meta1, lanes1, np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([120.0])),
                (meta2, lanes2, np.array([], dtype=np.float64), np.array([], dtype=np.float64), np.array([0.0]), np.array([120.0])),
            ],
        )

    def test_sealed_test_split_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._build_default(Path(tmp))
            corpus = Corpus.open(path)
            self.assertEqual(corpus.counts(), {"train": 1, "val": 1, "test": 1})
            self.assertEqual(list(corpus.table()["chart_id"]), ["c0", "c1"])
            self.assertEqual(list(corpus.table("train")["title"]), ["n/a"])
            self.assertEqual(list(corpus.table("val")["title"]), ["NULL"])
            self.assertEqual(list(corpus.chart_indices("val")), [1])

            with self.assertRaises(SealedSplitError):
                corpus.table("test")
            with self.assertRaises(SealedSplitError):
                corpus.chart_indices("test")
            with self.assertRaises(SealedSplitError):
                corpus.events(2)

            # Explicit opt-in opens test split.
            opened = Corpus.open(path, allow_test=True)
            self.assertEqual(list(opened.table("test")["chart_id"]), ["c2"])
            ev_empty = opened.events(2)
            self.assertEqual(len(ev_empty), 0)
            self.assertEqual(ev_empty.lanes.shape, (0, RAW_DP_LANES))

    def test_readonly_arrays_and_chained_hold_decoding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Corpus.open(self._build_default(Path(tmp)))
            ev = corpus.events(0)
            self.assertFalse(ev.lanes.flags.writeable)
            self.assertFalse(ev.times_ms.flags.writeable)
            self.assertFalse(ev.beats.flags.writeable)
            self.assertFalse(ev.bpm_beats.flags.writeable)
            self.assertFalse(ev.bpm_values.flags.writeable)
            self.assertFalse(ev.active_at_start.flags.writeable)

            holds = extract_holds(ev.lanes, ev.times_ms, ev.beats)
            self.assertEqual(len(holds), 2)
            self.assertEqual((holds[0].col, holds[0].start_idx, holds[0].end_idx, holds[0].kind), (1, 0, 2, "CN"))
            self.assertEqual((holds[1].col, holds[1].start_idx, holds[1].end_idx, holds[1].kind), (1, 2, 4, "HCN"))

    def test_slice_events_inherits_active_hold_and_kind(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Corpus.open(self._build_default(Path(tmp)))
            ev = corpus.events(0)

            # Mid-CN crop starting at row 1.
            s1 = slice_events(ev, 1, 3)
            self.assertEqual(int(s1.active_at_start[1]), int(_kind_byte(HOLD_ACTIVE, 0)))
            self.assertEqual(int(s1.active_at_start[2]), 0)

            # Crop starting immediately after CN->HCN chained junction (row 2).
            s2 = slice_events(ev, 3, 5)
            self.assertEqual(int(s2.active_at_start[1]), int(_kind_byte(HOLD_ACTIVE, 1)))

            # Re-slicing a crop preserves already-active state.
            s3 = slice_events(s1, 1, 2)
            self.assertEqual(int(s3.active_at_start[1]), int(_kind_byte(HOLD_ACTIVE, 0)))

            # Crop starting after final release has no active holds.
            s4 = slice_events(ev, 5, 5)
            self.assertEqual(len(s4), 0)
            self.assertEqual(int(s4.active_at_start.sum()), 0)

    def test_canonical_hand_mirroring(self) -> None:
        lanes = np.zeros((2, RAW_DP_LANES), dtype=np.uint8)
        lanes[0, 0] = TAP   # P1 scratch -> canon 0
        lanes[0, 1] = TAP   # P1 key 1   -> canon 1
        lanes[0, 7] = TAP   # P1 key 7   -> canon 7
        lanes[1, 15] = TAP  # P2 scratch -> canon 0
        lanes[1, 14] = TAP  # P2 key 7   -> canon 1
        lanes[1, 8] = TAP   # P2 key 1   -> canon 7

        left = canonical_hand_lanes(lanes, 0)
        right = canonical_hand_lanes(lanes, 1)
        self.assertEqual(left.shape, (2, 8))
        self.assertEqual(right.shape, (2, 8))
        np.testing.assert_array_equal(left[0], right[1])
        self.assertEqual(np.flatnonzero(right[1]).tolist(), [0, 1, 7])

    def test_bpm_integration_across_silent_rest(self) -> None:
        ev = ChartEvents(
            chart_id="bpm_test",
            lanes=np.zeros((0, RAW_DP_LANES), dtype=np.uint8),
            times_ms=np.zeros((0,), dtype=np.float64),
            beats=np.zeros((0,), dtype=np.float64),
            bpm_beats=np.array([0.0, 2.0, 3.0], dtype=np.float64),
            bpm_values=np.array([150.0, 75.0, 120.0], dtype=np.float64),
            active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        # 2 beats at 150 BPM = 800 ms; 1 beat at 75 BPM = 800 ms; 1 beat at 120 BPM = 500 ms.
        self.assertAlmostEqual(time_at_beat(ev, 0.0), 0.0)
        self.assertAlmostEqual(time_at_beat(ev, 2.0), 800.0)
        self.assertAlmostEqual(time_at_beat(ev, 3.0), 1600.0)
        self.assertAlmostEqual(time_at_beat(ev, 4.0), 2100.0)

    def test_manifest_tampering_and_cross_split_group_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._build_default(Path(tmp))
            info_path = path / "dataset_info.json"
            info_path.write_text(info_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                Corpus.open(path)

        with tempfile.TemporaryDirectory() as tmp:
            lanes = np.zeros((1, RAW_DP_LANES), dtype=np.uint8)
            lanes[0, 1] = TAP
            bad = _write_synthetic_corpus(
                Path(tmp) / "overlap",
                [
                    (_make_row("a", "same_song", "train", "A", 1), lanes, np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([120.0])),
                    (_make_row("b", "same_song", "val", "B", 1), lanes, np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([120.0])),
                ],
            )
            with self.assertRaises(ValueError):
                Corpus.open(bad)

    def test_hold_state_validation_catches_errors(self) -> None:
        # Orphan end.
        bad_end = np.zeros((1, RAW_DP_LANES), dtype=np.uint8)
        bad_end[0, 0] = HOLD_END
        with self.assertRaises(ValueError):
            validate_hold_state(bad_end)

        # Unclosed start.
        bad_open = np.zeros((2, RAW_DP_LANES), dtype=np.uint8)
        bad_open[0, 3] = HOLD_START
        with self.assertRaises(ValueError):
            validate_hold_state(bad_open)

        # Missing active body.
        bad_gap = np.zeros((3, RAW_DP_LANES), dtype=np.uint8)
        bad_gap[0, 3] = HOLD_START
        bad_gap[2, 3] = HOLD_END
        with self.assertRaises(ValueError):
            validate_hold_state(bad_gap)

        # Nonzero kind on tap.
        bad_kind = np.zeros((1, RAW_DP_LANES), dtype=np.uint8)
        bad_kind[0, 1] = np.uint8(int(TAP) | (1 << HOLD_KIND_SHIFT))
        with self.assertRaises(ValueError):
            validate_hold_state(bad_kind)

        # Valid chained hold passes.
        good = np.zeros((4, RAW_DP_LANES), dtype=np.uint8)
        good[0, 0] = _kind_byte(HOLD_START, 2)
        good[1, 0] = _kind_byte(HOLD_ACTIVE, 2)
        good[2, 0] = _kind_byte(HOLD_END | HOLD_START, 3)
        good[3, 0] = _kind_byte(HOLD_END, 3)
        validate_hold_state(good)

        # Coincident release + tap is valid.
        release_tap = np.zeros((2, RAW_DP_LANES), dtype=np.uint8)
        release_tap[0, 1] = HOLD_START
        release_tap[1, 1] = HOLD_END | TAP
        validate_hold_state(release_tap)

        # Tap on hold start/body (including release | start | tap) is rejected.
        for name, rows in (
            ("start_tap", [(HOLD_START | TAP,), (HOLD_END,)]),
            ("body_tap", [(HOLD_START,), (HOLD_ACTIVE | TAP,), (HOLD_END,)]),
            (
                "chain_tap",
                [
                    (HOLD_START,),
                    (HOLD_ACTIVE,),
                    (HOLD_END | HOLD_START | TAP,),
                    (HOLD_END,),
                ],
            ),
        ):
            bad = np.zeros((len(rows), RAW_DP_LANES), dtype=np.uint8)
            for row, (value,) in enumerate(rows):
                bad[row, 1] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_hold_state(bad)


if __name__ == "__main__":
    unittest.main()
