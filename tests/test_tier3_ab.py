"""Offline synthetic unit tests for iidx_dp.tier3_ab and iidx_dp.build_tier3_packet."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from iidx_dp.build_tier3_packet import (
    SystemSpec,
    build_packet_from_systems,
    load_explicit_scalers_npz,
)
from iidx_dp.corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
    time_at_beat,
)
from iidx_dp.render_chart import score_blind_ab_votes
from iidx_dp.tier3_ab import (
    ANSWER_KEY_FILENAME,
    BLIND_PACKET_FILENAME,
    VOTES_FILENAME,
    DisagreementPair,
    exact_binomial_p_value,
    format_score_markdown,
    load_votes,
    save_vote,
    score_tier3_packet,
    select_disagreement_pairs,
    validate_vote_payload,
    write_tier3_packet,
)
from iidx_dp.time_grid import PassageSpec


def _make_synthetic_chart(
    chart_id: str,
    bpm: float,
    *,
    pattern: str = "stair",
    n_bars: int = 8,
) -> ChartEvents:
    beats = np.arange(0.0, float(n_bars * 4), 0.25, dtype=np.float64)
    lanes = np.zeros((len(beats), RAW_DP_LANES), dtype=np.uint8)
    for i in range(len(beats)):
        if pattern == "stair":
            lanes[i, 1 + (i % 7)] = TAP
            if i % 2 == 0:
                lanes[i, 14 - (i % 7)] = TAP
        elif pattern == "chord":
            if i % 2 == 0:
                lanes[i, [1, 3, 5, 10, 12, 14]] = TAP
        elif pattern == "scratch":
            lanes[i, 0 if i % 4 == 0 else (2 + (i % 4))] = TAP
            lanes[i, 15 if i % 4 == 2 else (9 + (i % 4))] = TAP
        elif pattern == "hold":
            if i % 8 == 0:
                lanes[i, 1] = np.uint8(int(HOLD_START) | (1 << HOLD_KIND_SHIFT))
                lanes[i, 14] = TAP
            elif i % 8 == 6:
                lanes[i, 1] = np.uint8(int(HOLD_END) | (1 << HOLD_KIND_SHIFT))
                lanes[i, 12] = TAP
            elif 0 < (i % 8) < 6:
                lanes[i, 1] = np.uint8(int(HOLD_ACTIVE) | (1 << HOLD_KIND_SHIFT))
                if i % 2 == 0:
                    lanes[i, 5] = TAP
                    lanes[i, 10] = TAP
        else:
            lanes[i, 2 if i % 2 == 0 else 4] = TAP
            lanes[i, 11 if i % 2 == 0 else 13] = TAP
    bpm_b = np.array([0.0], dtype=np.float64)
    bpm_v = np.array([bpm], dtype=np.float64)
    zeros = np.zeros(RAW_DP_LANES, dtype=np.uint8)
    ev0 = ChartEvents(chart_id, lanes, np.zeros(len(beats)), beats, bpm_b, bpm_v, zeros)
    times = np.array([time_at_beat(ev0, float(b)) for b in beats], dtype=np.float64)
    return ChartEvents(chart_id, lanes, times, beats, bpm_b, bpm_v, zeros)


class _FakeCorpus:
    """Minimal read-only Corpus stub for offline synthetic Tier 3 tests."""

    def __init__(self, split_charts: dict[str, list[tuple[dict, ChartEvents]]]) -> None:
        self.fingerprint = "synthetic_tier3_fp"
        self._events: list[ChartEvents] = []
        self._tables: dict[str, pd.DataFrame] = {}
        self._indices: dict[str, np.ndarray] = {}
        for split, entries in split_charts.items():
            rows = []
            idxs = []
            for row, ev in entries:
                idxs.append(len(self._events))
                self._events.append(ev)
                rows.append(row)
            self._tables[split] = pd.DataFrame(rows)
            self._indices[split] = np.asarray(idxs, dtype=np.int64)

    def table(self, split: str) -> pd.DataFrame:
        if split == "test":
            raise PermissionError("test is sealed")
        return self._tables[split]

    def chart_indices(self, split: str) -> np.ndarray:
        if split == "test":
            raise PermissionError("test is sealed")
        return self._indices[split]

    def events(self, chart_idx: int) -> ChartEvents:
        return self._events[chart_idx]


class TestTier3AB(unittest.TestCase):
    def test_select_disagreement_pairs_filters_same_song_tempo_activity_and_agreement(self) -> None:
        # 5 passages:
        # 0: song S0 chart C0_H (BPM 150, active)
        # 1: song S0 chart C0_A (same song_group_id as 0, BPM 150) -> must be excluded for query 0
        # 2: song S1 chart C1   (BPM 152, active)
        # 3: song S2 chart C2   (BPM 148, active)
        # 4: song S3 chart C3   (BPM 220, outside bpm_log_tol=0.10 for 150 BPM)
        # 5: song S4 chart C4   (BPM 150, n_active_events=4 < min_events=16)
        specs = [
            PassageSpec("C0_H", 0, "iidx_dp", 0.0, 16.0, 0.0, 6400.0, 0, 32, 32, song_group_id="S0"),
            PassageSpec("C0_A", 1, "iidx_dp", 0.0, 16.0, 0.0, 6400.0, 0, 32, 32, song_group_id="S0"),
            PassageSpec("C1", 2, "iidx_dp", 0.0, 16.0, 0.0, 6300.0, 0, 32, 32, song_group_id="S1"),
            PassageSpec("C2", 3, "iidx_dp", 0.0, 16.0, 0.0, 6480.0, 0, 32, 32, song_group_id="S2"),
            PassageSpec("C3", 4, "iidx_dp", 0.0, 16.0, 0.0, 4360.0, 0, 32, 32, song_group_id="S3"),
            PassageSpec("C4", 5, "iidx_dp", 0.0, 16.0, 0.0, 6400.0, 0, 4, 4, song_group_id="S4"),
        ]
        bpms = np.log(np.array([150.0, 150.0, 152.0, 148.0, 220.0, 150.0]) / 150.0)

        # System A favors 1 (same song!), 4 (out of tempo), 5 (low activity), then 2 over 3.
        # System B favors 3 over 2 for queries 0 and 1, and agrees on 0 for query 2 & 3.
        mat_a = np.full((6, 6), 0.1, dtype=np.float32)
        mat_b = np.full((6, 6), 0.1, dtype=np.float32)
        # Query 0: A picks 2 (1/4/5 masked out), B picks 3 -> disagreement!
        mat_a[0] = [1.0, 0.99, 0.80, 0.50, 0.99, 0.99]
        mat_b[0] = [1.0, 0.99, 0.40, 0.85, 0.99, 0.99]
        # Query 1 (same song S0): A picks 2, B picks 3 -> disagreement, same song S0.
        mat_a[1] = [0.99, 1.0, 0.80, 0.50, 0.99, 0.99]
        mat_b[1] = [0.99, 1.0, 0.40, 0.85, 0.99, 0.99]
        # Query 2 (song S1): both A and B pick 3 -> agreement!
        mat_a[2] = [0.50, 0.40, 1.0, 0.90, 0.99, 0.99]
        mat_b[2] = [0.40, 0.30, 1.0, 0.88, 0.99, 0.99]
        # Query 3 (song S2): A picks 0, B picks 2 -> disagreement!
        mat_a[3] = [0.91, 0.20, 0.50, 1.0, 0.99, 0.99]
        mat_b[3] = [0.30, 0.20, 0.92, 1.0, 0.99, 0.99]

        pairs, stats = select_disagreement_pairs(
            specs,
            bpms,
            lambda lo, hi: mat_a[lo:hi],
            lambda lo, hi: mat_b[lo:hi],
            n_items=2,
            bpm_log_tol=0.10,
            min_events=16,
            levels=[11, 11, 12, 12, 12, 10],
            seed=7,
        )
        # Eligible queries: 0, 1, 2, 3 (4 has no tempo neighbors; 5 has < min_events).
        self.assertEqual(stats["n_eligible_queries"], 4)
        self.assertEqual(stats["n_agreed"], 1)
        self.assertEqual(stats["n_disagreed"], 3)
        self.assertAlmostEqual(stats["agreement_rate"], 0.25)
        self.assertEqual(len(pairs), 2)
        # Distinct songs prioritized first: one from S0 (0 or 1) and one from S2 (3).
        chosen_songs = {specs[p.query_idx].song_group_id for p in pairs}
        self.assertEqual(chosen_songs, {"S0", "S2"})
        for p in pairs:
            self.assertNotEqual(specs[p.query_idx].song_group_id, specs[p.cand_a_idx].song_group_id)
            self.assertNotEqual(specs[p.query_idx].song_group_id, specs[p.cand_b_idx].song_group_id)
            self.assertNotIn(p.cand_a_idx, (4, 5))
            self.assertNotIn(p.cand_b_idx, (4, 5))

    def test_write_packet_blind_invariance_and_sealed_test_rejection(self) -> None:
        ev0 = _make_synthetic_chart("SECRET_CHART_Q", 150.0, pattern="stair")
        ev1 = _make_synthetic_chart("SECRET_CHART_A", 150.0, pattern="hold")
        ev2 = _make_synthetic_chart("SECRET_CHART_B", 150.0, pattern="scratch")
        corpus = _FakeCorpus(
            {
                "val": [
                    ({"chart_id": "SECRET_CHART_Q", "song_group_id": "SECRET_SG_Q", "source": "iidx_dp", "title": "SECRET_SONG_TITLE_Q", "diftype": "DPA", "level": 12}, ev0),
                    ({"chart_id": "SECRET_CHART_A", "song_group_id": "SECRET_SG_A", "source": "iidx_dp", "title": "SECRET_SONG_TITLE_A", "diftype": "DPA", "level": 12}, ev1),
                    ({"chart_id": "SECRET_CHART_B", "song_group_id": "SECRET_SG_B", "source": "iidx_dp", "title": "SECRET_SONG_TITLE_B", "diftype": "DPA", "level": 12}, ev2),
                ]
            }
        )
        specs = [
            PassageSpec("SECRET_CHART_Q", 0, "iidx_dp", 0.0, 16.0, 0.0, 6400.0, 0, 64, 64, song_group_id="SECRET_SG_Q"),
            PassageSpec("SECRET_CHART_A", 1, "iidx_dp", 0.0, 16.0, 0.0, 6400.0, 0, 64, 64, song_group_id="SECRET_SG_A"),
            PassageSpec("SECRET_CHART_B", 2, "iidx_dp", 0.0, 16.0, 0.0, 6400.0, 0, 64, 64, song_group_id="SECRET_SG_B"),
        ]
        pair = DisagreementPair(0, 1, 2, 0.9, 0.4, 0.3, 0.85)
        meta_by_id = {
            "SECRET_CHART_Q": {"title": "SECRET_SONG_TITLE_Q", "level": 12},
            "SECRET_CHART_A": {"title": "SECRET_SONG_TITLE_A", "level": 12},
            "SECRET_CHART_B": {"title": "SECRET_SONG_TITLE_B", "level": 12},
        }

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PermissionError):
                write_tier3_packet(
                    corpus, specs, [pair],
                    system_a_name="MODEL_ALPHA", system_b_name="MODEL_BETA",
                    out_dir=tmp, split="test",
                )
            with self.assertRaises(ValueError):
                write_tier3_packet(
                    corpus, specs, [pair],
                    system_a_name="SAME_NAME", system_b_name="SAME_NAME",
                    out_dir=tmp, split="val",
                )

            blind_path, key_path = write_tier3_packet(
                corpus,
                specs,
                [pair],
                system_a_name="MODEL_ALPHA",
                system_b_name="MODEL_BETA",
                out_dir=tmp,
                mode="two_hand",
                source="iidx_dp",
                split="val",
                seed=13,
                chart_meta_by_id=meta_by_id,
            )
            blind_text = blind_path.read_text(encoding="utf-8")
            for forbidden in (
                "MODEL_ALPHA",
                "MODEL_BETA",
                "SECRET_CHART_Q",
                "SECRET_CHART_A",
                "SECRET_CHART_B",
                "SECRET_SG_Q",
                "SECRET_SONG_TITLE_Q",
                "SECRET_SONG_TITLE_A",
                "SECRET_SONG_TITLE_B",
            ):
                self.assertNotIn(forbidden, blind_text)

            blind_doc = json.loads(blind_text)
            self.assertEqual(len(blind_doc["items"]), 1)
            item = blind_doc["items"][0]
            self.assertEqual(item["public_item_id"], "item_001")
            self.assertIn('data-mirrored="false"', item["left_svg"])
            self.assertIn('data-mirrored="true"', item["left_mirror_svg"])
            self.assertIn('data-mirrored="true"', item["right_mirror_svg"])

            key_doc = json.loads(key_path.read_text(encoding="utf-8"))
            self.assertEqual(key_doc["system_a"], "MODEL_ALPHA")
            self.assertEqual(key_doc["system_b"], "MODEL_BETA")
            self.assertEqual(key_doc["items"][0]["query_meta"]["title"], "SECRET_SONG_TITLE_Q")

    def test_vote_persistence_validation_and_scoring_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_doc = {
                "schema_version": 1,
                "packet_id": "pkt_test",
                "mode": "two_hand",
                "source": "iidx_dp",
                "split": "val",
                "seed": 42,
                "system_a": "sys_a",
                "system_b": "sys_b",
                "items": [
                    {"item_id": "q1", "public_item_id": "item_001", "left_system": "sys_a", "right_system": "sys_b"},
                    {"item_id": "q2", "public_item_id": "item_002", "left_system": "sys_b", "right_system": "sys_a"},
                    {"item_id": "q3", "public_item_id": "item_003", "left_system": "sys_a", "right_system": "sys_b"},
                    {"item_id": "q4", "public_item_id": "item_004", "left_system": "sys_b", "right_system": "sys_a"},
                    {"item_id": "q5", "public_item_id": "item_005", "left_system": "sys_a", "right_system": "sys_b"},
                ],
            }
            (root / ANSWER_KEY_FILENAME).write_text(json.dumps(key_doc), encoding="utf-8")
            valid_ids = {f"item_{i:03d}" for i in range(1, 6)}
            votes_path = root / VOTES_FILENAME

            # Reject unknown ID and invalid choice.
            with self.assertRaises(ValueError):
                validate_vote_payload({"public_item_id": "item_999", "choice": "left"}, valid_item_ids=valid_ids)
            with self.assertRaises(ValueError):
                validate_vote_payload({"public_item_id": "item_001", "choice": "bogus"}, valid_item_ids=valid_ids)

            # Record votes: item_001 -> A (left), item_002 -> A (right), item_003 -> tie, item_004 -> neither.
            # item_005 voted then cleared.
            records = [
                {"public_item_id": "item_001", "choice": "left", "tags": ["holds", "unknown_tag", "holds"], "note": "holds matched", "mirrored_left": True},
                {"public_item_id": "item_002", "choice": "right", "tags": ["shape", "holds"], "note": "", "mirrored_right": True},
                {"public_item_id": "item_003", "choice": "tie", "tags": ["tempo"], "note": "both close"},
                {"public_item_id": "item_004", "choice": "neither", "tags": [], "note": ""},
                {"public_item_id": "item_005", "choice": "left", "tags": [], "note": "temp"},
            ]
            for rec in records:
                clean = validate_vote_payload(rec, valid_item_ids=valid_ids)
                save_vote(votes_path, clean)
            # Clear item_005.
            save_vote(
                votes_path,
                validate_vote_payload({"public_item_id": "item_005", "choice": None, "tags": [], "note": ""}, valid_item_ids=valid_ids),
            )

            loaded = load_votes(votes_path)
            self.assertNotIn("item_005", loaded)
            self.assertEqual(loaded["item_001"]["tags"], ["holds"])

            # Cross-compatible with render_chart.score_blind_ab_votes.
            legacy = score_blind_ab_votes(votes_path, root / ANSWER_KEY_FILENAME)
            self.assertEqual(legacy, {"wins_a": 2, "wins_b": 0, "ties": 1, "neither": 1, "unanswered": 1})

            summary = score_tier3_packet(root)
            self.assertEqual(summary["wins_a"], 2)
            self.assertEqual(summary["wins_b"], 0)
            self.assertEqual(summary["ties"], 1)
            self.assertEqual(summary["neither"], 1)
            self.assertEqual(summary["unanswered"], 1)
            self.assertEqual(summary["decisive"], 2)
            self.assertAlmostEqual(summary["win_rate_a"], 1.0)
            self.assertAlmostEqual(summary["sign_test_p_two_sided"], 0.5)
            self.assertEqual(summary["position_bias"], {"left": 1, "right": 1, "tie": 1, "neither": 1})
            self.assertEqual(summary["mirror_usage"], {"mirrored_left": 1, "mirrored_right": 1, "any_mirrored": 2})
            self.assertEqual(summary["notes_count"], 2)
            self.assertEqual(summary["by_tag"]["holds"]["wins_a"], 2)

            md = format_score_markdown(summary)
            self.assertIn("`sys_a` (A) vs. `sys_b` (B)", md)
            self.assertIn("| `holds` | 2 | 2 | 0 | 0 | 0 |", md)

            # Exact binomial sign test edge checks.
            self.assertIsNone(exact_binomial_p_value(0, 0))
            self.assertAlmostEqual(exact_binomial_p_value(5, 5), 1.0)
            self.assertAlmostEqual(exact_binomial_p_value(10, 0), 2.0 / 1024.0)

    def test_build_packet_from_systems_and_scaler_loader_end_to_end(self) -> None:
        patterns = ("stair", "chord", "scratch", "hold", "trill")
        train_entries = []
        val_entries = []
        for i, pat in enumerate(patterns):
            ev_tr = _make_synthetic_chart(f"tr_{i}", 150.0 + i, pattern=pat)
            train_entries.append(
                ({"chart_id": f"tr_{i}", "song_group_id": f"sg_tr_{i}", "source": "iidx_dp", "title": f"TR {i}", "diftype": "DPA", "level": 10 + (i % 3)}, ev_tr)
            )
            ev_va = _make_synthetic_chart(f"va_{i}", 150.0 + (i % 3), pattern=pat)
            val_entries.append(
                ({"chart_id": f"va_{i}", "song_group_id": f"sg_va_{i}", "source": "iidx_dp", "title": f"VAL_TITLE_{i}", "diftype": "DPA", "level": 10 + (i % 3)}, ev_va)
            )
        corpus = _FakeCorpus({"train": train_entries, "val": val_entries})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Test both scaler .npz naming conventions.
            p1 = root / "sc1.npz"
            p2 = root / "sc2.npz"
            np.savez(p1, m1=np.zeros(31), s1=np.ones(31), m2=np.zeros(69), s2=np.ones(69))
            np.savez(p2, mean_1h=np.zeros(31), std_1h=np.ones(31), mean_2h=np.zeros(69), std_2h=np.ones(69))
            s1a, s2a = load_explicit_scalers_npz(p1)
            s1b, s2b = load_explicit_scalers_npz(p2)
            self.assertEqual(s1a.mean.shape, (31,))
            self.assertEqual(s2b.std.shape, (69,))

            out_dir = root / "pkt"
            report = build_packet_from_systems(
                corpus,
                SystemSpec(name="b0_explicit", kind="b0"),
                SystemSpec(name="td_baseline", kind="tempo_density"),
                out_dir=out_dir,
                mode="two_hand",
                source="iidx_dp",
                n_items=4,
                bpm_log_tol=0.10,
                min_events=8,
                seed=42,
            )
            self.assertTrue((out_dir / BLIND_PACKET_FILENAME).is_file())
            self.assertTrue((out_dir / ANSWER_KEY_FILENAME).is_file())
            self.assertGreaterEqual(report["sampling_stats"]["n_selected"], 1)
            blind_raw = (out_dir / BLIND_PACKET_FILENAME).read_text(encoding="utf-8")
            self.assertNotIn("b0_explicit", blind_raw)
            self.assertNotIn("td_baseline", blind_raw)
            self.assertNotIn("VAL_TITLE_", blind_raw)


if __name__ == "__main__":
    unittest.main()
