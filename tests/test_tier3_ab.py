"""Offline synthetic unit tests for iidx_dp.tier3_ab and the Gate 3 packet builder."""

from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from iidx_dp.build_tier3_packet import build_packet_from_indices
from iidx_dp.corpus import RAW_DP_LANES, TAP, ChartEvents, time_at_beat
from iidx_dp.search_index import INDEX_SCHEMA_VERSION, SearchIndex
from iidx_dp.tier3_ab import (
    ANSWER_KEY_FILENAME,
    BLIND_PACKET_FILENAME,
    PACKET_SCHEMA_VERSION,
    VOTES_FILENAME,
    DisagreementPair,
    assignment_commitment,
    exact_binomial_p_value,
    load_votes,
    packet_fingerprint,
    save_vote,
    score_tier3_packet,
    validate_vote_payload,
    write_tier3_packet,
)
from iidx_dp.time_grid import PassageSpec


def _make_ev(chart_id: str, lane: int = 1, bpm: float = 150.0) -> ChartEvents:
    beats = np.arange(0.0, 16.0, 0.5, dtype=np.float64)
    lanes = np.zeros((len(beats), RAW_DP_LANES), dtype=np.uint8)
    lanes[:, lane] = TAP
    bpm_b = np.array([0.0], dtype=np.float64)
    bpm_v = np.array([bpm], dtype=np.float64)
    zeros = np.zeros(RAW_DP_LANES, dtype=np.uint8)
    ev0 = ChartEvents(chart_id, lanes, np.zeros(len(beats)), beats, bpm_b, bpm_v, zeros)
    times = np.array([time_at_beat(ev0, float(b)) for b in beats], dtype=np.float64)
    return ChartEvents(chart_id, lanes, times, beats, bpm_b, bpm_v, zeros)


class _MiniCorpus:
    def __init__(self, events_list: list[ChartEvents]) -> None:
        self.fingerprint = "synthetic_tier3_fp"
        self._events = events_list

    def events(self, idx: int) -> ChartEvents:
        return self._events[idx]


def _build_packet(
    out_dir: Path,
    *,
    n_pairs: int = 7,
    system_a: str = "SECRET_SYSTEM_A",
    system_b: str = "SECRET_SYSTEM_B",
) -> tuple[Path, Path]:
    corpus = _MiniCorpus(
        [
            _make_ev("SECRET_CHART_Q", 1),
            _make_ev("SECRET_CHART_A", 3),
            _make_ev("SECRET_CHART_B", 5),
        ]
    )
    specs = [
        PassageSpec("SECRET_CHART_Q", 0, "iidx_dp", 0.0, 8.0, 0.0, 3200.0, 0, 16, 32, song_group_id="SECRET_SG_Q"),
        PassageSpec("SECRET_CHART_A", 1, "iidx_dp", 0.0, 8.0, 0.0, 3200.0, 0, 16, 32, song_group_id="SECRET_SG_A"),
        PassageSpec("SECRET_CHART_B", 2, "iidx_dp", 0.0, 8.0, 0.0, 3200.0, 0, 16, 32, song_group_id="SECRET_SG_B"),
    ]
    pairs = [DisagreementPair(0, 1, 2, 0.9, 0.4, 0.3, 0.85) for _ in range(n_pairs)]
    return write_tier3_packet(
        corpus,
        specs,
        pairs,
        system_a_name=system_a,
        system_b_name=system_b,
        out_dir=out_dir,
        seed=19,
        chart_meta_by_id={
            "SECRET_CHART_Q": {"title": "HIDDEN_SONG_Q", "level": 12},
            "SECRET_CHART_A": {"title": "HIDDEN_SONG_A", "level": 12},
            "SECRET_CHART_B": {"title": "HIDDEN_SONG_B", "level": 12},
        },
    )


def _vote_payload(
    blind_doc: dict,
    public_item_id: str,
    *,
    choice: str | None,
    tags: list[str] | None = None,
    note: str = "",
) -> dict:
    return {
        "schema_version": PACKET_SCHEMA_VERSION,
        "packet_id": blind_doc["packet_id"],
        "packet_fingerprint": blind_doc["packet_fingerprint"],
        "public_item_id": public_item_id,
        "choice": choice,
        "tags": tags or [],
        "note": note,
    }


class TestTier3AB(unittest.TestCase):
    def test_packet_fingerprint_detects_reordered_items_and_changed_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blind_path, key_path = _build_packet(Path(tmp), n_pairs=3)
            blind_doc = json.loads(blind_path.read_text(encoding="utf-8"))
            key_doc = json.loads(key_path.read_text(encoding="utf-8"))

            self.assertEqual(packet_fingerprint(blind_doc), blind_doc["packet_fingerprint"])
            self.assertEqual(key_doc["packet_fingerprint"], blind_doc["packet_fingerprint"])
            self.assertEqual(assignment_commitment(key_doc), key_doc["assignment_commitment"])
            self.assertEqual(
                blind_doc["assignment_commitment"],
                key_doc["assignment_commitment"],
            )

            reordered = copy.deepcopy(blind_doc)
            reordered["items"] = list(reversed(reordered["items"]))
            self.assertNotEqual(packet_fingerprint(reordered), blind_doc["packet_fingerprint"])

            changed_blind = copy.deepcopy(blind_doc)
            changed_blind["items"][0]["left_svg"] = changed_blind["items"][0]["left_svg"] + "<!-- changed -->"
            self.assertNotEqual(packet_fingerprint(changed_blind), blind_doc["packet_fingerprint"])

            changed_key = copy.deepcopy(key_doc)
            changed_key["items"][0]["left_meta"]["start_ms"] += 100.0
            self.assertNotEqual(
                assignment_commitment(changed_key),
                key_doc["assignment_commitment"],
            )

    def test_stale_vote_and_wrong_answer_key_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blind_path, key_path = _build_packet(root, n_pairs=2)
            blind_doc = json.loads(blind_path.read_text(encoding="utf-8"))
            valid_ids = {item["public_item_id"] for item in blind_doc["items"]}
            votes_path = root / VOTES_FILENAME

            stale = _vote_payload(blind_doc, "item_001", choice="left")
            stale["packet_fingerprint"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Vote packet fingerprint mismatch"):
                validate_vote_payload(
                    stale,
                    packet_id=blind_doc["packet_id"],
                    packet_fingerprint=blind_doc["packet_fingerprint"],
                    valid_item_ids=valid_ids,
                )

            old_fp = "f" * 64
            old_record = validate_vote_payload(
                {**_vote_payload(blind_doc, "item_001", choice="left"), "packet_fingerprint": old_fp},
                packet_id=blind_doc["packet_id"],
                packet_fingerprint=old_fp,
                valid_item_ids=valid_ids,
            )
            save_vote(votes_path, old_record, packet_fingerprint=old_fp)
            before = votes_path.read_bytes()
            with self.assertRaisesRegex(ValueError, "Vote packet fingerprint mismatch"):
                load_votes(votes_path, packet_fingerprint=blind_doc["packet_fingerprint"])
            new_record = validate_vote_payload(
                _vote_payload(blind_doc, "item_001", choice="right"),
                packet_id=blind_doc["packet_id"],
                packet_fingerprint=blind_doc["packet_fingerprint"],
                valid_item_ids=valid_ids,
            )
            with self.assertRaisesRegex(ValueError, "Vote packet fingerprint mismatch"):
                save_vote(
                    votes_path,
                    new_record,
                    packet_fingerprint=blind_doc["packet_fingerprint"],
                    packet_id=blind_doc["packet_id"],
                )
            self.assertEqual(votes_path.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, "Vote packet fingerprint mismatch"):
                score_tier3_packet(root)

            # Valid vote then tampered answer key is rejected by commitment verification.
            votes_path.unlink()
            save_vote(votes_path, new_record, packet_fingerprint=blind_doc["packet_fingerprint"])
            key_doc = json.loads(key_path.read_text(encoding="utf-8"))
            key_doc["items"][0]["left_meta"]["chart_id"] = "TAMPERED_CANDIDATE"
            key_path.write_text(json.dumps(key_doc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Answer key commitment mismatch"):
                score_tier3_packet(root)

    def test_ties_and_neither_do_not_enter_sign_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blind_path, key_path = _build_packet(root, n_pairs=7)
            blind_doc = json.loads(blind_path.read_text(encoding="utf-8"))
            key_doc = json.loads(key_path.read_text(encoding="utf-8"))
            valid_ids = {item["public_item_id"] for item in blind_doc["items"]}
            sys_a = key_doc["system_a"]
            outcomes = ["wins_a", "wins_a", "wins_a", "wins_b", "tie", "tie", "neither"]

            for key_item, outcome in zip(key_doc["items"], outcomes):
                public_id = key_item["public_item_id"]
                if outcome == "tie":
                    choice = "tie"
                elif outcome == "neither":
                    choice = "neither"
                elif outcome == "wins_a":
                    choice = "left" if key_item["left_system"] == sys_a else "right"
                else:
                    choice = "left" if key_item["left_system"] != sys_a else "right"
                record = validate_vote_payload(
                    _vote_payload(blind_doc, public_id, choice=choice),
                    packet_id=blind_doc["packet_id"],
                    packet_fingerprint=blind_doc["packet_fingerprint"],
                    valid_item_ids=valid_ids,
                )
                save_vote(root / VOTES_FILENAME, record, packet_fingerprint=blind_doc["packet_fingerprint"])

            summary = score_tier3_packet(root)
            self.assertEqual(summary["n_items"], 7)
            self.assertEqual(summary["answered"], 7)
            self.assertEqual(summary["wins_a"], 3)
            self.assertEqual(summary["wins_b"], 1)
            self.assertEqual(summary["ties"], 2)
            self.assertEqual(summary["neither"], 1)
            self.assertEqual(summary["unanswered"], 0)
            self.assertEqual(summary["decisive_rate_a"], 0.75)
            self.assertEqual(summary["two_sided_sign_test_p"], 0.625)
            self.assertEqual(exact_binomial_p_value(3, 1), 0.625)

    def test_public_packet_contains_no_identity_or_system_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blind_path, key_path = _build_packet(Path(tmp), n_pairs=2)
            blind_text = blind_path.read_text(encoding="utf-8")
            for forbidden in (
                "SECRET_SYSTEM_A",
                "SECRET_SYSTEM_B",
                "SECRET_CHART_Q",
                "SECRET_CHART_A",
                "SECRET_CHART_B",
                "SECRET_SG_Q",
                "HIDDEN_SONG_Q",
                "HIDDEN_SONG_A",
                "HIDDEN_SONG_B",
            ):
                self.assertNotIn(forbidden, blind_text)

            blind_doc = json.loads(blind_text)
            self.assertEqual(blind_doc["schema_version"], 2)
            self.assertEqual(len(blind_doc["items"]), 2)
            for item in blind_doc["items"]:
                self.assertRegex(item["public_item_id"], r"^item_\d{3}$")
                for field in ("left_svg", "left_mirror_svg", "right_svg", "right_mirror_svg"):
                    self.assertIn('data-mirrored="', item[field])
            self.assertNotIn("SECRET_CHART_Q", blind_doc["packet_id"])
            key_doc = json.loads(key_path.read_text(encoding="utf-8"))
            self.assertEqual(key_doc["system_a"], "SECRET_SYSTEM_A")
            self.assertEqual(key_doc["items"][0]["query_meta"]["title"], "HIDDEN_SONG_Q")

    def test_build_packet_from_indices_song_cap_strata_and_shortfall(self) -> None:
        records = []
        titles = {}
        for i in range(6):
            song = "sg_q0" if i in (0, 1) else ("sg_q1" if i == 2 else f"sg_c{i}")
            rec = {
                "id": i,
                "passage_mode": "fixed",
                "split": "val" if i < 3 else "train",
                "chart_idx": i,
                "chart_id": f"chart_{i}",
                "song_group_id": song,
                "title": f"Song {i}",
                "diftype": "DPA",
                "level": 12,
                "start_beat": 0.0,
                "end_beat": 8.0,
                "start_bar": 0.0,
                "end_bar": 2.0,
                "n_bars": 2.0,
                "start_ms": 0.0,
                "end_ms": 3200.0,
                "duration_ms": 3200.0,
                "bpm": 150.0,
                "eff_bpm": 150.0,
                "log_bpm": math.log(150.0),
                "n1": 16,
                "n2": 16,
                "async_fraction": 0.8 if i == 0 else 0.2,
                "n_events": 32,
                "events_per_sec": 10.0,
                "has_hold": i in (0, 1, 3),
                "sync": 0.5,
                "alt": 0.2,
                "balance": 0.9,
                "scratch": 0.1,
                "split_reason": "fixed",
                "boundary_score": 0.0,
            }
            records.append(rec)
            titles[f"chart_{i}"] = {"title": f"Song {i}", "diftype": "DPA", "level": 12}

        def write_index(root: Path, hand_pattern: np.ndarray) -> Path:
            root.mkdir(parents=True, exist_ok=True)
            zeros_hold = np.zeros((len(records), 16), dtype=np.float32)
            zeros_sync = np.zeros((len(records), 8), dtype=np.float32)
            zeros_exp = np.zeros((len(records), 24), dtype=np.float32)
            zeros_coord = np.zeros((len(records), 2), dtype=np.float32)
            np.savez(
                root / "index.npz",
                hand_pattern=hand_pattern.astype(np.float32),
                dp_coord=zeros_coord,
                dp_hold=zeros_hold,
                dp_sync=zeros_sync,
                dp_explicit=zeros_exp,
            )
            (root / "meta.json").write_text(
                json.dumps(
                    {
                        "index_schema_version": INDEX_SCHEMA_VERSION,
                        "test_sealed": True,
                        "corpus_fingerprint": "synthetic_tier3_fp",
                        "records": records,
                    }
                ),
                encoding="utf-8",
            )
            return root

        # Queries 0/1/2 all prefer candidate 3 in A and candidate 4 in B.
        hand_a = np.array(
            [
                [1.0, 0.1, 0.0, 0.0],
                [1.0, 0.0, 0.1, 0.0],
                [1.0, 0.0, 0.0, 0.1],
                [2.0, 0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        hand_b = np.array(
            [
                [1.0, 0.1, 0.0, 0.0],
                [1.0, 0.0, 0.1, 0.0],
                [1.0, 0.0, 0.0, 0.1],
                [0.1, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx_a_root = write_index(root / "idx_a", hand_a)
            idx_b_root = write_index(root / "idx_b", hand_b)
            corpus = _MiniCorpus([_make_ev(f"chart_{i}", 1 + (i % 7)) for i in range(6)])
            idx_a = SearchIndex("event_fixed_split", "A", idx_a_root, "synthetic_tier3_fp")
            idx_b = SearchIndex("grid_fixed", "B", idx_b_root, "synthetic_tier3_fp")

            report = build_packet_from_indices(
                corpus,
                idx_a,
                idx_b,
                out_dir=root / "packet",
                system_a_name="event_fixed_split",
                system_b_name="grid_fixed",
                n_items=3,
                seed=42,
                min_events=16,
            )
            self.assertEqual(report["n_items"], 2)
            self.assertIsNotNone(report["shortfall_reason"])
            self.assertIn("unique-song", report["shortfall_reason"])
            self.assertEqual(report["sampling_stats"]["n_disagreed"], 3)
            blind_doc = json.loads((root / "packet" / BLIND_PACKET_FILENAME).read_text(encoding="utf-8"))
            key_doc = json.loads((root / "packet" / ANSWER_KEY_FILENAME).read_text(encoding="utf-8"))
            query_songs = [item["query_meta"]["song_group_id"] for item in key_doc["items"]]
            self.assertEqual(len(query_songs), len(set(query_songs)))
            self.assertEqual(set(query_songs), {"sg_q0", "sg_q1"})
            self.assertNotIn("event_fixed_split", json.dumps(blind_doc))
            self.assertNotIn("chart_", json.dumps(blind_doc))
            self.assertEqual(packet_fingerprint(blind_doc), blind_doc["packet_fingerprint"])


if __name__ == "__main__":
    unittest.main()
