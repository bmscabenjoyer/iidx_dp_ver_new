"""Offline synthetic unit tests for iidx_dp.tier3_ab and the Gate 3 packet builder."""

from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from iidx_dp.build_tier3_packet import (
    build_packet_from_indices,
    select_gate3_disagreements,
)
from iidx_dp.corpus import RAW_DP_LANES, TAP, ChartEvents, Corpus, time_at_beat
from iidx_dp.eval_search import build_grid_passage_scorer
from iidx_dp.model import DPChartEncoder, ModelConfig, model_config_to_dict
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
from tests.test_corpus import _make_row, _write_synthetic_corpus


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


def _write_tiny_grid_checkpoint(path: Path, corpus_fingerprint: str) -> Path:
    torch.manual_seed(13)
    cfg = ModelConfig(
        d_hand=16,
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        dropout=0.0,
    )
    model = DPChartEncoder(cfg)
    torch.save(
        {
            "corpus_fingerprint": corpus_fingerprint,
            "model_config": model_config_to_dict(cfg),
            "model_state": model.state_dict(),
        },
        path,
    )
    return path


def _grid_chart_tuple(
    chart_id: str,
    song_group_id: str,
    split: str,
    *,
    bpm: float,
    n_beats: int,
    phase: int,
):
    rows: list[tuple[float, dict[int, int]]] = []
    n = int(round(n_beats / 0.5)) + 1
    for idx in range(n):
        beat = idx * 0.5
        cols: dict[int, int] = {}
        if (idx + phase) % 2 == 0:
            cols[1 + ((idx + phase) % 7)] = int(TAP)
        else:
            cols[8 + ((idx + phase) % 7)] = int(TAP)
        rows.append((beat, cols))
    lanes = np.zeros((len(rows), RAW_DP_LANES), dtype=np.uint8)
    beats = np.zeros(len(rows), dtype=np.float64)
    times = np.zeros(len(rows), dtype=np.float64)
    for i, (beat, cols) in enumerate(rows):
        beats[i] = beat
        times[i] = beat * 60_000.0 / bpm
        for col, val in cols.items():
            lanes[i, col] = np.uint8(val)
    row = _make_row(chart_id, song_group_id, split, f"Song {chart_id}", len(rows))
    row.update(
        total_ms=float(times[-1]),
        duration_ms=float(times[-1]),
        bpm_min=float(bpm),
        bpm_max=float(bpm),
    )
    return (
        row,
        lanes,
        times,
        beats,
        np.array([0.0], dtype=np.float64),
        np.array([bpm], dtype=np.float64),
    )


def _index_record(
    i: int,
    *,
    chart_id: str,
    song_group_id: str,
    chart_idx: int,
    bpm: float = 150.0,
    start_ms: float = 0.0,
    end_ms: float = 3200.0,
    n_events: int = 32,
    split: str = "val",
    has_hold: bool = False,
) -> dict:
    return {
        "id": int(i),
        "passage_mode": "fixed",
        "split": split,
        "chart_idx": int(chart_idx),
        "chart_id": chart_id,
        "song_group_id": song_group_id,
        "title": f"Song {chart_id}",
        "diftype": "DPA",
        "level": 12,
        "start_beat": 0.0,
        "end_beat": 8.0,
        "start_bar": 0.0,
        "end_bar": 2.0,
        "n_bars": 2.0,
        "start_ms": float(start_ms),
        "end_ms": float(end_ms),
        "duration_ms": float(end_ms - start_ms),
        "start_event_idx": 0,
        "end_event_idx": int(n_events),
        "bpm": float(bpm),
        "eff_bpm": float(bpm),
        "log_bpm": float(math.log(bpm)),
        "n1": int(n_events // 2),
        "n2": int(n_events - n_events // 2),
        "async_fraction": 0.25,
        "n_events": int(n_events),
        "events_per_sec": 7.5,
        "has_hold": bool(has_hold),
        "sync": 0.5,
        "alt": 0.2,
        "balance": 0.9,
        "scratch": 0.1,
        "split_reason": "fixed",
        "boundary_score": 0.0,
    }


def _write_index(
    root: Path,
    *,
    records: list[dict],
    hand_pattern: np.ndarray,
    corpus_fingerprint: str,
) -> Path:
    n = len(records)
    root.mkdir(parents=True, exist_ok=True)
    np.savez(
        root / "index.npz",
        hand_pattern=np.asarray(hand_pattern, dtype=np.float32),
        dp_coord=np.zeros((n, 3), dtype=np.float32),
        dp_hold=np.zeros((n, 16), dtype=np.float32),
        dp_sync=np.zeros((n, 8), dtype=np.float32),
        dp_explicit=np.zeros((n, 24), dtype=np.float32),
    )
    (root / "meta.json").write_text(
        json.dumps(
            {
                "index_schema_version": INDEX_SCHEMA_VERSION,
                "test_sealed": True,
                "corpus_fingerprint": corpus_fingerprint,
                "records": records,
            }
        ),
        encoding="utf-8",
    )
    return root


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
            idx_b = SearchIndex("event_fixed_other", "B", idx_b_root, "synthetic_tier3_fp")

            report = build_packet_from_indices(
                corpus,
                idx_a,
                idx_b,
                out_dir=root / "packet",
                system_a_name="event_fixed_split",
                system_b_name="event_fixed_other",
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

    def test_event_fixed_vs_grid_fixed_uses_real_checkpoint_scorer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            charts = [
                _grid_chart_tuple("tr0", "gt", "train", bpm=150.0, n_beats=16, phase=0)
            ]
            for i, phase in enumerate((0, 2, 4, 6, 8)):
                charts.append(
                    _grid_chart_tuple(
                        f"va{i}",
                        f"sg{i}",
                        "val",
                        bpm=150.0,
                        n_beats=16,
                        phase=phase,
                    )
                )
            corpus_dir = _write_synthetic_corpus(root / "corpus", charts)
            corpus = Corpus.open(corpus_dir, allow_test=False)
            grid_ckpt = _write_tiny_grid_checkpoint(
                root / "tiny_grid.pt", corpus.fingerprint
            )

            records = [
                _index_record(
                    i,
                    chart_id=f"va{i}",
                    song_group_id=f"sg{i}",
                    chart_idx=i + 1,
                    end_ms=6400.0,
                    n_events=33,
                )
                for i in range(5)
            ]
            dummy_hand = np.eye(5, 4, dtype=np.float32)
            idx_root = _write_index(
                root / "event_fixed_split",
                records=records,
                hand_pattern=dummy_hand,
                corpus_fingerprint=corpus.fingerprint,
            )
            idx = SearchIndex(
                "event_fixed_split", "Fixed", idx_root, corpus.fingerprint
            )
            scorer = build_grid_passage_scorer(
                idx, corpus=corpus, grid_checkpoint=grid_ckpt, device="cpu"
            )
            grid_scores, _ = scorer.score_query(0, axis_mode="split")
            grid_top1 = int(np.argmax(grid_scores[1:5]) + 1)
            event_target = 2 if grid_top1 != 2 else 3

            hand = np.zeros((5, 4), dtype=np.float32)
            hand[0] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            hand[event_target] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            for i in range(1, 5):
                if i != event_target:
                    hand[i] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            _write_index(
                idx_root,
                records=records,
                hand_pattern=hand,
                corpus_fingerprint=corpus.fingerprint,
            )
            event_idx = SearchIndex(
                "event_fixed_split", "Fixed", idx_root, corpus.fingerprint
            )

            with self.assertRaisesRegex(
                ValueError, r"grid_fixed comparison requires --grid-checkpoint"
            ):
                build_packet_from_indices(
                    corpus,
                    event_idx,
                    event_idx,
                    out_dir=root / "missing_grid",
                    system_a_name="event_fixed_split",
                    system_b_name="grid_fixed",
                    n_items=1,
                    min_events=1,
                )

            report = build_packet_from_indices(
                corpus,
                event_idx,
                event_idx,
                out_dir=root / "packet",
                system_a_name="event_fixed_split",
                system_b_name="grid_fixed",
                grid_checkpoint=grid_ckpt,
                device="cpu",
                n_items=1,
                seed=7,
                min_events=1,
            )
            self.assertEqual(report["n_items"], 1)
            blind_doc = json.loads(
                (root / "packet" / BLIND_PACKET_FILENAME).read_text(encoding="utf-8")
            )
            key_doc = json.loads(
                (root / "packet" / ANSWER_KEY_FILENAME).read_text(encoding="utf-8")
            )
            self.assertEqual(blind_doc["schema_version"], PACKET_SCHEMA_VERSION)
            self.assertEqual(packet_fingerprint(blind_doc), blind_doc["packet_fingerprint"])
            self.assertEqual(assignment_commitment(key_doc), key_doc["assignment_commitment"])
            self.assertEqual(len(blind_doc["items"]), 1)
            self.assertEqual(len(key_doc["items"]), 1)
            self.assertEqual(
                {key_doc["system_a"], key_doc["system_b"]},
                {"event_fixed_split", "grid_fixed"},
            )
            self.assertEqual(
                key_doc["metadata"]["grid_checkpoint"], str(grid_ckpt)
            )
            self.assertNotIn("grid_fixed", json.dumps(blind_doc))

    def test_unmatched_cross_index_scores_are_null_not_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = _MiniCorpus(
                [_make_ev("chart_q", 1), _make_ev("chart_a", 3), _make_ev("chart_b", 5)]
            )
            fp = corpus.fingerprint
            query_rec = _index_record(
                0, chart_id="chart_q", song_group_id="sg_q", chart_idx=0
            )
            cand_a_rec = _index_record(
                1, chart_id="chart_a", song_group_id="sg_a", chart_idx=1
            )
            cand_b_rec = _index_record(
                0, chart_id="chart_q", song_group_id="sg_q", chart_idx=0
            )
            cand_b_only_rec = _index_record(
                1, chart_id="chart_b", song_group_id="sg_b", chart_idx=2
            )
            same_vecs = np.array(
                [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32
            )
            idx_a = SearchIndex(
                "event_fixed_split",
                "A",
                _write_index(
                    root / "idx_a",
                    records=[query_rec, cand_a_rec],
                    hand_pattern=same_vecs,
                    corpus_fingerprint=fp,
                ),
                fp,
            )
            idx_b = SearchIndex(
                "event_fixed_other",
                "B",
                _write_index(
                    root / "idx_b",
                    records=[cand_b_rec, cand_b_only_rec],
                    hand_pattern=same_vecs,
                    corpus_fingerprint=fp,
                ),
                fp,
            )
            report = build_packet_from_indices(
                corpus,
                idx_a,
                idx_b,
                out_dir=root / "packet",
                system_a_name="event_fixed_split",
                system_b_name="event_fixed_other",
                n_items=1,
                min_events=16,
            )
            self.assertEqual(report["n_items"], 1)
            key_doc = json.loads(
                (root / "packet" / ANSWER_KEY_FILENAME).read_text(encoding="utf-8")
            )
            scores = key_doc["items"][0]["scores"]
            self.assertIsNone(scores["sim_a_on_b"])
            self.assertIsNone(scores["sim_b_on_a"])
            self.assertIsNotNone(scores["sim_a_on_a"])
            self.assertIsNotNone(scores["sim_b_on_b"])

    def test_zero_tempo_tolerance_filters_and_negative_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fp = "synthetic_tier3_fp"
            recs_a = [
                _index_record(0, chart_id="chart_q", song_group_id="sg_q", chart_idx=0, bpm=150.0),
                _index_record(1, chart_id="chart_ae", song_group_id="sg_ae", chart_idx=1, bpm=150.0),
                _index_record(2, chart_id="chart_ba", song_group_id="sg_ba", chart_idx=2, bpm=160.0),
            ]
            recs_b = [
                _index_record(0, chart_id="chart_q", song_group_id="sg_q", chart_idx=0, bpm=150.0),
                _index_record(1, chart_id="chart_be", song_group_id="sg_be", chart_idx=1, bpm=150.0),
                _index_record(2, chart_id="chart_bb", song_group_id="sg_bb", chart_idx=2, bpm=160.0),
            ]
            hand = np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.5, math.sqrt(0.75), 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )
            idx_a = SearchIndex(
                "event_fixed_split",
                "A",
                _write_index(
                    root / "idx_a",
                    records=recs_a,
                    hand_pattern=hand,
                    corpus_fingerprint=fp,
                ),
                fp,
            )
            idx_b = SearchIndex(
                "event_fixed_other",
                "B",
                _write_index(
                    root / "idx_b",
                    records=recs_b,
                    hand_pattern=hand,
                    corpus_fingerprint=fp,
                ),
                fp,
            )

            selected, stats = select_gate3_disagreements(
                idx_a,
                idx_b,
                n_items=1,
                seed=42,
                bpm_log_tol=0.0,
                min_events=16,
            )
            self.assertEqual(stats["n_disagreed"], 1)
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0].cand_a["chart_id"], "chart_ae")
            self.assertEqual(selected[0].cand_b["chart_id"], "chart_be")
            self.assertAlmostEqual(selected[0].cand_a["log_bpm"], math.log(150.0))
            self.assertAlmostEqual(selected[0].cand_b["log_bpm"], math.log(150.0))

            for bad_tol in (-0.01, math.nan, math.inf):
                with self.assertRaisesRegex(
                    ValueError, "bpm_log_tol must be finite and >= 0"
                ):
                    select_gate3_disagreements(
                        idx_a,
                        idx_b,
                        n_items=1,
                        bpm_log_tol=bad_tol,
                        min_events=16,
                    )


if __name__ == "__main__":
    unittest.main()
