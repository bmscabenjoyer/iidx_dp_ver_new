"""Offline synthetic unit tests for matched search evaluation (FIX-09C)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from iidx_dp.build_seg_index import build_segmented_search_index
from iidx_dp.corpus import RAW_DP_LANES, TAP, Corpus
from iidx_dp.dp_model import DPFusionModel
from iidx_dp.eval_dp_retrieval import _ranks as dp_ranks
from iidx_dp.eval_retrieval import _tempo_controlled_same_chart_metrics
from iidx_dp.eval_search import (
    evaluate_grid_on_index_passages,
    evaluate_matched_search,
    evaluate_search_index,
    is_high_async_record,
    pair_fixed_and_segmented_queries,
    torch_load_checkpoint,
)
from iidx_dp.hand_model import HandModel
from iidx_dp.model import DPChartEncoder, ModelConfig, model_config_to_dict
from iidx_dp.retrieval_metrics import best_positive_rank as shared_best_positive_rank
from iidx_dp.search_index import INDEX_SCHEMA_VERSION, SearchIndex
from iidx_dp.time_grid import PassageSpec
from tests.test_corpus import _make_row, _write_synthetic_corpus


def _unit_rows(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x64, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return (x64 / norms).astype(np.float32)


def _record(
    i: int,
    *,
    chart_id: str,
    song_group_id: str,
    start_ms: float,
    end_ms: float,
    split: str = "val",
    level: int = 12,
    bpm: float = 150.0,
    n_events: int = 30,
    has_hold: bool = False,
    n1: int = 15,
    n2: int = 15,
    async_fraction: float = 0.25,
    is_rest: bool = False,
    passage_mode: str = "segmented",
    chart_idx: int | None = None,
) -> dict:
    return {
        "id": int(i),
        "passage_mode": passage_mode,
        "split": split,
        "chart_idx": int(i if chart_idx is None else chart_idx),
        "chart_id": chart_id,
        "song_group_id": song_group_id,
        "title": f"Song {chart_id}",
        "diftype": "ANOTHER",
        "level": int(level),
        "start_beat": 0.0,
        "end_beat": 16.0,
        "start_bar": 0.0,
        "end_bar": 4.0,
        "n_bars": 4.0,
        "start_ms": float(start_ms),
        "end_ms": float(end_ms),
        "duration_ms": float(end_ms - start_ms),
        "start_event_idx": 0,
        "end_event_idx": int(n_events),
        "bpm": float(bpm),
        "eff_bpm": float(bpm),
        "log_bpm": float(math.log(bpm)),
        "n1": int(n1),
        "n2": int(n2),
        "async_fraction": float(async_fraction),
        "n_events": int(n_events),
        "events_per_sec": 7.5,
        "has_hold": bool(has_hold),
        "is_rest": bool(is_rest),
        "sync": 0.5,
        "alt": 0.2,
        "balance": 0.9,
        "scratch": 0.1,
        "split_reason": "start",
        "boundary_score": 0.0,
    }


def _write_index(
    root: Path,
    *,
    records: list[dict],
    arrays: dict[str, np.ndarray] | None = None,
    seed: int = 0,
) -> Path:
    n = len(records)
    if arrays is None:
        rng = np.random.default_rng(seed)
        arrays = {
            "hand_pattern": _unit_rows(rng.normal(size=(n, 5))),
            "dp_coord": _unit_rows(rng.normal(size=(n, 3))),
            "dp_hold": _unit_rows(rng.normal(size=(n, 16))),
            "dp_sync": _unit_rows(rng.normal(size=(n, 8))),
            "dp_explicit": _unit_rows(rng.normal(size=(n, 24))),
        }
    root.mkdir(parents=True, exist_ok=True)
    np.savez(root / "index.npz", **arrays)
    meta = {
        "index_schema_version": INDEX_SCHEMA_VERSION,
        "test_sealed": True,
        "corpus_fingerprint": "fp",
        "records": records,
    }
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def _synthetic_chart_rows(n_beats: int, phase: int = 0) -> list[tuple[float, dict[int, int]]]:
    rows: list[tuple[float, dict[int, int]]] = []
    n = int(round(n_beats / 0.5)) + 1
    for idx in range(n):
        beat = idx * 0.5
        cols: dict[int, int] = {}
        if (idx + phase) % 2 == 0:
            cols[1 + ((idx + phase) % 7)] = int(TAP)
        else:
            cols[8 + ((idx + phase) % 7)] = int(TAP)
        if idx % 8 == 0:
            if (idx + phase) % 2 == 0:
                cols[8 + ((idx + phase) % 7)] = int(TAP)
            else:
                cols[1 + ((idx + phase) % 7)] = int(TAP)
        rows.append((beat, cols))
    return rows


def _chart_tuple(
    chart_id: str,
    song_group_id: str,
    split: str,
    *,
    bpm: float,
    n_beats: int,
    phase: int,
):
    rows = _synthetic_chart_rows(n_beats, phase=phase)
    n = len(rows)
    lanes = np.zeros((n, RAW_DP_LANES), dtype=np.uint8)
    beats = np.zeros(n, dtype=np.float64)
    times = np.zeros(n, dtype=np.float64)
    for i, (beat, cols) in enumerate(rows):
        beats[i] = beat
        times[i] = beat * 60_000.0 / bpm
        for col, val in cols.items():
            lanes[i, col] = np.uint8(val)
    row = _make_row(chart_id, song_group_id, split, f"Song {chart_id}", n)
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


def _write_tiny_dp_checkpoint(path: Path, corpus_fingerprint: str) -> Path:
    h3_config = {
        "variant": "H3",
        "transformer_layers": 2,
        "dropout": 0.0,
        "fingerprint": corpus_fingerprint,
    }
    fusion = dict(d_model=24, n_layers=2, heads=2, dropout=0.0)
    config = dict(fusion, h3_config=h3_config, fingerprint=corpus_fingerprint)
    torch.manual_seed(11)
    hand = HandModel(timing=True, transformer_layers=2)
    model = DPFusionModel(hand, **fusion)
    torch.save({"config": config, "model": model.state_dict()}, path)
    return path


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


def _capture_rank_calls(fn):
    calls: list[tuple[list[int], list[int], float]] = []

    def wrapper(scores, positive, negative):
        rank = shared_best_positive_rank(scores, positive, negative)
        calls.append(
            (
                np.flatnonzero(positive).tolist(),
                np.flatnonzero(negative).tolist(),
                float(rank),
            )
        )
        return rank

    with patch("iidx_dp.eval_search.best_positive_rank", new=wrapper):
        result = fn()
    return result, calls


class TestEvalSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_high_async_requires_bilateral_support(self) -> None:
        self.assertFalse(is_high_async_record({}))
        self.assertFalse(is_high_async_record({"n1": 0, "n2": 8, "async_fraction": 1.0}))
        self.assertFalse(is_high_async_record({"n1": 8, "n2": 0, "async_fraction": 1.0}))
        self.assertFalse(is_high_async_record({"n1": 7, "n2": 8, "async_fraction": 0.9}))
        self.assertFalse(is_high_async_record({"n1": 8, "n2": 7, "async_fraction": 0.9}))
        self.assertFalse(is_high_async_record({"n1": 8, "n2": 8, "async_fraction": 0.3499}))
        self.assertTrue(is_high_async_record({"n1": 8, "n2": 8, "async_fraction": 0.35}))

    def test_unsafe_checkpoint_fails_closed_under_weights_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "unsafe_executed"

            class _UnsafePayload:
                def __reduce__(self):
                    return (os.mkdir, (str(marker),))

            ckpt = root / "unsafe.pt"
            torch.save(
                {
                    "corpus_fingerprint": "fp",
                    "model_config": {},
                    "model_state": {},
                    "payload": _UnsafePayload(),
                },
                ckpt,
            )
            with self.assertRaises(Exception):
                torch_load_checkpoint(ckpt, device="cpu")
            self.assertFalse(marker.exists())

    def test_anchor_matching_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixed_records = [
                _record(0, chart_id="cA", song_group_id="gA", start_ms=1500, end_ms=2500, passage_mode="fixed"),
                _record(1, chart_id="cA", song_group_id="gA", start_ms=0, end_ms=3500, passage_mode="fixed"),
                _record(2, chart_id="cA", song_group_id="gA", start_ms=9000, end_ms=13000, passage_mode="fixed"),
                _record(3, chart_id="cA", song_group_id="gA", start_ms=11000, end_ms=15000, passage_mode="fixed"),
                _record(4, chart_id="cA", song_group_id="gA", start_ms=21000, end_ms=23000, passage_mode="fixed"),
                _record(5, chart_id="cA", song_group_id="gA", start_ms=31000, end_ms=31500, n_events=5, passage_mode="fixed"),
                _record(6, chart_id="cA", song_group_id="gA", start_ms=41000, end_ms=43000, passage_mode="fixed"),
                _record(7, chart_id="cB", song_group_id="gB", start_ms=0, end_ms=1000, passage_mode="fixed"),
            ]
            seg_records = [
                _record(0, chart_id="cA", song_group_id="gA", start_ms=0, end_ms=4000),
                _record(1, chart_id="cA", song_group_id="gA", start_ms=10000, end_ms=14000),
                _record(
                    2,
                    chart_id="cA",
                    song_group_id="gA",
                    start_ms=20000,
                    end_ms=24000,
                    n_events=0,
                    is_rest=True,
                ),
                _record(3, chart_id="cA", song_group_id="gA", start_ms=30000, end_ms=34000),
                _record(4, chart_id="cA", song_group_id="gA", start_ms=40000, end_ms=44000, n_events=5),
                _record(5, chart_id="cB", song_group_id="gB", start_ms=0, end_ms=1000),
            ]
            fixed_index = SearchIndex(
                "fixed",
                "Fixed",
                _write_index(root / "fixed", records=fixed_records, seed=1),
                "fp",
            )
            seg_index = SearchIndex(
                "segmented",
                "Segmented",
                _write_index(root / "seg", records=seg_records, seed=2),
                "fp",
            )
            p_fixed, p_seg, stats = pair_fixed_and_segmented_queries(
                fixed_index,
                seg_index,
                bpm_log_tol=0.10,
                min_events=10,
                split="val",
                level=12,
            )
            self.assertEqual(p_fixed.tolist(), [0, 2])
            self.assertEqual(p_seg.tolist(), [0, 1])
            self.assertEqual(stats["n_matched_queries"], 2)
            self.assertEqual(stats["n_excluded_queries"], stats["n_native_queries"] - 2)
            self.assertEqual(stats["n_candidate_charts"], 2)

            p_fixed_2, p_seg_2, stats_2 = pair_fixed_and_segmented_queries(
                fixed_index,
                seg_index,
                bpm_log_tol=0.10,
                min_events=10,
                split="val",
                level=12,
            )
            np.testing.assert_array_equal(p_fixed, p_fixed_2)
            np.testing.assert_array_equal(p_seg, p_seg_2)
            self.assertEqual(stats, stats_2)

    def test_matched_systems_use_identical_candidate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_dir = _write_synthetic_corpus(
                root / "corpus",
                [
                    _chart_tuple("tr0", "gt", "train", bpm=150.0, n_beats=48, phase=0),
                    _chart_tuple("va0", "ga", "val", bpm=150.0, n_beats=48, phase=0),
                    _chart_tuple("va1", "gb", "val", bpm=150.0, n_beats=48, phase=2),
                ],
            )
            corpus = Corpus.open(corpus_dir, allow_test=False)
            dp_ckpt = _write_tiny_dp_checkpoint(root / "dp.pt", corpus.fingerprint)
            grid_ckpt = _write_tiny_grid_checkpoint(root / "grid.pt", corpus.fingerprint)

            fixed_dir = root / "fixed_index"
            seg_dir = root / "seg_index"
            build_segmented_search_index(
                corpus_dir,
                dp_ckpt,
                fixed_dir,
                splits=("train", "val"),
                levels=(12,),
                center_crops=2,
                passage_mode="fixed",
                stride_bars=2,
                log_every=100,
            )
            build_segmented_search_index(
                corpus_dir,
                dp_ckpt,
                seg_dir,
                splits=("train", "val"),
                levels=(12,),
                center_crops=2,
                passage_mode="segmented",
                stride_bars=2,
                log_every=100,
            )
            fixed_index = SearchIndex("fixed", "Fixed", fixed_dir, corpus.fingerprint)
            seg_index = SearchIndex("segmented", "Segmented", seg_dir, corpus.fingerprint)

            qids = np.asarray(
                [
                    i
                    for i, rec in enumerate(fixed_index.records)
                    if rec["split"] == "val" and int(rec["n_events"]) >= 16
                ],
                dtype=np.int64,
            )
            self.assertGreater(len(qids), 0)

            r24, calls_24 = _capture_rank_calls(
                lambda: evaluate_search_index(
                    fixed_index,
                    query_ids=qids,
                    axis_mode="combined",
                    min_events=16,
                    bpm_log_tol=0.10,
                )
            )
            r_split, calls_split = _capture_rank_calls(
                lambda: evaluate_search_index(
                    fixed_index,
                    query_ids=qids,
                    axis_mode="split",
                    min_events=16,
                    bpm_log_tol=0.10,
                )
            )
            r_grid, calls_grid = _capture_rank_calls(
                lambda: evaluate_grid_on_index_passages(
                    fixed_index,
                    corpus=corpus,
                    grid_checkpoint=grid_ckpt,
                    query_ids=qids,
                    min_events=16,
                    bpm_log_tol=0.10,
                    device="cpu",
                )
            )
            self.assertEqual(len(calls_24), len(calls_split))
            self.assertEqual(len(calls_24), len(calls_grid))
            self.assertGreater(len(calls_grid), 0)
            for c24, cs, cg in zip(calls_24, calls_split, calls_grid):
                self.assertEqual(c24[0], cs[0])
                self.assertEqual(c24[1], cs[1])
                self.assertEqual(c24[0], cg[0])
                self.assertEqual(c24[1], cg[1])

            for report in (r24, r_split, r_grid):
                json.loads(json.dumps(report, allow_nan=False))
                self.assertEqual(report["n_native_queries"], len(qids))
                self.assertEqual(report["n_matched_queries"], len(calls_24))
                self.assertEqual(
                    report["n_excluded_queries"],
                    report["n_native_queries"] - report["n_matched_queries"],
                )
                for subset in ("all", "hold", "no_hold", "async", "high_async"):
                    self.assertIn(subset, report["subsets"])
                    metrics = report["subsets"][subset]
                    self.assertIn("n_queries", metrics)
                    for key in ("recall@1", "recall@5", "mrr"):
                        self.assertIn(key, metrics)
                        self.assertTrue(
                            metrics[key] is None or math.isfinite(float(metrics[key]))
                        )

            matched = evaluate_matched_search(
                fixed_index,
                seg_index,
                corpus=corpus,
                grid_checkpoint=grid_ckpt,
                seed=42,
                device="cpu",
                split="val",
                level=12,
                bpm_log_tol=0.10,
                min_events=16,
            )
            json.loads(json.dumps(matched, allow_nan=False))
            for name in (
                "grid_fixed",
                "event_fixed_24",
                "event_fixed_split",
                "event_segmented_24",
                "event_segmented_split",
                "grid_segmented",
            ):
                self.assertIn(name, matched["systems"])
                system = matched["systems"][name]
                self.assertIn("subsets", system)
                for subset in ("all", "hold", "no_hold", "async", "high_async"):
                    self.assertIn(subset, system["subsets"])
            self.assertEqual(
                matched["systems"]["event_fixed_24"]["query_ids"],
                matched["systems"]["event_fixed_split"]["query_ids"],
            )
            self.assertEqual(
                matched["systems"]["event_fixed_24"]["query_ids"],
                matched["systems"]["grid_fixed"]["query_ids"],
            )
            self.assertEqual(
                matched["systems"]["event_fixed_split"]["query_ids"],
                [int(q) for q in qids.tolist()],
            )

            # Checkpoint fingerprint mismatches fail loudly with the exact message.
            bad = torch.load(grid_ckpt, map_location="cpu", weights_only=True)
            bad["corpus_fingerprint"] = "wrong"
            bad_path = root / "bad_grid.pt"
            torch.save(bad, bad_path)
            with self.assertRaisesRegex(
                ValueError, "^Grid checkpoint corpus_fingerprint mismatch$"
            ):
                evaluate_grid_on_index_passages(
                    fixed_index,
                    corpus=corpus,
                    grid_checkpoint=bad_path,
                    query_ids=qids,
                    min_events=16,
                    device="cpu",
                )

    def test_tie_rank_is_shared_across_grid_event_and_search(self) -> None:
        # Query 0 on chart A has one positive (row 1) and two negatives (rows 2, 3):
        # negative 2 scores strictly higher, negative 3 ties the best positive -> rank 2.5.
        q_vec = np.array([1.0, 0.0], dtype=np.float32)
        pos_vec = np.array([0.8, 0.6], dtype=np.float32)
        neg_high_vec = np.array([0.9, math.sqrt(1.0 - 0.9**2)], dtype=np.float32)
        vecs = np.stack([q_vec, pos_vec, neg_high_vec, pos_vec], axis=0).astype(np.float32)

        # 1) eval_search via SearchIndex split scoring.
        records = [
            _record(0, chart_id="A", song_group_id="sA", start_ms=0, end_ms=1000, n1=8, n2=8, async_fraction=0.35),
            _record(1, chart_id="A", song_group_id="sA", start_ms=1000, end_ms=2000),
            _record(2, chart_id="B", song_group_id="sB", start_ms=0, end_ms=1000),
            _record(3, chart_id="C", song_group_id="sC", start_ms=0, end_ms=1000),
        ]
        arrays = {
            "hand_pattern": vecs.copy(),
            "dp_coord": vecs.copy(),
            "dp_hold": np.zeros((4, 16), dtype=np.float32),
            "dp_sync": np.zeros((4, 8), dtype=np.float32),
            "dp_explicit": np.zeros((4, 24), dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as tmp:
            index = SearchIndex(
                "idx",
                "Idx",
                _write_index(Path(tmp) / "idx", records=records, arrays=arrays),
                "fp",
            )
            search_report, search_calls = _capture_rank_calls(
                lambda: evaluate_search_index(
                    index,
                    query_ids=np.array([0], dtype=np.int64),
                    axis_mode="split",
                    bpm_log_tol=0.10,
                    min_events=1,
                )
            )
            self.assertEqual(search_calls[0][2], 2.5)
            self.assertEqual(search_report["subsets"]["all"]["mrr"], 1.0 / 2.5)
            self.assertEqual(search_report["subsets"]["high_async"]["n_queries"], 1)
            self.assertEqual(search_report["subsets"]["high_async"]["mrr"], 1.0 / 2.5)
            json.loads(json.dumps(search_report, allow_nan=False))

        # 2) eval_dp_retrieval `_ranks` on the same four passages.
        meta = pd.DataFrame(
            {
                "chart": ["A", "A", "B", "C"],
                "song": ["sA", "sA", "sB", "sC"],
                "start": [0.0, 1000.0, 0.0, 0.0],
                "end": [1000.0, 2000.0, 1000.0, 1000.0],
                "bpm": [150.0, 150.0, 150.0, 150.0],
                "hold": [False, False, False, False],
                "async_2h": [True, False, False, False],
            }
        )
        dp_axes = {
            "hand_pattern": vecs.copy(),
            "dp_coord": vecs.copy(),
            "dp_explicit": vecs.copy(),
        }
        ranks = dp_ranks(meta, dp_axes)
        self.assertEqual(float(ranks[0, -1]), 2.5)

        # 3) eval_retrieval `_tempo_controlled_same_chart_metrics` on the same fixture.
        specs = [
            PassageSpec("A", 0, "iidx_dp", 0.0, 4.0, 0.0, 1000.0, 0, 4, 8),
            PassageSpec("A", 0, "iidx_dp", 4.0, 8.0, 1000.0, 2000.0, 4, 8, 8),
            PassageSpec("B", 1, "iidx_dp", 0.0, 4.0, 0.0, 1000.0, 0, 4, 8),
            PassageSpec("C", 2, "iidx_dp", 0.0, 4.0, 0.0, 1000.0, 0, 4, 8),
        ]
        import iidx_dp.eval_retrieval as eval_retrieval_module

        captured_ranks: list[float] = []

        def capture_wrapper(scores, positive, negative):
            rank = shared_best_positive_rank(scores, positive, negative)
            captured_ranks.append(float(rank))
            return rank

        with patch.object(
            eval_retrieval_module, "best_positive_rank", new=capture_wrapper
        ):
            _tempo_controlled_same_chart_metrics(
                specs,
                np.zeros(4, dtype=np.float64),
                {"local_cnn": vecs},
                {"local_cnn": 1.0},
            )
        self.assertEqual(captured_ranks[0], 2.5)
        self.assertIn(2.5, captured_ranks)


if __name__ == "__main__":
    unittest.main()
