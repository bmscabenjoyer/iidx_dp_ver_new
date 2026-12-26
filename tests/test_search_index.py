"""Offline synthetic unit tests for FIX-09B Part 2 search index and v2 builder."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from tempfile import TemporaryDirectory

import numpy as np
import torch

from iidx_dp.build_seg_index import (
    INDEX_AXES,
    build_segmented_search_index,
    compute_async_stats,
)
from iidx_dp.corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    Corpus,
    SealedSplitError,
)
from iidx_dp.dp_model import DPFusionModel
from iidx_dp.hand_model import HandModel
from iidx_dp.readout_cache import dp_calibrator_key, sha256_file
from iidx_dp.search_index import (
    AXES_4,
    AXES_COMBINED,
    DEFAULT_4AXIS_WEIGHTS,
    DEFAULT_COMBINED_WEIGHTS,
    INDEX_SCHEMA_VERSION,
    SearchIndex,
)
from iidx_dp.time_grid import extract_bar_passages
from tests.test_corpus import _make_row, _write_synthetic_corpus


def _record(
    i: int,
    *,
    split: str = "train",
    chart_idx: int = 0,
    song_group_id: str | None = None,
    bpm: float = 150.0,
    n_events: int = 30,
    has_hold: bool = False,
) -> dict:
    group = song_group_id if song_group_id is not None else f"g{i}"
    return {
        "id": int(i),
        "passage_mode": "segmented",
        "split": split,
        "chart_idx": int(chart_idx),
        "chart_id": f"c{i}",
        "song_group_id": group,
        "title": f"Song {i}",
        "diftype": "ANOTHER",
        "level": 12,
        "start_beat": 0.0,
        "end_beat": 16.0,
        "start_bar": 0.0,
        "end_bar": 4.0,
        "n_bars": 4.0,
        "start_ms": 0.0,
        "end_ms": 4000.0,
        "duration_ms": 4000.0,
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
        "split_reason": "start",
        "boundary_score": 0.0,
    }


def _unit_rows(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x64, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return (x64 / norms).astype(np.float32)


def _make_index_arrays(seed: int, n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "hand_pattern": _unit_rows(rng.normal(size=(n, 5))),
        "dp_coord": _unit_rows(rng.normal(size=(n, 3))),
        "dp_hold": _unit_rows(rng.normal(size=(n, 16))),
        "dp_sync": _unit_rows(rng.normal(size=(n, 8))),
        "dp_explicit": _unit_rows(rng.normal(size=(n, 24))),
    }


def _write_index(
    root: Path,
    *,
    records: list[dict],
    arrays: dict[str, np.ndarray],
    meta_extra: dict | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    np.savez(root / "index.npz", **arrays)
    meta = {
        "index_schema_version": INDEX_SCHEMA_VERSION,
        "test_sealed": True,
        "corpus_fingerprint": "fp",
        "records": records,
    }
    if meta_extra:
        meta.update(meta_extra)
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
            # One synchronous opposite-hand row per 4 beats; remaining rows stay async.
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


def _write_tiny_checkpoint(path: Path, corpus_fingerprint: str) -> Path:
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


class TestSearchIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_calibrator_key_uses_checkpoint_content(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a.pt"
            b = root / "b.pt"
            a.write_bytes(b"checkpoint-bytes")
            b.write_bytes(b"checkpoint-bytes")
            common = dict(
                corpus_fingerprint="f" * 64,
                coord_layer="final",
                center_crops=512,
                seed=20261226,
            )
            key_a = dp_calibrator_key(checkpoint_sha256=sha256_file(a), **common)
            key_b = dp_calibrator_key(checkpoint_sha256=sha256_file(b), **common)
            self.assertEqual(key_a, key_b)

            a.write_bytes(b"different-checkpoint-bytes")
            key_changed = dp_calibrator_key(checkpoint_sha256=sha256_file(a), **common)
            self.assertNotEqual(key_a, key_changed)

    def test_split_and_combined_scores_match_manual_cosines(self) -> None:
        arrays = _make_index_arrays(seed=3, n=4)
        records = [_record(i, split="train" if i % 2 == 0 else "val") for i in range(4)]
        with TemporaryDirectory() as tmp:
            root = _write_index(Path(tmp) / "idx", records=records, arrays=arrays)
            idx = SearchIndex("idx", "Index", root, "fp")

            split_scores, split_axes = idx.score_query(1, axis_mode="split")
            self.assertEqual(tuple(split_axes), AXES_4)
            manual: dict[str, np.ndarray] = {}
            for axis in AXES_4:
                mat = arrays[axis].astype(np.float64)
                manual[axis] = mat @ mat[1]
            expected_split = sum(
                float(DEFAULT_4AXIS_WEIGHTS[a]) * manual[a] for a in AXES_4
            ) / sum(DEFAULT_4AXIS_WEIGHTS.values())
            np.testing.assert_allclose(split_scores, expected_split, atol=1e-6, rtol=0)
            for axis in AXES_4:
                np.testing.assert_allclose(
                    split_axes[axis], manual[axis].astype(np.float32), atol=1e-6, rtol=0
                )

            combined_scores, combined_axes = idx.score_query(1, axis_mode="combined")
            self.assertEqual(tuple(combined_axes), AXES_COMBINED)
            manual_combined: dict[str, np.ndarray] = {}
            for axis in AXES_COMBINED:
                mat = arrays[axis].astype(np.float64)
                manual_combined[axis] = mat @ mat[1]
            expected_combined = sum(
                float(DEFAULT_COMBINED_WEIGHTS[a]) * manual_combined[a]
                for a in AXES_COMBINED
            ) / sum(DEFAULT_COMBINED_WEIGHTS.values())
            np.testing.assert_allclose(
                combined_scores, expected_combined, atol=1e-6, rtol=0
            )
            for axis in AXES_COMBINED:
                np.testing.assert_allclose(
                    combined_axes[axis],
                    manual_combined[axis].astype(np.float32),
                    atol=1e-6,
                    rtol=0,
                )

    def test_search_and_evaluator_share_unrounded_scores(self) -> None:
        def vec(cos: float) -> np.ndarray:
            c = np.float32(cos)
            return np.array([c, np.float32(math.sqrt(max(0.0, 1.0 - float(c) ** 2)))], dtype=np.float32)

        hand = np.zeros((4, 2), dtype=np.float32)
        hand[0] = np.array([1.0, 0.0], dtype=np.float32)
        hand[1] = vec(0.49998)  # lower exact score, smaller id, same rounded score
        hand[2] = vec(0.50002)  # higher exact score, larger id, same rounded score
        hand[3] = hand[2].copy()  # exact tie with id 2
        arrays = {
            "hand_pattern": hand,
            "dp_coord": np.zeros((4, 2), dtype=np.float32),
            "dp_hold": np.zeros((4, 16), dtype=np.float32),
            "dp_sync": np.zeros((4, 8), dtype=np.float32),
            "dp_explicit": np.zeros((4, 24), dtype=np.float32),
        }
        records = [_record(i) for i in range(4)]
        with TemporaryDirectory() as tmp:
            root = _write_index(Path(tmp) / "idx", records=records, arrays=arrays)
            idx = SearchIndex("idx", "Index", root, "fp")
            scores, _ = idx.score_query(0, weights={"hand_pattern": 1.0})
            self.assertGreater(float(scores[2]), float(scores[1]))
            self.assertEqual(
                round(float(scores[1]), 4), round(float(scores[2]), 4)
            )
            self.assertEqual(float(scores[2]), float(scores[3]))

            _, hits = idx.search(
                0,
                weights={"hand_pattern": 1.0},
                k=10,
                bpm_tol=0.0,
                exclude_same_song=True,
                min_events=1,
            )
            self.assertEqual([h["id"] for h in hits], [2, 3, 1])
            self.assertTrue(all(h["score"] == 0.5 for h in hits))

    def test_zero_query_axis_is_renormalized(self) -> None:
        arrays = _make_index_arrays(seed=7, n=3)
        arrays["hand_pattern"][0] = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        arrays["dp_coord"][0] = 0.0
        arrays["dp_hold"][0] = np.eye(16, dtype=np.float32)[0]
        arrays["dp_sync"][0] = np.eye(8, dtype=np.float32)[0]
        arrays["dp_explicit"][0] = np.eye(24, dtype=np.float32)[0]
        records = [_record(i) for i in range(3)]
        with TemporaryDirectory() as tmp:
            root = _write_index(Path(tmp) / "idx", records=records, arrays=arrays)
            idx = SearchIndex("idx", "Index", root, "fp")

            scores, axes = idx.score_query(0, axis_mode="split")
            self.assertTrue(np.array_equal(axes["dp_coord"], np.zeros(3, dtype=np.float32)))
            active = ("hand_pattern", "dp_hold", "dp_sync")
            active_w = {a: DEFAULT_4AXIS_WEIGHTS[a] for a in active}
            total_w = sum(active_w.values())
            manual = np.zeros(3, dtype=np.float64)
            for axis, w in active_w.items():
                mat = arrays[axis].astype(np.float64)
                manual += (w / total_w) * (mat @ mat[0])
            np.testing.assert_allclose(scores, manual, atol=1e-6, rtol=0)

            # All-zero query axes and weight only on zero query axes both fail loudly.
            arrays["hand_pattern"][2] = 0.0
            arrays["dp_coord"][2] = 0.0
            arrays["dp_hold"][2] = 0.0
            arrays["dp_sync"][2] = 0.0
            arrays["dp_explicit"][2] = 0.0
            _write_index(Path(tmp) / "idx", records=records, arrays=arrays)
            idx = SearchIndex("idx", "Index", root, "fp")
            with self.assertRaisesRegex(ValueError, "Query has no active search axes"):
                idx.score_query(2, axis_mode="split")
            with self.assertRaisesRegex(ValueError, "Query has no active search axes"):
                idx.score_query(0, weights={"dp_coord": 1.0}, axis_mode="split")

            with self.assertRaises(ValueError):
                idx.score_query(0, weights={"dp_hold": -1.0}, axis_mode="split")
            with self.assertRaises(ValueError):
                idx.score_query(0, weights={"dp_explicit": 1.0}, axis_mode="split")
            with self.assertRaises(ValueError):
                idx.score_query(0, weights={"hand_pattern": 0.0}, axis_mode="split")
            with self.assertRaises(ValueError):
                idx.score_query(0, axis_mode="invalid")

    def test_search_index_imports_without_torch(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        code = (
            "import sys\n"
            "import iidx_dp.search_index\n"
            "import iidx_dp.readout_cache\n"
            "assert 'torch' not in sys.modules, 'torch was imported'\n"
            "print('ok')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(proc.stdout.strip(), "ok")

    def test_fixed_passage_mode_honors_min_events(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sparse_beats = np.concatenate(
                [np.arange(0.0, 4.5, 0.5, dtype=np.float64), np.array([16.0])]
            )
            sparse_lanes = np.zeros((len(sparse_beats), RAW_DP_LANES), dtype=np.uint8)
            for i in range(len(sparse_beats)):
                sparse_lanes[i, 1 + (i % 7)] = int(TAP)
            sparse_times = sparse_beats * 60_000.0 / 150.0
            sparse_meta = _make_row(
                "sparse", "gs", "val", "Sparse", len(sparse_beats)
            )
            sparse_meta.update(
                total_ms=float(sparse_times[-1]),
                duration_ms=float(sparse_times[-1]),
                bpm_min=150.0,
                bpm_max=150.0,
            )
            corpus_dir = _write_synthetic_corpus(
                root / "corpus",
                [
                    _chart_tuple("tr0", "gt", "train", bpm=150.0, n_beats=32, phase=0),
                    (
                        sparse_meta,
                        sparse_lanes,
                        sparse_times,
                        sparse_beats,
                        np.array([0.0], dtype=np.float64),
                        np.array([150.0], dtype=np.float64),
                    ),
                ],
            )
            corpus = Corpus.open(corpus_dir, allow_test=False)
            ckpt = _write_tiny_checkpoint(root / "tiny.pt", corpus.fingerprint)

            counts: dict[int, list[int]] = {}
            for min_events in (1, 5):
                out_dir = root / f"fixed_min{min_events}"
                build_segmented_search_index(
                    corpus_dir,
                    ckpt,
                    out_dir,
                    splits=("train", "val"),
                    levels=(12,),
                    center_crops=2,
                    passage_mode="fixed",
                    stride_bars=2,
                    min_events=min_events,
                    log_every=100,
                )
                meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
                sparse_events = [
                    int(rec["n_events"])
                    for rec in meta["records"]
                    if rec["chart_id"] == "sparse"
                ]
                counts[min_events] = sparse_events
                self.assertTrue(sparse_events)
                for n_events in sparse_events:
                    self.assertGreaterEqual(n_events, min_events)

            self.assertGreater(sum(counts[1]), sum(counts[5]))
            self.assertTrue(any(n < 5 for n in counts[1]))
            self.assertFalse(any(n < 5 for n in counts[5]))

    def test_build_fixed_and_segmented_index_v2_roundtrip(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_dir = _write_synthetic_corpus(
                root / "corpus",
                [
                    _chart_tuple("tr0", "g0", "train", bpm=150.0, n_beats=32, phase=0),
                    _chart_tuple("va0", "g1", "val", bpm=160.0, n_beats=32, phase=2),
                ],
            )
            corpus = Corpus.open(corpus_dir, allow_test=False)
            ckpt = _write_tiny_checkpoint(root / "tiny.pt", corpus.fingerprint)
            ckpt_sha = sha256_file(ckpt)

            for mode in ("fixed", "segmented"):
                out_dir = root / f"out_{mode}"
                summary = build_segmented_search_index(
                    corpus_dir,
                    ckpt,
                    out_dir,
                    splits=("train", "val"),
                    levels=(12,),
                    center_crops=2,
                    passage_mode=mode,
                    stride_bars=2,
                    log_every=100,
                )
                self.assertEqual(summary["passage_mode"], mode)
                meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
                for key in (
                    "index_schema_version",
                    "corpus_fingerprint",
                    "checkpoint_sha256",
                    "calibrator_sha256",
                    "calibrator_key",
                    "passage_mode",
                    "stride_bars",
                    "index_sha256",
                    "boundary_policy_version",
                ):
                    self.assertIn(key, meta)
                self.assertEqual(meta["index_schema_version"], 2)
                self.assertEqual(meta["boundary_policy_version"], 2)
                self.assertEqual(meta["passage_mode"], mode)
                self.assertEqual(meta["stride_bars"], 2)
                self.assertEqual(meta["corpus_fingerprint"], corpus.fingerprint)
                self.assertEqual(meta["checkpoint_sha256"], ckpt_sha)
                self.assertEqual(meta["index_sha256"], sha256_file(out_dir / "index.npz"))
                self.assertEqual(
                    meta["calibrator_sha256"],
                    sha256_file(Path(meta["calibrator_path"])),
                )
                self.assertEqual(
                    meta["calibrator_key"],
                    dp_calibrator_key(
                        checkpoint_sha256=ckpt_sha,
                        corpus_fingerprint=corpus.fingerprint,
                        coord_layer="final",
                        center_crops=2,
                        seed=20261226,
                    ),
                )

                with np.load(out_dir / "index.npz", allow_pickle=False) as z:
                    self.assertEqual(set(z.files), set(INDEX_AXES))
                    for axis in INDEX_AXES:
                        self.assertEqual(z[axis].dtype, np.float32)
                        self.assertEqual(z[axis].shape[0], len(meta["records"]))
                    self.assertEqual(z["dp_hold"].shape[1], 16)
                    self.assertEqual(z["dp_sync"].shape[1], 8)
                    self.assertEqual(z["dp_explicit"].shape[1], 24)

                self.assertGreater(len(meta["records"]), 0)
                for i, rec in enumerate(meta["records"]):
                    self.assertEqual(rec["id"], i)
                    self.assertEqual(rec["passage_mode"], mode)
                    self.assertIn("start_event_idx", rec)
                    self.assertIn("end_event_idx", rec)
                    ev = corpus.events(int(rec["chart_idx"]))
                    frac, n1, n2 = compute_async_stats(
                        ev, int(rec["start_event_idx"]), int(rec["end_event_idx"])
                    )
                    self.assertAlmostEqual(rec["async_fraction"], frac, places=12)
                    self.assertEqual(rec["n1"], n1)
                    self.assertEqual(rec["n2"], n2)
                    self.assertGreaterEqual(rec["async_fraction"], 0.0)
                    self.assertLessEqual(rec["async_fraction"], 1.0)
                    self.assertAlmostEqual(
                        rec["eff_bpm"], rec["eff_bpm"], places=12
                    )

                if mode == "fixed":
                    for rec in meta["records"]:
                        ev = corpus.events(int(rec["chart_idx"]))
                        specs = extract_bar_passages(
                            ev, bars=4, stride_bars=2, min_events=8
                        )
                        self.assertTrue(
                            any(
                                int(rec["start_event_idx"]) == int(s.start_event_idx)
                                and int(rec["end_event_idx"]) == int(s.end_event_idx)
                                for s in specs
                            )
                        )

                idx = SearchIndex(mode, mode, out_dir, corpus.fingerprint)
                split_scores, split_axes = idx.score_query(0, axis_mode="split")
                self.assertEqual(tuple(split_axes), AXES_4)
                self.assertEqual(split_scores.dtype, np.float32)
                combined_scores, combined_axes = idx.score_query(0, axis_mode="combined")
                self.assertEqual(tuple(combined_axes), AXES_COMBINED)
                self.assertEqual(combined_scores.dtype, np.float32)
                _, hits = idx.search(0, k=3, axis_mode="split")
                self.assertLessEqual(len(hits), 3)

                with self.assertRaises(ValueError):
                    SearchIndex(mode, mode, out_dir, "wrong-fingerprint")

                sealed_dir = root / f"sealed_{mode}"
                sealed_dir.mkdir()
                shutil.copyfile(out_dir / "index.npz", sealed_dir / "index.npz")
                sealed_meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
                sealed_meta["records"][0]["split"] = "test"
                (sealed_dir / "meta.json").write_text(
                    json.dumps(sealed_meta), encoding="utf-8"
                )
                with self.assertRaises(SealedSplitError):
                    SearchIndex(mode, mode, sealed_dir, corpus.fingerprint)

                bad_id_dir = root / f"bad_id_{mode}"
                bad_id_dir.mkdir()
                shutil.copyfile(out_dir / "index.npz", bad_id_dir / "index.npz")
                bad_meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
                bad_meta["records"][0]["id"] = 999
                (bad_id_dir / "meta.json").write_text(
                    json.dumps(bad_meta), encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "Record id sequence mismatch"):
                    SearchIndex(mode, mode, bad_id_dir, corpus.fingerprint)


if __name__ == "__main__":
    unittest.main()
