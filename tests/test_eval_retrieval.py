"""Offline synthetic unit tests for iidx_dp.eval_retrieval."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from iidx_dp.eval_retrieval import (
    _select_stratified_row_positions,
    _tempo_controlled_same_chart_metrics,
    build_synthetic_triplets,
    encode_explicit_axes,
    evaluate_tier1_synthetic,
    evaluate_tier2_val_proxy,
    fit_explicit_scalers_from_corpus,
    iter_split_passage_batches,
    weighted_cosine_matrix,
)
from iidx_dp.retrieval_metrics import best_positive_rank
from iidx_dp.time_grid import PassageSpec, TimeGridSample


class TestEvalRetrieval(unittest.TestCase):
    def test_tier1_synthetic_explicit_baseline_passes_probes(self) -> None:
        triplets = build_synthetic_triplets()
        self.assertGreaterEqual(len(triplets), 14)

        report = evaluate_tier1_synthetic(encode_explicit_axes)
        self.assertIn("one_hand", report)
        self.assertIn("two_hand", report)
        # Explicit descriptors should pass the clear synthetic distinctions at high accuracy.
        self.assertGreaterEqual(report["one_hand"]["explicit"]["accuracy"], 0.85)
        self.assertGreaterEqual(report["two_hand"]["explicit"]["accuracy"], 0.95)
        # Mirror symmetry probe must score ~1.0 positive cosine.
        mirror_probe = report["two_hand"]["explicit"]["probes"]["2h_mirror_1p2p_exact"]
        self.assertAlmostEqual(float(mirror_probe["sim_pos"]), 1.0, places=5)

    def test_weighted_cosine_multi_axis_and_tier2_source_separation(self) -> None:
        triplets = build_synthetic_triplets()
        # Construct tiny synthetic val set with 2 sources and 2 non-overlapping passages per chart.
        samples: list[TimeGridSample] = []
        specs: list[PassageSpec] = []
        for src_i, src in enumerate(("iidx_dp", "bms_delta")):
            for chart_i, t in enumerate(triplets[:3]):
                cid = f"{src}_c{chart_i}"
                for p_i, s in enumerate((t.anchor, t.positive)):
                    samples.append(s)
                    specs.append(
                        PassageSpec(
                            chart_id=cid,
                            chart_idx=src_i * 10 + chart_i,
                            source=src,
                            start_beat=float(p_i * 16),
                            end_beat=float((p_i + 1) * 16),
                            start_ms=0.0,
                            end_ms=s.end_ms,
                            start_event_idx=0,
                            end_event_idx=16,
                            n_active_events=16,
                        )
                    )

        def fake_multi_axis(xs: list[TimeGridSample]) -> dict[str, dict[str, np.ndarray]]:
            base = encode_explicit_axes(xs)
            base["two_hand"]["local_cnn"] = base["two_hand"]["explicit"]
            return base

        report = evaluate_tier2_val_proxy(
            specs,
            samples,
            fake_multi_axis,
            weights={"local_cnn": 0.5, "explicit": 0.5},
        )
        self.assertEqual(sorted(report.keys()), ["bms_delta", "iidx_dp"])
        for src in ("iidx_dp", "bms_delta"):
            self.assertIn("combined", report[src]["two_hand"])
            self.assertIn("explicit", report[src]["two_hand"])
            self.assertIn("tempo_density", report[src]["two_hand"])
            self.assertIn("tempo_density", report[src]["one_hand"])
            self.assertAlmostEqual(report[src]["two_hand"]["combined"]["mirror_mean_cos"], 1.0, places=5)

        # Direct weighted cosine math check.
        q = {"a": np.array([[1.0, 0.0]], dtype=np.float32), "b": np.array([[0.0, 1.0]], dtype=np.float32)}
        c = {"a": np.array([[1.0, 0.0]], dtype=np.float32), "b": np.array([[1.0, 0.0]], dtype=np.float32)}
        sim = weighted_cosine_matrix(q, c, {"a": 0.75, "b": 0.25})
        self.assertAlmostEqual(float(sim[0, 0]), 0.75, places=5)

    def test_weighted_cosine_raises_on_missing_positive_weight_axis(self) -> None:
        q = {"explicit": np.array([[1.0, 0.0]], dtype=np.float32)}
        c = {"explicit": np.array([[1.0, 0.0]], dtype=np.float32)}
        with self.assertRaises(ValueError):
            weighted_cosine_matrix(q, c, {"explicit": 0.5, "local_cnn": 0.5})
        # Zero-weight missing axes are ignored.
        sim = weighted_cosine_matrix(q, c, {"explicit": 1.0, "local_cnn": 0.0})
        self.assertAlmostEqual(float(sim[0, 0]), 1.0, places=5)

    def test_iter_split_passage_batches_rejects_sealed_test_split(self) -> None:
        with self.assertRaises(PermissionError):
            list(iter_split_passage_batches(object(), "test"))

    def test_stratified_row_selection_avoids_level_prefix_bias(self) -> None:
        # Table sorted by level (10 first, then 11, then 12), mirroring real corpus layout.
        rows = (
            [{"source": "iidx_dp", "level": 10, "delta_level": pd.NA} for _ in range(10)]
            + [{"source": "iidx_dp", "level": 11, "delta_level": pd.NA} for _ in range(10)]
            + [{"source": "iidx_dp", "level": 12, "delta_level": pd.NA} for _ in range(10)]
        )
        table = pd.DataFrame(rows)
        sel_a = _select_stratified_row_positions(table, sources=("iidx_dp",), max_charts=6, sample_seed=42)
        sel_b = _select_stratified_row_positions(table, sources=("iidx_dp",), max_charts=6, sample_seed=42)
        self.assertEqual(sel_a, sel_b)
        self.assertEqual(len(sel_a), 6)
        levels = table.iloc[sel_a]["level"].value_counts().to_dict()
        self.assertEqual(levels, {10: 2, 11: 2, 12: 2})

        # Uncapped selection returns all eligible rows in original order.
        sel_all = _select_stratified_row_positions(table, sources=("iidx_dp",), max_charts=None, sample_seed=42)
        self.assertEqual(sel_all, list(range(30)))

        # Capped smaller than number of strata still returns exact requested count deterministically.
        sel_small = _select_stratified_row_positions(table, sources=("iidx_dp",), max_charts=2, sample_seed=42)
        self.assertEqual(len(sel_small), 2)
        self.assertEqual(len(set(table.iloc[sel_small]["level"].tolist())), 2)

    def test_fit_explicit_scalers_from_corpus_enforces_train_only(self) -> None:
        with self.assertRaises(ValueError):
            fit_explicit_scalers_from_corpus(object(), split="val")
        with self.assertRaises(PermissionError):
            fit_explicit_scalers_from_corpus(object(), split="test")

    def test_tier2_metrics_song_aware_negatives_overlap_tempo_and_ties(self) -> None:
        # 5 passages:
        #   0: song_A chart A1 [0, 8)  vec=(1, 0)        bpm=0.0  (query)
        #   1: song_A chart A1 [4, 12) vec=(1, 0)        bpm=0.0  (overlaps 0 -> excluded as pos)
        #   2: song_A chart A1 [8, 16) vec=(0.8, 0.6)    bpm=0.0  (non-overlapping pos, sim=0.8)
        #   3: song_A chart A2 [0, 8)  vec=(0.99, 0.14)  bpm=0.0  (same-song sibling, sim=0.99 > 0.8)
        #   4: song_B chart B1 [0, 8)  vec=(0.8, -0.6)   bpm=0.0  (different song, tied at sim=0.8)
        #   5: song_C chart C1 [0, 8)  vec=(1.0, 0.0)    bpm=0.25 (outside |Δlog BPM|<=0.10 window)
        specs = [
            PassageSpec("A1", 0, "iidx_dp", 0.0, 8.0, 0.0, 1.0, 0, 8, 8, song_group_id="song_A"),
            PassageSpec("A1", 0, "iidx_dp", 4.0, 12.0, 0.5, 1.5, 0, 8, 8, song_group_id="song_A"),
            PassageSpec("A1", 0, "iidx_dp", 8.0, 16.0, 1.0, 2.0, 0, 8, 8, song_group_id="song_A"),
            PassageSpec("A2", 1, "iidx_dp", 0.0, 8.0, 0.0, 1.0, 0, 8, 8, song_group_id="song_A"),
            PassageSpec("B1", 2, "iidx_dp", 0.0, 8.0, 0.0, 1.0, 0, 8, 8, song_group_id="song_B"),
            PassageSpec("C1", 3, "iidx_dp", 0.0, 8.0, 0.0, 1.0, 0, 8, 8, song_group_id="song_C"),
        ]
        bpms = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.25], dtype=np.float64)
        vecs = np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.8, 0.6],
                [0.99, 0.14106736],
                [0.8, -0.6],
                [1.0, 0.0],
            ],
            dtype=np.float32,
        )
        # Only passages 0 and 2 have a non-overlapping same-chart positive (each other, sim=0.8).
        # For query 0: B1 ties at 0.8 -> average rank=1.5 (excluding sibling A2);
        #   with A2 (sim=0.99 > 0.8) -> rank=2.5.
        # For query 2: sim(2,0)=0.8, sim(2,B1)=0.28 < 0.8 -> rank=1.0 (excluding sibling A2);
        #   sim(2,A2)=0.8766 > 0.8 -> with A2 -> rank=2.0.
        # Average over 2 queries:
        #   recall@1 = 0.5, recall@5 = 1.0, mrr = (1/1.5 + 1.0)/2 = 0.8333,
        #   mrr_incl_siblings = (1/2.5 + 1/2.0)/2 = 0.45, n_queries_with_sibling = 2.
        m = _tempo_controlled_same_chart_metrics(specs, bpms, {"local_cnn": vecs}, {"local_cnn": 1.0})
        self.assertEqual(m["n_queries"], 2)
        self.assertEqual(m["n_queries_with_sibling"], 2)
        self.assertAlmostEqual(m["recall@1"], 0.5, places=4)
        self.assertAlmostEqual(m["recall@5"], 1.0, places=4)
        self.assertAlmostEqual(m["mrr"], (1.0 / 1.5 + 1.0) / 2.0, places=4)
        self.assertAlmostEqual(m["mrr_incl_siblings"], (1.0 / 2.5 + 1.0 / 2.0) / 2.0, places=4)

        # Shared ranking helper: average tie formula, disjoint and empty-mask behavior.
        self.assertEqual(
            best_positive_rank(np.array([0, 2, 3, 2, 1]), np.array([True, True, False, False, False]), np.array([False, False, True, True, True])),
            2.5,
        )
        with self.assertRaises(ValueError):
            best_positive_rank(
                np.array([1.0]), np.array([True]), np.array([True])
            )
        self.assertTrue(
            np.isnan(
                best_positive_rank(
                    np.array([1.0]), np.array([True]), np.array([False])
                )
            )
        )
        self.assertTrue(
            np.isnan(
                best_positive_rank(
                    np.array([1.0]), np.array([False]), np.array([True])
                )
            )
        )
        # float32 exact tie: 1.0 and the same float32 value compare equal.
        self.assertEqual(
            best_positive_rank(
                np.array([0.0, 1.0, 1.0, 2.0], dtype=np.float32),
                np.array([False, False, True, False]),
                np.array([True, True, False, True]),
            ),
            2.5,
        )

        # Missing positive-weight axis must raise ValueError instead of silently renormalizing.
        with self.assertRaises(ValueError):
            _tempo_controlled_same_chart_metrics(
                specs, bpms, {"local_cnn": vecs}, {"local_cnn": 0.5, "context_tr": 0.5}
            )

    def test_tier2_mirror_subset_is_evenly_spaced_non_prefix(self) -> None:
        n = 5
        ids = [f"c{j}" for j in range(n)]
        selected = {0, 2, 4}  # evenly spaced positions for mirror_subset=3
        samples: list[TimeGridSample] = []
        specs: list[PassageSpec] = []
        for j in range(n):
            h1 = np.zeros((1, 8, 9), dtype=np.float32)
            h2 = np.zeros((1, 8, 9), dtype=np.float32)
            h1[0, 0, j] = 1.0
            # For selected positions mirroring preserves the feature; for others it does not.
            h2[0, 0, j if j in selected else (j + 1) % n] = 1.0
            sample = TimeGridSample(
                chart_id=ids[j],
                start_ms=0.0,
                end_ms=100.0,
                start_beat=0.0,
                end_beat=16.0,
                frame_ms=10.0,
                hand_1p=h1,
                hand_2p=h2,
                rhythm=np.zeros((1, 6), dtype=np.float32),
            )
            samples.append(sample)
            specs.append(
                PassageSpec(
                    chart_id=ids[j],
                    chart_idx=j,
                    source="iidx_dp",
                    start_beat=0.0,
                    end_beat=16.0,
                    start_ms=0.0,
                    end_ms=100.0,
                    start_event_idx=0,
                    end_event_idx=4,
                    n_active_events=4,
                )
            )

        def fake_encoder(xs: list[TimeGridSample]) -> dict[str, dict[str, np.ndarray]]:
            feats = np.stack(
                [np.concatenate([s.hand_1p[0, 0, :n], s.hand_2p[0, 0, :n]]) for s in xs],
                axis=0,
            ).astype(np.float32)
            return {"two_hand": {"explicit": feats}}

        report = evaluate_tier2_val_proxy(specs, samples, fake_encoder, mirror_subset=3)
        metrics = report["iidx_dp"]["two_hand"]["explicit"]
        self.assertAlmostEqual(metrics["mirror_mean_cos"], 1.0, places=5)
        self.assertAlmostEqual(metrics["mirror_recall@1"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
