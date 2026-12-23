"""Offline synthetic unit tests for iidx_dp.eval_retrieval."""

from __future__ import annotations

import unittest

import numpy as np

from iidx_dp.eval_retrieval import (
    build_synthetic_triplets,
    encode_explicit_axes,
    evaluate_tier1_synthetic,
    evaluate_tier2_val_proxy,
    iter_split_passage_batches,
    weighted_cosine_matrix,
)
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
