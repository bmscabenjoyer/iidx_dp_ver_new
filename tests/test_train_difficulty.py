"""Offline synthetic unit tests for song-grouped CV trainer and metrics."""

from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from iidx_dp.difficulty_schema import get_variant_spec
from iidx_dp.difficulty_features import EXPLICIT_DIFF_DIM, ChartDifficultyCache
from iidx_dp.train_difficulty import (
    build_variant_model,
    compute_metrics,
    make_song_group_folds,
    run_cv_experiment,
    spearman_corr,
    validate_variant_inputs,
)


def _dummy_cache_chart(idx: int, group_id: str, split: str = "train") -> ChartDifficultyCache:
    rng = np.random.default_rng(idx + 100)
    t = 6
    base = 4.0 + 0.4 * (idx % 10)
    n_j = rng.uniform(25.0, 50.0, size=t).astype(np.float32)
    x_exp = rng.normal(loc=base * 0.2, scale=0.5, size=(t, EXPLICIT_DIFF_DIM)).astype(np.float32)
    return ChartDifficultyCache(
        chart_idx=idx,
        chart_id=f"c_{idx}",
        song_group_id=group_id,
        split=split,
        title=f"Song {idx}",
        diftype="ANOTHER",
        level=12,
        labels={
            "ec": float(base),
            "hc": float(base + 3.0),
            "exh": float(base + 6.0),
            "zasa": float(11.8 + 0.08 * (idx % 10)),
        },
        segments=[
            {
                "segment_index": s,
                "unit_start": s * 2,
                "unit_end": (s + 1) * 2,
                "start_event_idx": s * 2,
                "end_event_idx": (s + 1) * 2,
                "start_ms": float(s * 3000),
                "end_ms": float((s + 1) * 3000),
                "start_beat": float(s * 8),
                "end_beat": float((s + 1) * 8),
                "is_rest": False,
                "split_reason": "start" if s == 0 else "pattern",
                "eff_bpm": 160.0,
                "n_events": 40,
            }
            for s in range(3)
        ],
        subunit_segment_idx=np.array([0, 0, 1, 1, 2, 2], dtype=np.int32),
        subunit_start_event_idx=np.arange(t, dtype=np.int64),
        subunit_end_event_idx=np.arange(t, dtype=np.int64) + 1,
        subunit_start_ms=np.arange(t, dtype=np.float64) * 1500.0,
        subunit_end_ms=(np.arange(t, dtype=np.float64) + 1.0) * 1500.0,
        subunit_start_beat=np.arange(t, dtype=np.float64) * 4.0,
        subunit_end_beat=(np.arange(t, dtype=np.float64) + 1.0) * 4.0,
        subunit_eff_bpm=np.full(t, 160.0, dtype=np.float64),
        subunit_local_bpm_log_jump=np.zeros(t, dtype=np.float64),
        h_1p=rng.normal(size=(t, 16)).astype(np.float32),
        h_2p=rng.normal(size=(t, 16)).astype(np.float32),
        d_1p=rng.normal(size=(t, 32)).astype(np.float32),
        d_2p=rng.normal(size=(t, 32)).astype(np.float32),
        has_ev_1p=np.ones(t, dtype=bool),
        has_ev_2p=np.ones(t, dtype=bool),
        x_exp=x_exp,
        n_judged=n_j,
        duration_s=np.full(t, 1.5, dtype=np.float32),
        hcn_lane_s=np.zeros(t, dtype=np.float32),
        cn_lane_s=np.zeros(t, dtype=np.float32),
        is_rest=np.zeros(t, dtype=bool),
        chart_total_judged=float(n_j.sum()),
        has_soflan_meta=True,
        slow_read_log=np.zeros(t, dtype=np.float32),
        no_rest_bpm_jump=np.zeros(t, dtype=np.float32),
    )


class TestTrainDifficulty(unittest.TestCase):
    def test_song_group_folds_zero_leakage(self) -> None:
        # 15 charts across 6 song groups (some songs have 3 charts).
        groups = ["g0", "g0", "g0", "g1", "g1", "g2", "g2", "g2", "g3", "g3", "g4", "g4", "g5", "g5", "g5"]
        charts = [_dummy_cache_chart(i, g) for i, g in enumerate(groups)]
        folds = make_song_group_folds(charts, n_folds=3)
        seen_val: list[int] = []
        for tr_idx, va_idx in folds:
            tr_groups = {charts[i].song_group_id for i in tr_idx}
            va_groups = {charts[i].song_group_id for i in va_idx}
            self.assertEqual(len(tr_groups & va_groups), 0)
            seen_val.extend(va_idx)
        self.assertEqual(sorted(seen_val), list(range(len(charts))))

    def test_spearman_and_metrics(self) -> None:
        a = np.array([1.0, 2.0, 2.0, 4.0, 5.0])
        self.assertAlmostEqual(spearman_corr(a, a), 1.0, places=6)
        self.assertAlmostEqual(spearman_corr(a, -a), -1.0, places=6)

        charts = [_dummy_cache_chart(i, f"g{i}") for i in range(4)]
        preds = {
            "ec": np.array([c.labels["ec"] + 0.5 for c in charts]),
            "hc": np.array([c.labels["hc"] - 0.5 for c in charts]),
            "exh": np.array([c.labels["exh"] for c in charts]),
            "zasa": np.array([c.labels["zasa"] for c in charts]),
        }
        m = compute_metrics(charts, preds)
        self.assertAlmostEqual(m["ec_mae"], 0.5, places=6)
        self.assertAlmostEqual(m["gap_hc_ec_mae"], 1.0, places=6)
        self.assertAlmostEqual(m["order_violation_rate"], 0.0, places=6)

    def test_smoke_cv_b0_b2_m0_m1(self) -> None:
        charts = [_dummy_cache_chart(i, f"g{i // 2}") for i in range(12)]
        val_charts = [_dummy_cache_chart(100 + i, f"vg{i}", split="val") for i in range(4)]
        for variant in ("B0", "B2", "M0", "M1"):
            res = run_cv_experiment(
                variant,
                charts,
                val_charts=val_charts,
                n_folds=3,
                seeds=(42,),
                epochs=2,
                batch_size=6,
                patience=2,
            )
            self.assertTrue(np.isfinite(res["cv_mean"]["hc_mae"]), f"{variant} non-finite CV MAE")
            self.assertTrue(np.isfinite(res["val_ensemble_metrics"]["hc_mae"]), f"{variant} non-finite val MAE")

    def test_s4_rejects_absent_metadata_but_accepts_zeros(self) -> None:
        spec = get_variant_spec("S4")
        base = _dummy_cache_chart(0, "g0")
        bad_cases = (
            replace(
                base,
                has_soflan_meta=False,
                slow_read_log=None,
                no_rest_bpm_jump=None,
            ),
            replace(
                base,
                has_soflan_meta=None,
                slow_read_log=np.zeros(6, dtype=np.float32),
                no_rest_bpm_jump=np.zeros(6, dtype=np.float32),
            ),
            replace(
                base,
                has_soflan_meta=True,
                slow_read_log=None,
                no_rest_bpm_jump=np.zeros(6, dtype=np.float32),
            ),
        )
        for bad in bad_cases:
            with self.subTest(has_soflan_meta=bad.has_soflan_meta):
                with self.assertRaisesRegex(
                    ValueError, "S4 requires complete soflan metadata"
                ):
                    validate_variant_inputs(spec, [bad])

        good = _dummy_cache_chart(1, "g1")
        validate_variant_inputs(spec, [good])

        charts = [_dummy_cache_chart(i, f"g{i}") for i in range(4)]
        bad_charts = list(charts)
        bad_charts[0] = bad_cases[0]
        with self.assertRaisesRegex(
            ValueError, "S4 requires complete soflan metadata"
        ):
            run_cv_experiment(
                "S4",
                bad_charts,
                n_folds=2,
                seeds=(42,),
                epochs=1,
                batch_size=2,
                patience=1,
            )

        res = run_cv_experiment(
            "S4",
            charts,
            n_folds=2,
            seeds=(42,),
            epochs=1,
            batch_size=2,
            patience=1,
        )
        self.assertTrue(np.isfinite(res["cv_mean"]["hc_mae"]))

    def test_a2_and_s3_model_widths_differ(self) -> None:
        a2_model, a2_collapse = build_variant_model("A2", c_hand=16, c_dp=32)
        s3_model, s3_collapse = build_variant_model("S3", c_hand=16, c_dp=32)
        self.assertFalse(a2_collapse)
        self.assertFalse(s3_collapse)
        self.assertEqual(a2_model.scorer.exp_proj.in_features, 40)
        self.assertEqual(s3_model.scorer.exp_proj.in_features, 54)

    def test_edge_cases_group_count_missing_gauge_and_a1_export(self) -> None:
        # Fewer distinct song groups than n_folds must raise ValueError.
        small = [_dummy_cache_chart(i, f"g{i % 2}") for i in range(6)]
        with self.assertRaises(ValueError):
            make_song_group_folds(small, n_folds=3)

        # B0 and B2 must tolerate a gauge with zero labels and an all-unlabeled minibatch.
        charts = [_dummy_cache_chart(i, f"g{i}") for i in range(9)]
        for ch in charts:
            ch.labels["exh"] = float("nan")
        charts[0].labels.update({k: float("nan") for k in charts[0].labels})
        res_b0 = run_cv_experiment("B0", charts, n_folds=3)
        self.assertTrue(np.isfinite(res_b0["cv_mean"]["hc_mae"]))
        self.assertTrue(np.isnan(res_b0["cv_mean"]["exh_mae"]))

        res_b2 = run_cv_experiment("B2", charts, n_folds=3, seeds=(42,), epochs=2, batch_size=1, patience=2)
        self.assertTrue(np.isfinite(res_b2["cv_mean"]["hc_mae"]))

        # A1 details export must match original sub-unit timeline length.
        import json
        from pathlib import Path
        import tempfile

        charts_full = [_dummy_cache_chart(i, f"g{i}") for i in range(9)]
        val_full = [_dummy_cache_chart(100 + i, f"vg{i}", split="val") for i in range(2)]
        with tempfile.TemporaryDirectory() as td:
            run_cv_experiment(
                "A1",
                charts_full,
                val_charts=val_full,
                n_folds=3,
                seeds=(42,),
                epochs=2,
                batch_size=3,
                patience=2,
                save_dir=Path(td),
            )
            det = json.loads((Path(td) / "A1_val_details.json").read_text(encoding="utf-8"))["charts"][0]
            self.assertEqual(len(det["d_t"]), len(det["subunit_start_ms"]))
            self.assertEqual(len(det["trajectories"]["hc"]), len(det["subunit_start_ms"]))
            self.assertEqual(len(det["segment_rollup"]), len(det["segments"]))


if __name__ == "__main__":
    unittest.main()
