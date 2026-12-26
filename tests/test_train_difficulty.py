"""Offline synthetic unit tests for song-grouped CV trainer and metrics."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from iidx_dp import train_difficulty as td
from iidx_dp.difficulty_model import FoldScaler
from iidx_dp.difficulty_schema import get_variant_spec
from iidx_dp.difficulty_features import (
    EXPLICIT_DIFF_DIM,
    EXPLICIT_DIFF_NAMES,
    ChartDifficultyCache,
)
from iidx_dp.train_difficulty import (
    build_variant_model,
    compute_metrics,
    make_song_group_folds,
    predict_charts,
    run_cv_experiment,
    spearman_corr,
    train_one_fold,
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


def _synthetic_cache_meta() -> dict:
    return {
        "schema_version": 2,
        "feature_extraction_version": 2,
        "corpus_fingerprint": "a" * 64,
        "checkpoint_sha256": "b" * 64,
        "calibrator_sha256": "c" * 64,
        "features_sha256": "d" * 64,
        "explicit_names": list(EXPLICIT_DIFF_NAMES),
    }


def _scaler_from_checkpoint(ckpt_scaler: dict) -> FoldScaler:
    return FoldScaler(
        h_mean=ckpt_scaler["h_mean"].numpy(),
        d_mean=ckpt_scaler["d_mean"].numpy(),
        exp_mean=ckpt_scaler["exp_mean"].numpy(),
        exp_std=ckpt_scaler["exp_std"].numpy(),
        target_std={str(k): float(v) for k, v in ckpt_scaler["target_std"].items()},
        explicit_names=tuple(ckpt_scaler["explicit_names"]),
        source_indices=tuple(int(i) for i in ckpt_scaler["source_indices"]),
        clip_z=float(ckpt_scaler["clip_z"]),
        log1p_indices=tuple(int(i) for i in ckpt_scaler["log1p_indices"]),
        exp_std_floor=float(ckpt_scaler["exp_std_floor"]),
    )


def _poison_labels(chart: ChartDifficultyCache, delta: float = 99.0) -> ChartDifficultyCache:
    return replace(
        chart,
        labels={k: float(v) + delta for k, v in chart.labels.items()},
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
                cache_meta=_synthetic_cache_meta(),
            )
            det = json.loads((Path(td) / "A1_val_details.json").read_text(encoding="utf-8"))["charts"][0]
            self.assertEqual(len(det["d_t"]), len(det["subunit_start_ms"]))
            self.assertEqual(len(det["trajectories"]["hc"]), len(det["subunit_start_ms"]))
            self.assertEqual(len(det["segment_rollup"]), len(det["segments"]))

    def test_zero_update_chart_contributes_no_gradient_or_stop_loss(self) -> None:
        def _zero_update_chart(labels: dict[str, float]) -> ChartDifficultyCache:
            base = _dummy_cache_chart(99, "gz")
            t = len(base.n_judged)
            return replace(
                base,
                labels=labels,
                n_judged=np.zeros(t, dtype=np.float32),
                hcn_lane_s=np.zeros(t, dtype=np.float32),
                chart_total_judged=0.0,
            )

        low_labels = {"ec": 1.0, "hc": 2.0, "exh": 3.0, "zasa": 1.0}
        high_labels = {"ec": 50.0, "hc": 60.0, "exh": 70.0, "zasa": 50.0}
        zero_a = _zero_update_chart(low_labels)
        zero_b = _zero_update_chart(high_labels)
        fit_kwargs = dict(
            stop_charts=None,
            seed=7,
            epochs=2,
            schedule_epochs=2,
            batch_size=1,
            scorer_lr=1e-3,
            sim_lr=1e-2,
            patience=1,
            bisect_steps=18,
            device="cpu",
        )

        # A zero-update-only training fold performs no optimizer step.
        model_a, _, _, _, steps_a = td._fit_model("B2", [zero_a], **fit_kwargs)
        self.assertEqual(steps_a, 0)
        torch.manual_seed(7)
        fresh, _ = td.build_variant_model(
            "B2", c_hand=16, c_dp=32, bisect_steps=18
        )
        for key, value in model_a.state_dict().items():
            self.assertTrue(torch.equal(value, fresh.state_dict()[key]), msg=key)

        # Changing labels on a zero-update chart does not change training weights.
        normal = [_dummy_cache_chart(i, f"g{i}") for i in range(2)]
        trained_kwargs = dict(fit_kwargs, batch_size=3)
        orig_fit = td.FoldScaler.fit

        def _fixed_scaler_fit(charts, **kwargs):
            # Keep target_std fixed so the comparison isolates loss gradients.
            return orig_fit(normal, **kwargs)

        with mock.patch.object(
            td.FoldScaler, "fit", side_effect=_fixed_scaler_fit
        ):
            model_x, _, _, _, steps_x = td._fit_model(
                "B2", [*normal, zero_a], **trained_kwargs
            )
            model_y, _, _, _, steps_y = td._fit_model(
                "B2", [*normal, zero_b], **trained_kwargs
            )
        self.assertGreater(steps_x, 0)
        self.assertEqual(steps_x, steps_y)
        for key, value in model_x.state_dict().items():
            self.assertTrue(
                torch.equal(value, model_y.state_dict()[key]), msg=key
            )

        # Early-stopping validation loss also ignores zero-update chart labels.
        orig_loss = td.multi_gauge_loss
        stop_losses: dict[str, list[float]] = {}
        for name, stop_chart in (("low", zero_a), ("high", zero_b)):
            observed: list[float] = []

            def _spy(pred, targets, masks, target_std, **kwargs):
                self.assertIsNotNone(kwargs.get("has_gauge_updates"))
                loss, parts = orig_loss(
                    pred, targets, masks, target_std, **kwargs
                )
                if masks["ec"].shape[0] == 1:
                    observed.append(float(loss.detach().item()))
                return loss, parts

            with mock.patch.object(td, "multi_gauge_loss", side_effect=_spy):
                td._fit_model(
                    "B2",
                    normal,
                    **dict(trained_kwargs, stop_charts=[stop_chart]),
                )
            self.assertEqual(len(observed), fit_kwargs["epochs"])
            self.assertTrue(all(v == 0.0 for v in observed), observed)
            stop_losses[name] = observed
        self.assertEqual(stop_losses["low"], stop_losses["high"])


    def test_fixed_protocol_never_selects_on_outer_holdout(self) -> None:
        tr_charts = [_dummy_cache_chart(i, f"g{i}") for i in range(6)]
        va_charts = [_dummy_cache_chart(100 + i, f"vg{i}", split="val") for i in range(2)]
        va_poisoned = [_poison_labels(ch) for ch in va_charts]

        real_fit = td._fit_model
        calls: list[dict] = []

        def _spy(variant, fit_charts, **kwargs):
            calls.append({"variant": variant, "fit_charts": fit_charts, **kwargs})
            return real_fit(variant, fit_charts, **kwargs)

        with mock.patch.object(td, "_fit_model", side_effect=_spy):
            _, _, _, preds_a, ep_a = train_one_fold(
                "B2",
                tr_charts,
                va_charts,
                seed=7,
                epochs=2,
                batch_size=3,
                patience=1,
                cache_meta=_synthetic_cache_meta(),
                cv_protocol="fixed",
            )
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0]["stop_charts"])
        self.assertEqual(calls[0]["epochs"], 2)
        self.assertEqual(calls[0]["schedule_epochs"], 2)
        self.assertEqual(ep_a, 2)

        _, _, _, preds_b, ep_b = train_one_fold(
            "B2",
            tr_charts,
            va_poisoned,
            seed=7,
            epochs=2,
            batch_size=3,
            patience=1,
            cache_meta=_synthetic_cache_meta(),
            cv_protocol="fixed",
        )
        self.assertEqual(ep_b, 2)
        for g in preds_a:
            np.testing.assert_allclose(preds_a[g], preds_b[g], atol=1e-7, rtol=0.0)

    def test_inner_stopping_is_group_disjoint_and_refits(self) -> None:
        tr_charts = [_dummy_cache_chart(i, f"g{i}") for i in range(6)]
        va_charts = [_dummy_cache_chart(100 + i, f"vg{i}", split="val") for i in range(2)]
        real_fit = td._fit_model
        calls: list[dict] = []
        results: list[tuple] = []

        def _spy(variant, fit_charts, **kwargs):
            calls.append({"variant": variant, "fit_charts": fit_charts, **kwargs})
            res = real_fit(variant, fit_charts, **kwargs)
            results.append(res)
            return res

        with mock.patch.object(td, "_fit_model", side_effect=_spy):
            _, _, _, preds, best_epoch = train_one_fold(
                "B2",
                tr_charts,
                va_charts,
                seed=1,
                epochs=3,
                batch_size=3,
                patience=2,
                cache_meta=_synthetic_cache_meta(),
                cv_protocol="inner",
                inner_folds=3,
            )

        self.assertEqual(len(calls), 2)
        expected_splits = make_song_group_folds(tr_charts, n_folds=3)
        exp_tr_idx, exp_va_idx = expected_splits[1 % 3]
        inner_fit = calls[0]["fit_charts"]
        inner_stop = calls[0]["stop_charts"]
        self.assertIsNotNone(inner_stop)
        assert inner_stop is not None
        self.assertEqual([ch.chart_id for ch in inner_fit], [f"c_{i}" for i in exp_tr_idx])
        self.assertEqual([ch.chart_id for ch in inner_stop], [f"c_{i}" for i in exp_va_idx])
        fit_groups = {ch.song_group_id for ch in inner_fit}
        stop_groups = {ch.song_group_id for ch in inner_stop}
        self.assertEqual(len(fit_groups & stop_groups), 0)
        self.assertEqual(calls[0]["epochs"], 3)
        self.assertEqual(calls[0]["schedule_epochs"], 3)

        inner_best_epoch = results[0][3]
        self.assertEqual(calls[1]["stop_charts"], None)
        self.assertEqual([ch.chart_id for ch in calls[1]["fit_charts"]], [f"c_{i}" for i in range(6)])
        self.assertEqual(calls[1]["seed"], 1)
        self.assertEqual(calls[1]["epochs"], inner_best_epoch)
        self.assertEqual(calls[1]["schedule_epochs"], 3)
        self.assertEqual(best_epoch, results[1][3])
        for g in preds:
            self.assertTrue(np.all(np.isfinite(preds[g])))

        small = [_dummy_cache_chart(i, f"g{i % 2}") for i in range(4)]
        with self.assertRaisesRegex(ValueError, "Insufficient song groups for inner stopping"):
            train_one_fold(
                "B2",
                small,
                va_charts,
                seed=1,
                epochs=1,
                batch_size=2,
                patience=1,
                cv_protocol="inner",
                inner_folds=4,
            )

    def test_oof_details_use_only_excluding_fold_models(self) -> None:
        charts = [_dummy_cache_chart(i, f"g{i}") for i in range(6)]
        meta = _synthetic_cache_meta()
        with tempfile.TemporaryDirectory() as td_path:
            root = Path(td_path)
            res = run_cv_experiment(
                "B1",
                charts,
                n_folds=2,
                seeds=(42, 43),
                epochs=1,
                batch_size=3,
                patience=1,
                save_dir=root,
                cache_meta=meta,
                export_oof=True,
                save_checkpoints=True,
            )
            details_path = root / "B1_train_oof_details.json"
            self.assertTrue(details_path.exists())
            payload = json.loads(details_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["details_schema_version"], 2)
            self.assertEqual(payload["variant"], "B1")
            self.assertEqual(payload["prediction_split"], "train-OOF")
            self.assertEqual(payload["corpus_fingerprint"], meta["corpus_fingerprint"])
            self.assertEqual(payload["cache_schema_version"], 2)
            self.assertEqual(payload["feature_extraction_version"], 2)
            self.assertEqual(payload["checkpoint_sha256"], meta["checkpoint_sha256"])
            self.assertEqual(payload["calibrator_sha256"], meta["calibrator_sha256"])
            self.assertEqual(payload["features_sha256"], meta["features_sha256"])
            self.assertEqual(payload["cv_protocol"], "fixed")
            self.assertFalse(payload["selection_biased"])
            self.assertEqual(payload["seeds"], [42, 43])
            self.assertEqual(payload["folds"], 2)
            self.assertEqual(payload["n_charts"], len(charts))

            fold_of_chart: dict[str, int] = {}
            for assignment in res["fold_assignments"]:
                for chart_id in assignment["val_chart_ids"]:
                    fold_of_chart[chart_id] = assignment["fold"]

            by_id = {entry["chart_id"]: entry for entry in payload["charts"]}
            self.assertEqual(set(by_id), {ch.chart_id for ch in charts})
            for i, ch in enumerate(charts):
                entry = by_id[ch.chart_id]
                fold_i = fold_of_chart[ch.chart_id]
                self.assertEqual(entry["fold"], fold_i)
                self.assertEqual(entry["model_seeds"], [4200 + fold_i, 4300 + fold_i])
                self.assertEqual(entry["n_models"], 2)
                self.assertEqual(entry["split"], "train")
                self.assertEqual(entry["song_group_id"], ch.song_group_id)
                self.assertEqual(len(entry["d_t"]), len(ch.n_judged))
                self.assertEqual(len(entry["segment_rollup"]), len(ch.segments))
                self.assertIsNotNone(entry["trajectories"])

                fold_preds = []
                for seed in (42, 43):
                    ckpt = torch.load(
                        root / f"B1_seed{seed}_folds" / f"fold{fold_i}.pt",
                        weights_only=True,
                    )
                    self.assertNotIn(ch.chart_id, ckpt["train_chart_ids"])
                    self.assertIn(ch.chart_id, ckpt["holdout_chart_ids"])
                    model, collapse = build_variant_model(
                        "B1",
                        c_hand=ckpt["model_config"]["c_hand"],
                        c_dp=ckpt["model_config"]["c_dp"],
                        bisect_steps=ckpt["model_config"]["bisect_steps"],
                    )
                    model.load_state_dict(ckpt["state_dict"])
                    scaler = _scaler_from_checkpoint(ckpt["scaler"])
                    pred, _ = predict_charts(
                        model,
                        scaler,
                        [charts[i]],
                        collapse_to_segments=collapse,
                        device="cpu",
                    )
                    fold_preds.append(pred)
                for gauge in ("ec", "hc", "exh", "zasa"):
                    expected = 0.5 * (
                        float(fold_preds[0][gauge][0]) + float(fold_preds[1][gauge][0])
                    )
                    self.assertAlmostEqual(entry["pred"][gauge], expected, places=6)

    def test_oof_export_does_not_require_eval_val(self) -> None:
        charts = [_dummy_cache_chart(i, f"g{i}") for i in range(6)]
        meta = _synthetic_cache_meta()
        with tempfile.TemporaryDirectory() as td_path:
            root = Path(td_path)
            res = run_cv_experiment(
                "B2",
                charts,
                val_charts=None,
                n_folds=2,
                seeds=(42,),
                epochs=1,
                batch_size=3,
                patience=1,
                save_dir=root,
                cache_meta=meta,
                export_oof=True,
            )
            self.assertTrue((root / "B2_train_oof_details.json").exists())
            self.assertFalse((root / "B2_val_details.json").exists())
            self.assertFalse((root / "B2_seed42_folds").exists())
            self.assertIn("cv_mean", res)
            payload = json.loads(
                (root / "B2_train_oof_details.json").read_text(encoding="utf-8")
            )
            self.assertEqual(payload["prediction_split"], "train-OOF")
            self.assertEqual(payload["n_charts"], len(charts))
            self.assertEqual(len(payload["charts"]), len(charts))
            for entry in payload["charts"]:
                self.assertEqual(entry["split"], "train")
                # B2 has no simulated gauge trajectories.
                self.assertIsNone(entry["trajectories"])

    def test_all_seed_fold_checkpoints_are_saved(self) -> None:
        charts = [_dummy_cache_chart(i, f"g{i}") for i in range(6)]
        meta = _synthetic_cache_meta()
        with tempfile.TemporaryDirectory() as td_path:
            root = Path(td_path)
            run_cv_experiment(
                "B2",
                charts,
                n_folds=2,
                seeds=(42, 43),
                epochs=2,
                batch_size=3,
                patience=1,
                save_dir=root,
                cache_meta=meta,
                save_checkpoints=True,
            )
            required_keys = {
                "checkpoint_schema_version",
                "variant",
                "seed",
                "fold",
                "training_seed",
                "best_epoch",
                "optimizer_steps",
                "model_config",
                "variant_spec",
                "state_dict",
                "scaler",
                "collapse_to_segments",
                "corpus_fingerprint",
                "cache_schema_version",
                "features_sha256",
                "train_chart_ids",
                "holdout_chart_ids",
                "run_config",
            }
            for seed in (42, 43):
                for fold in range(2):
                    path = root / f"B2_seed{seed}_folds" / f"fold{fold}.pt"
                    self.assertTrue(path.exists(), str(path))
                    ckpt = torch.load(path, weights_only=True)
                    self.assertTrue(required_keys.issubset(ckpt.keys()))
                    self.assertEqual(ckpt["checkpoint_schema_version"], 2)
                    self.assertEqual(ckpt["variant"], "B2")
                    self.assertEqual(ckpt["seed"], seed)
                    self.assertEqual(ckpt["fold"], fold)
                    self.assertEqual(ckpt["training_seed"], seed * 100 + fold)
                    self.assertEqual(ckpt["best_epoch"], 2)
                    self.assertGreater(ckpt["optimizer_steps"], 0)
                    self.assertEqual(ckpt["corpus_fingerprint"], meta["corpus_fingerprint"])
                    self.assertEqual(ckpt["cache_schema_version"], 2)
                    self.assertEqual(ckpt["features_sha256"], meta["features_sha256"])
                    self.assertEqual(ckpt["run_config"]["cv_protocol"], "fixed")
                    for array_key in ("h_mean", "d_mean", "exp_mean", "exp_std"):
                        self.assertIsInstance(ckpt["scaler"][array_key], torch.Tensor)
                        self.assertEqual(ckpt["scaler"][array_key].device.type, "cpu")

            folds = make_song_group_folds(charts, n_folds=2)
            tr_idx, va_idx = folds[0]
            tr_sub = [charts[i] for i in tr_idx]
            va_sub = [charts[i] for i in va_idx]
            ref_model, ref_scaler, ref_collapse, ref_preds, ref_best = train_one_fold(
                "B2",
                tr_sub,
                va_sub,
                seed=42 * 100,
                epochs=2,
                batch_size=3,
                patience=1,
                cache_meta=meta,
            )
            self.assertEqual(ref_best, 2)
            ckpt = torch.load(
                root / "B2_seed42_folds" / "fold0.pt", weights_only=True
            )
            ckpt_model, ckpt_collapse = build_variant_model(
                "B2",
                c_hand=ckpt["model_config"]["c_hand"],
                c_dp=ckpt["model_config"]["c_dp"],
                bisect_steps=ckpt["model_config"]["bisect_steps"],
            )
            ckpt_model.load_state_dict(ckpt["state_dict"])
            ckpt_scaler = _scaler_from_checkpoint(ckpt["scaler"])
            self.assertEqual(ckpt["collapse_to_segments"], ref_collapse)
            self.assertEqual(ckpt["collapse_to_segments"], ckpt_collapse)
            ckpt_preds, _ = predict_charts(
                ckpt_model,
                ckpt_scaler,
                va_sub,
                collapse_to_segments=ckpt["collapse_to_segments"],
                device="cpu",
            )
            for gauge in ref_preds:
                np.testing.assert_allclose(
                    ckpt_preds[gauge],
                    ref_preds[gauge],
                    atol=1e-6,
                    rtol=0.0,
                )

    def test_summary_contains_complete_run_provenance(self) -> None:
        charts = [_dummy_cache_chart(i, f"g{i}") for i in range(6)]
        meta = _synthetic_cache_meta()
        with tempfile.TemporaryDirectory() as td_path:
            root = Path(td_path)
            with mock.patch.object(td, "load_feature_cache", return_value=(charts, meta)):
                td.main(
                    [
                        "--cache-dir",
                        "unused",
                        "--out-dir",
                        str(root),
                        "--variants",
                        "B1",
                        "--seeds",
                        "42",
                        "--folds",
                        "2",
                        "--epochs",
                        "1",
                        "--batch-size",
                        "2",
                        "--patience",
                        "1",
                        "--export-oof",
                    ]
                )
            summary_path = root / "cv_summary.json"
            raw = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw)
            self.assertNotIn("Infinity", raw)
            payload = json.loads(raw)
            self.assertEqual(payload["run_schema_version"], 2)
            self.assertEqual(payload["cache_meta"], meta)
            self.assertEqual(payload["corpus_fingerprint"], meta["corpus_fingerprint"])
            self.assertEqual(payload["feature_cache_schema_version"], 2)
            self.assertEqual(payload["feature_extraction_version"], 2)
            self.assertEqual(payload["checkpoint_sha256"], meta["checkpoint_sha256"])
            self.assertEqual(payload["calibrator_sha256"], meta["calibrator_sha256"])
            self.assertEqual(payload["features_sha256"], meta["features_sha256"])
            self.assertEqual(payload["variants"], ["B1"])
            self.assertEqual(payload["seeds"], [42])
            self.assertEqual(payload["folds"], 2)
            self.assertEqual(payload["epochs"], 1)
            self.assertEqual(payload["batch_size"], 2)
            self.assertEqual(payload["patience"], 1)
            self.assertEqual(payload["bisect_steps"], 18)
            self.assertEqual(payload["cv_protocol"], "fixed")
            self.assertEqual(payload["inner_folds"], 4)
            self.assertFalse(payload["selection_biased"])
            self.assertEqual(payload["scorer_lr"], 1e-3)
            self.assertEqual(payload["sim_lr"], 1.5e-2)
            self.assertEqual(payload["weight_decay"], 2e-2)
            self.assertEqual(payload["clip_z"], 6.0)
            self.assertEqual(
                payload["gauge_weights"],
                {"ec": 1.0, "hc": 1.0, "exh": 1.0, "zasa": 0.5},
            )
            self.assertEqual(payload["huber_delta"], 0.5)
            self.assertEqual(payload["lambda_gap"], 0.25)
            self.assertEqual(payload["lambda_cal"], 0.005)
            self.assertEqual(payload["device"], "cpu")
            self.assertEqual(payload["num_threads"], 0)
            self.assertEqual(payload["n_train"], 6)
            self.assertEqual(payload["n_val"], 0)
            self.assertFalse(payload["eval_val"])
            self.assertIn("elapsed_s", payload)
            self.assertTrue((root / "B1_train_oof_details.json").exists())
            self.assertFalse((root / "B1_val_details.json").exists())

            variant_res = payload["results"]["B1"]
            self.assertEqual(variant_res["explicit_names"], list(EXPLICIT_DIFF_NAMES[:40]))
            self.assertEqual(variant_res["explicit_dim"], 40)
            self.assertTrue(isinstance(variant_res["explicit_pairs"], list))
            self.assertEqual(variant_res["explicit_signed_names"], ["signed_hand_balance"])
            self.assertEqual(variant_res["log1p_names"], [])
            self.assertEqual(variant_res["exp_std_floor"], 1e-3)
            self.assertEqual(variant_res["input_mode"], "explicit_only")
            self.assertFalse(variant_res["use_stamina"])
            self.assertFalse(variant_res["use_soflan_penalty"])
            self.assertFalse(variant_res["collapse_to_segments"])
            self.assertTrue(variant_res["use_simulator"])
            self.assertEqual(len(variant_res["fold_assignments"]), 2)
            self.assertEqual(len(variant_res["best_epochs"]), 2)
            self.assertEqual(variant_res["best_epochs"], [1, 1])
            self.assertEqual(len(variant_res["optimizer_steps"]), 2)
            self.assertTrue(all(s > 0 for s in variant_res["optimizer_steps"]))

    def test_fold_seed_is_deterministic_disjoint_and_recorded(self) -> None:
        charts = [
            _dummy_cache_chart(i, f"g{i // 2}")
            for i in range(12)
        ]
        f_default = td.make_song_group_folds(charts, n_folds=3)
        f_s1 = td.make_song_group_folds(charts, n_folds=3, fold_seed=20261227)
        f_s1_again = td.make_song_group_folds(charts, n_folds=3, fold_seed=20261227)
        self.assertEqual(f_s1, f_s1_again)
        self.assertNotEqual(f_default, f_s1)
        for tr_idx, va_idx in f_s1:
            g_tr = {charts[i].song_group_id for i in tr_idx}
            g_va = {charts[i].song_group_id for i in va_idx}
            self.assertFalse(g_tr & g_va)

        with tempfile.TemporaryDirectory() as td_path:
            root = Path(td_path)
            res = td.run_cv_experiment(
                "A2",
                charts[:10],
                n_folds=2,
                fold_seed=20261227,
                seeds=(42,),
                epochs=2,
                batch_size=4,
                patience=2,
                bisect_steps=12,
                cv_protocol="inner",
                inner_folds=2,
                save_dir=root,
                export_oof=True,
            )
            self.assertEqual(res["variant"], "A2")
            self.assertTrue(np.isfinite(res["cv_mean"]["ereter_mean_mae"]))
            oof = json.loads((root / "A2_train_oof_details.json").read_text(encoding="utf-8"))
            self.assertEqual(oof["fold_seed"], 20261227)

    def test_json_serialization_replaces_nonfinite_metrics(self) -> None:
        raw = {
            "nan": float("nan"),
            "inf": float("inf"),
            "ninf": float("-inf"),
            "nested": [1.5, {"x": np.float64("nan"), "y": np.int64(3)}],
            "tuple": (float("-inf"), 2.0),
            "path": Path("runs/out"),
        }
        clean = td._sanitize_json(raw)
        self.assertIsNone(clean["nan"])
        self.assertIsNone(clean["inf"])
        self.assertIsNone(clean["ninf"])
        self.assertEqual(clean["nested"][0], 1.5)
        self.assertIsNone(clean["nested"][1]["x"])
        self.assertEqual(clean["nested"][1]["y"], 3)
        self.assertEqual(clean["tuple"], (None, 2.0))
        self.assertEqual(clean["path"], "runs/out")
        encoded = json.dumps(clean, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertIsNone(decoded["nan"])
        self.assertTrue(math.isnan(raw["nan"]))


if __name__ == "__main__":
    unittest.main()
