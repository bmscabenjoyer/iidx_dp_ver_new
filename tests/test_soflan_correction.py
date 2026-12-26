"""Offline synthetic unit tests for E6 chart-level no-rest BPM jump correction."""

from __future__ import annotations

from dataclasses import replace
import math
import unittest

import numpy as np

from iidx_dp.corpus import ChartEvents, RAW_DP_LANES, TAP
from iidx_dp.difficulty_features import EXPLICIT_DIFF_DIM, ChartDifficultyCache
from iidx_dp.gauge_sim import GAUGE_NAMES
from iidx_dp.soflan_correction import (
    SoflanJumpCorrector,
    cross_fit_soflan_corrector,
    extract_no_rest_jump_chart_features,
)
from iidx_dp.train_difficulty import make_song_group_folds


def _synthetic_events(
    *,
    bpm_beats: list[float],
    bpm_values: list[float],
    event_beats: list[float],
    event_ms: list[float],
    notes_per_row: int = 2,
) -> ChartEvents:
    n = len(event_beats)
    lanes = np.zeros((n, RAW_DP_LANES), dtype=np.uint8)
    for r in range(n):
        for c in range(min(notes_per_row, RAW_DP_LANES)):
            lanes[r, c + 1] = TAP
    return ChartEvents(
        chart_id="syn",
        times_ms=np.asarray(event_ms, dtype=np.float64),
        beats=np.asarray(event_beats, dtype=np.float64),
        lanes=lanes,
        active_at_start=np.zeros(RAW_DP_LANES, dtype=np.uint8),
        bpm_beats=np.asarray(bpm_beats, dtype=np.float64),
        bpm_values=np.asarray(bpm_values, dtype=np.float64),
    )


def _dummy_cache_chart(idx: int, group_id: str, jump_boost: float = 0.0) -> ChartDifficultyCache:
    rng = np.random.default_rng(idx + 200)
    t = 4
    base = 4.0 + 0.3 * (idx % 6)
    n_j = rng.uniform(25.0, 45.0, size=t).astype(np.float32)
    x_exp = rng.normal(loc=0.0, scale=0.5, size=(t, EXPLICIT_DIFF_DIM)).astype(np.float32)
    return ChartDifficultyCache(
        chart_idx=idx,
        chart_id=f"c_{idx}",
        song_group_id=group_id,
        split="train",
        title=f"Song {idx}",
        diftype="ANOTHER",
        level=12,
        labels={
            "ec": float(base + jump_boost),
            "hc": float(base + 3.0 + jump_boost),
            "exh": float(base + 6.0 + jump_boost),
            "zasa": float(11.9 + 0.05 * (idx % 6)),
        },
        segments=[{"segment_index": 0, "unit_start": 0, "unit_end": t}],
        subunit_segment_idx=np.zeros(t, dtype=np.int32),
        subunit_start_event_idx=np.arange(t, dtype=np.int64),
        subunit_end_event_idx=np.arange(1, t + 1, dtype=np.int64),
        subunit_start_ms=np.arange(t, dtype=np.float64) * 1000.0,
        subunit_end_ms=np.arange(1, t + 1, dtype=np.float64) * 1000.0,
        subunit_start_beat=np.arange(t, dtype=np.float64) * 4.0,
        subunit_end_beat=np.arange(1, t + 1, dtype=np.float64) * 4.0,
        subunit_eff_bpm=np.full(t, 150.0, dtype=np.float64),
        subunit_local_bpm_log_jump=np.zeros(t, dtype=np.float64),
        h_1p=rng.normal(size=(t, 8)).astype(np.float32),
        h_2p=rng.normal(size=(t, 8)).astype(np.float32),
        d_1p=rng.normal(size=(t, 16)).astype(np.float32),
        d_2p=rng.normal(size=(t, 16)).astype(np.float32),
        has_ev_1p=np.ones(t, dtype=bool),
        has_ev_2p=np.ones(t, dtype=bool),
        x_exp=x_exp,
        n_judged=n_j,
        duration_s=np.ones(t, dtype=np.float32),
        hcn_lane_s=np.zeros(t, dtype=np.float32),
        cn_lane_s=np.zeros(t, dtype=np.float32),
        is_rest=np.zeros(t, dtype=bool),
        chart_total_judged=float(n_j.sum()),
        has_soflan_meta=True,
        slow_read_log=np.zeros(t, dtype=np.float32),
        no_rest_bpm_jump=np.zeros(t, dtype=np.float32),
    )


class TestSoflanCorrection(unittest.TestCase):
    def test_constant_bpm_and_rest_gapped_jump_are_outside_cohort(self) -> None:
        ev_const = _synthetic_events(
            bpm_beats=[0.0],
            bpm_values=[150.0],
            event_beats=[0.0, 1.0, 2.0, 3.0],
            event_ms=[0.0, 400.0, 800.0, 1200.0],
        )
        in_coh, feats = extract_no_rest_jump_chart_features(ev_const)
        self.assertFalse(in_coh)
        self.assertTrue(np.all(feats == 0.0))

        # Jump >= 0.25 (100 -> 200 BPM), but preceding gap is 900 ms (>= 800 ms) -> outside cohort.
        ev_rest = _synthetic_events(
            bpm_beats=[0.0, 4.0],
            bpm_values=[100.0, 200.0],
            event_beats=[2.5, 4.0, 4.5],
            event_ms=[1500.0, 2400.0, 2550.0],
        )
        in_coh_r, feats_r = extract_no_rest_jump_chart_features(ev_rest)
        self.assertFalse(in_coh_r)
        self.assertTrue(np.all(feats_r == 0.0))

    def test_qualifying_no_rest_jump_features_are_exact(self) -> None:
        # 100 -> 200 BPM at beat 4.0, preceding note at 2200 ms, landing at 2400 ms (gap = 200 ms).
        # 4 rows in [2400, 4400) with 2 notes each = 8 notes / 2.0 s = 4.0 nps.
        ev = _synthetic_events(
            bpm_beats=[0.0, 4.0],
            bpm_values=[100.0, 200.0],
            event_beats=[3.67, 4.0, 5.0, 6.0, 7.0, 11.0],
            event_ms=[2200.0, 2400.0, 2700.0, 3000.0, 3300.0, 4500.0],
            notes_per_row=2,
        )
        in_coh, feats = extract_no_rest_jump_chart_features(ev)
        self.assertTrue(in_coh)
        self.assertAlmostEqual(float(feats[0]), math.log(2.0), places=6)
        self.assertAlmostEqual(float(feats[1]), 1.0 - 200.0 / 800.0, places=6)
        self.assertAlmostEqual(float(feats[2]), math.log1p(4.0), places=6)

    def test_fit_rejects_nonpositive_alpha_and_handles_rank_deficient_single_chart(self) -> None:
        in_coh = np.array([True, False, False])
        feats = np.array([[0.7, 0.5, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        residuals = {g: np.array([1.5, 0.0, 0.0]) for g in GAUGE_NAMES}

        with self.assertRaises(ValueError):
            SoflanJumpCorrector.fit(in_coh, feats, residuals, alpha_slope=0.0)
        with self.assertRaises(ValueError):
            SoflanJumpCorrector.fit(in_coh, feats, residuals, alpha_intercept=0.0)

        # Single qualifying chart (rank-deficient 1x4 design) must fit cleanly with positive alpha.
        corr = SoflanJumpCorrector.fit(
            in_coh, feats, residuals, alpha_slope=20.0, alpha_intercept=1.0
        )
        deltas = corr.predict_delta(in_coh, feats)
        for g in GAUGE_NAMES:
            self.assertTrue(np.isfinite(deltas[g]).all())
            self.assertAlmostEqual(float(deltas[g][0]), 0.75, places=6)
            self.assertEqual(float(deltas[g][1]), 0.0)

    def test_apply_rejects_non_1d_or_mismatched_base_preds(self) -> None:
        in_coh = np.array([True, False, True])
        feats = np.array([[0.7, 0.5, 2.0], [0.0, 0.0, 0.0], [1.1, 0.8, 2.5]])
        residuals = {g: np.array([1.2, 0.0, 1.5]) for g in GAUGE_NAMES}
        corr = SoflanJumpCorrector.fit(in_coh, feats, residuals)

        bad_2d = {g: np.zeros((3, 1), dtype=np.float64) for g in GAUGE_NAMES}
        with self.assertRaisesRegex(ValueError, "must have shape"):
            corr.apply(bad_2d, in_coh, feats)

        bad_len = {g: np.zeros((2,), dtype=np.float64) for g in GAUGE_NAMES}
        with self.assertRaisesRegex(ValueError, "must have shape"):
            corr.apply(bad_len, in_coh, feats)

    def test_nested_cross_fit_is_invariant_to_outer_holdout_labels(self) -> None:
        charts = [
            _dummy_cache_chart(i, f"g{i}", jump_boost=1.5 if i % 3 == 0 else 0.0)
            for i in range(12)
        ]
        in_coh = np.array([i % 3 == 0 for i in range(12)], dtype=bool)
        feats = np.zeros((12, 3), dtype=np.float64)
        feats[in_coh, 0] = np.linspace(0.4, 1.4, int(in_coh.sum()))
        feats[in_coh, 1] = np.linspace(0.3, 0.9, int(in_coh.sum()))
        feats[in_coh, 2] = np.linspace(1.5, 2.8, int(in_coh.sum()))

        folds = make_song_group_folds(charts, n_folds=3)
        tr_idx, va_idx = folds[0]
        tr_charts = [charts[i] for i in tr_idx]
        va_charts = [charts[i] for i in va_idx]

        # Run real end-to-end nested cross-fit on outer training fold only.
        corr_a, inner_oof_a = cross_fit_soflan_corrector(
            tr_charts,
            in_coh[tr_idx],
            feats[tr_idx],
            seed=42,
            variant="A2",
            inner_folds=2,
            epochs=2,
            schedule_epochs=2,
            batch_size=4,
            bisect_steps=12,
        )

        # Mutate outer holdout labels drastically; refit on outer training fold must stay bit-identical.
        mutated_charts = list(charts)
        for i in va_idx:
            mutated_charts[i] = replace(
                mutated_charts[i],
                labels={g: 999.0 for g in GAUGE_NAMES},
            )
        tr_charts_mut = [mutated_charts[i] for i in tr_idx]
        corr_b, inner_oof_b = cross_fit_soflan_corrector(
            tr_charts_mut,
            in_coh[tr_idx],
            feats[tr_idx],
            seed=42,
            variant="A2",
            inner_folds=2,
            epochs=2,
            schedule_epochs=2,
            batch_size=4,
            bisect_steps=12,
        )

        self.assertTrue(np.array_equal(corr_a.mu, corr_b.mu))
        self.assertTrue(np.array_equal(corr_a.sd, corr_b.sd))
        for g in GAUGE_NAMES:
            self.assertTrue(np.array_equal(corr_a.weights[g], corr_b.weights[g]))
            self.assertTrue(np.array_equal(inner_oof_a[g], inner_oof_b[g]))

        base_va = {g: np.full(len(va_charts), 7.0, dtype=np.float64) for g in GAUGE_NAMES}
        out_a = corr_a.apply(base_va, in_coh[va_idx], feats[va_idx])
        out_b = corr_b.apply(base_va, in_coh[va_idx], feats[va_idx])
        for g in GAUGE_NAMES:
            self.assertTrue(np.array_equal(out_a[g], out_b[g]))
            self.assertTrue(np.array_equal(out_a[g][~in_coh[va_idx]], base_va[g][~in_coh[va_idx]]))


if __name__ == "__main__":
    unittest.main()
