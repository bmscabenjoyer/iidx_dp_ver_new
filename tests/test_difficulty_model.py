"""Offline unit tests for Stage B difficulty scorer, locality, and loss."""

from __future__ import annotations

from dataclasses import dataclass, replace
import unittest

import numpy as np
import torch

from iidx_dp.difficulty_schema import (
    EXPLICIT_DIFF_NAMES,
    explicit_mirror_indices,
    get_variant_spec,
)
from iidx_dp.difficulty_model import (
    AnalyticalPoolingBaseline,
    FoldScaler,
    SegmentLocalDifficultyScorer,
    SegmentedDifficultySystem,
    multi_gauge_loss,
    rollup_segment_difficulties,
)
from iidx_dp.gauge_sim import DifferentiableGaugeSimulator
from iidx_dp.gauge_sim import GaugeMetaBatch


@dataclass
class _DummyChart:
    h_1p: np.ndarray
    h_2p: np.ndarray
    d_1p: np.ndarray
    d_2p: np.ndarray
    has_ev_1p: np.ndarray
    has_ev_2p: np.ndarray
    x_exp: np.ndarray
    subunit_segment_idx: np.ndarray
    n_judged: np.ndarray
    duration_s: np.ndarray
    hcn_lane_s: np.ndarray
    is_rest: np.ndarray
    chart_total_judged: float
    labels: dict[str, float]
    has_soflan_meta: bool = False
    slow_read_log: np.ndarray | None = None
    no_rest_bpm_jump: np.ndarray | None = None


_TEST_EXPLICIT_NAMES: tuple[str, ...] = (
    "density_1p",
    "density_2p",
    "chord_1p",
    "chord_2p",
    "aux_a",
    "aux_b",
    "aux_c",
    "aux_d",
    "aux_e",
    "aux_f",
    "signed_hand_balance",
    "aux_g",
)


def _synthetic_chart(
    seed: int, n_segs: int = 4, units_per_seg: int = 3, d_exp: int = 12
) -> _DummyChart:
    rng = np.random.default_rng(seed)
    t = n_segs * units_per_seg
    seg_idx = np.repeat(np.arange(n_segs, dtype=np.int32), units_per_seg)
    is_rest = np.zeros(t, dtype=bool)
    is_rest[units_per_seg : units_per_seg + 1] = False
    n_judged = rng.uniform(20.0, 60.0, size=t).astype(np.float32)
    return _DummyChart(
        h_1p=rng.normal(size=(t, 16)).astype(np.float32),
        h_2p=rng.normal(size=(t, 16)).astype(np.float32),
        d_1p=rng.normal(size=(t, 32)).astype(np.float32),
        d_2p=rng.normal(size=(t, 32)).astype(np.float32),
        has_ev_1p=np.ones(t, dtype=bool),
        has_ev_2p=np.ones(t, dtype=bool),
        x_exp=rng.normal(size=(t, d_exp)).astype(np.float32),
        subunit_segment_idx=seg_idx,
        n_judged=n_judged,
        duration_s=np.full(t, 1.5, dtype=np.float32),
        hcn_lane_s=rng.uniform(0.0, 0.5, size=t).astype(np.float32),
        is_rest=is_rest,
        chart_total_judged=float(n_judged.sum()),
        labels={"ec": 5.0 + 0.3 * seed, "hc": 8.0 + 0.3 * seed, "exh": 11.0 + 0.3 * seed, "zasa": 12.1 + 0.05 * seed},
    )


def _swap_hands(ch: _DummyChart) -> _DummyChart:
    return replace(
        ch,
        h_1p=ch.h_2p.copy(),
        h_2p=ch.h_1p.copy(),
        d_1p=ch.d_2p.copy(),
        d_2p=ch.d_1p.copy(),
        has_ev_1p=ch.has_ev_2p.copy(),
        has_ev_2p=ch.has_ev_1p.copy(),
    )


class TestDifficultyModel(unittest.TestCase):
    def test_strict_segment_locality(self) -> None:
        torch.manual_seed(7)
        ch0 = _synthetic_chart(0, n_segs=4, units_per_seg=3)
        ch1 = _synthetic_chart(1, n_segs=4, units_per_seg=3)
        scaler = FoldScaler.fit(
            [ch0, ch1],
            explicit_names=_TEST_EXPLICIT_NAMES,
            source_names=_TEST_EXPLICIT_NAMES,
        )

        scorer = SegmentLocalDifficultyScorer(
            c_hand=16, c_dp=32, d_exp=12, bottleneck_dim=8, hidden_dim=16, dropout=0.0
        )
        scorer.eval()

        batch_a, _, _ = scaler.collate([ch0])
        d_a = scorer(batch_a)

        # Mutate segment 2 and segment 3 heavily; segment 0 and segment 1 must stay identical.
        ch0_mod = _synthetic_chart(0, n_segs=4, units_per_seg=3)
        ch0_mod.h_1p[6:] = 50.0
        ch0_mod.d_2p[6:] = -40.0
        ch0_mod.x_exp[6:] = 25.0
        batch_b, _, _ = scaler.collate([ch0_mod])
        d_b = scorer(batch_b)

        max_diff_seg01 = float((d_a[0, :6] - d_b[0, :6]).abs().max().item())
        self.assertLess(max_diff_seg01, 1e-6)
        self.assertGreater(float((d_a[0, 6:] - d_b[0, 6:]).abs().max().item()), 1e-3)

    def test_end_to_end_backward_and_missing_label_mask(self) -> None:
        torch.manual_seed(11)
        charts = [_synthetic_chart(i) for i in range(4)]
        charts[0].labels["ec"] = float("nan")
        charts[1].labels["exh"] = float("nan")
        scaler = FoldScaler.fit(
            charts,
            explicit_names=_TEST_EXPLICIT_NAMES,
            source_names=_TEST_EXPLICIT_NAMES,
        )

        scorer = SegmentLocalDifficultyScorer(c_hand=16, c_dp=32, d_exp=12, bottleneck_dim=8, hidden_dim=16)
        sim = DifferentiableGaugeSimulator(use_stamina=True)
        model = SegmentedDifficultySystem(scorer, sim)

        batch, targets, masks = scaler.collate(charts)
        d_t, out = model(batch)
        loss, parts = multi_gauge_loss(
            out.pred, targets, masks, scaler.target_std, cal_reg=model.calibration_reg_loss()
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(scorer.out_head.weight.grad)
        self.assertIsNotNone(sim.raw_alpha.grad)
        self.assertGreater(parts["loss_total"], 0.0)

        # Baseline B2 (AnalyticalPoolingBaseline) also runs and backpropagates cleanly.
        b2 = AnalyticalPoolingBaseline(
            SegmentLocalDifficultyScorer(c_hand=16, c_dp=32, d_exp=12, bottleneck_dim=8, hidden_dim=16)
        )
        _, out_b2 = b2(batch)
        loss_b2, _ = multi_gauge_loss(out_b2.pred, targets, masks, scaler.target_std)
        self.assertTrue(torch.isfinite(loss_b2))
        loss_b2.backward()

    def test_mirror_invariant_mode_exact_symmetry(self) -> None:
        torch.manual_seed(13)
        ch = _synthetic_chart(2, n_segs=3, units_per_seg=2)
        scaler = FoldScaler.fit(
            [ch],
            explicit_names=_TEST_EXPLICIT_NAMES,
            source_names=_TEST_EXPLICIT_NAMES,
        )
        scorer = SegmentLocalDifficultyScorer(
            c_hand=16,
            c_dp=32,
            d_exp=12,
            bottleneck_dim=8,
            hidden_dim=16,
            dropout=0.0,
            input_mode="mirror_invariant",
            explicit_pair_indices=((0, 1), (2, 3)),
            explicit_signed_indices=(10,),
        )
        scorer.eval()

        # Construct 1P<->2P swapped copy.
        x_swapped = ch.x_exp.copy()
        for a, b in ((0, 1), (2, 3)):
            x_swapped[:, a], x_swapped[:, b] = ch.x_exp[:, b].copy(), ch.x_exp[:, a].copy()
        x_swapped[:, 10] = -ch.x_exp[:, 10]
        ch_swap = replace(_swap_hands(ch), x_exp=x_swapped)
        ba, _, _ = scaler.collate([ch])
        bb, _, _ = scaler.collate([ch_swap])
        self.assertLess(float((scorer(ba) - scorer(bb)).abs().max().item()), 1e-6)

    def test_segment_rollup_and_collapse_ablation(self) -> None:
        d_t = np.array([8.0, 10.0, 12.0, 0.0, 7.0], dtype=np.float32)
        nj = np.array([10.0, 10.0, 30.0, 0.0, 20.0], dtype=np.float32)
        seg = np.array([0, 0, 0, 1, 2], dtype=np.int32)
        rest = np.array([False, False, False, True, False], dtype=bool)
        rolled = rollup_segment_difficulties(d_t, nj, seg, rest, n_segments=3)
        self.assertAlmostEqual(float(rolled[0]["d_mean"]), (80 + 100 + 360) / 50.0, places=5)
        self.assertAlmostEqual(float(rolled[0]["d_peak"]), 12.0, places=5)
        self.assertAlmostEqual(float(rolled[0]["d_p90"]), 12.0, places=5)
        self.assertTrue(bool(rolled[1]["is_rest"]))
        self.assertTrue(np.isnan(float(rolled[1]["d_mean"])))

        ch = _synthetic_chart(3, n_segs=4, units_per_seg=3)
        scaler = FoldScaler.fit(
            [ch],
            explicit_names=_TEST_EXPLICIT_NAMES,
            source_names=_TEST_EXPLICIT_NAMES,
        )
        b_col, _, _ = scaler.collate([ch], collapse_to_segments=True)
        self.assertEqual(tuple(b_col.h_1p.shape), (1, 4, 16))

    def test_a2_ignores_all_extended_features(self) -> None:
        torch.manual_seed(17)
        ch = _synthetic_chart(4, n_segs=3, units_per_seg=2, d_exp=54)
        ch_ext = replace(ch, x_exp=ch.x_exp.copy())
        ch_ext.x_exp[:, 40:] += 1000.0
        spec = get_variant_spec("A2")
        scaler = FoldScaler.fit(
            [ch],
            explicit_names=spec.explicit_names,
            source_names=EXPLICIT_DIFF_NAMES,
            log1p_names=spec.log1p_names,
            exp_std_floor=spec.exp_std_floor,
        )
        scaler_ext = FoldScaler.fit(
            [ch_ext],
            explicit_names=spec.explicit_names,
            source_names=EXPLICIT_DIFF_NAMES,
            log1p_names=spec.log1p_names,
            exp_std_floor=spec.exp_std_floor,
        )
        self.assertTrue(np.array_equal(scaler.exp_mean, scaler_ext.exp_mean))
        self.assertTrue(np.array_equal(scaler.exp_std, scaler_ext.exp_std))
        self.assertEqual(scaler.source_indices, scaler_ext.source_indices)

        batch, _, _ = scaler.collate([ch])
        batch_ext, _, _ = scaler_ext.collate([ch_ext])
        self.assertTrue(torch.equal(batch.x_exp, batch_ext.x_exp))

        pair_idx, signed_idx = explicit_mirror_indices(spec.explicit_names)
        scorer = SegmentLocalDifficultyScorer(
            c_hand=16,
            c_dp=32,
            d_exp=len(spec.explicit_names),
            bottleneck_dim=8,
            hidden_dim=16,
            dropout=0.0,
            input_mode=spec.input_mode,
            explicit_pair_indices=pair_idx,
            explicit_signed_indices=signed_idx,
        )
        scorer.eval()
        self.assertTrue(torch.equal(scorer(batch), scorer(batch_ext)))

    def test_s3_consumes_extended_features(self) -> None:
        torch.manual_seed(19)
        ch = _synthetic_chart(5, n_segs=3, units_per_seg=2, d_exp=54)
        ch_ext = replace(ch, x_exp=ch.x_exp.copy())
        ch_ext.x_exp[:, 40:] += 1000.0
        spec = get_variant_spec("S3")
        scaler = FoldScaler.fit(
            [ch],
            explicit_names=spec.explicit_names,
            source_names=EXPLICIT_DIFF_NAMES,
            log1p_names=spec.log1p_names,
            exp_std_floor=spec.exp_std_floor,
        )
        batch, _, _ = scaler.collate([ch])
        batch_ext, _, _ = scaler.collate([ch_ext])
        self.assertEqual(batch.x_exp.shape[-1], 54)
        self.assertFalse(torch.equal(batch.x_exp, batch_ext.x_exp))
        self.assertGreater(float((batch.x_exp - batch_ext.x_exp).abs().max().item()), 0.0)

    def test_pooled_scaling_preserves_all_mirror_pairs(self) -> None:
        torch.manual_seed(23)
        for variant, expected_dim in (("S3", 54), ("A2", 40)):
            with self.subTest(variant=variant):
                spec = get_variant_spec(variant)
                self.assertEqual(len(spec.explicit_names), expected_dim)
                ch = _synthetic_chart(6, n_segs=3, units_per_seg=2, d_exp=54)
                source_index = {
                    name: i for i, name in enumerate(EXPLICIT_DIFF_NAMES)
                }
                selected = [source_index[name] for name in spec.explicit_names]
                pair_idx, signed_idx = explicit_mirror_indices(spec.explicit_names)
                x_swapped = ch.x_exp.copy()
                for a, b in pair_idx:
                    sa, sb = selected[a], selected[b]
                    x_swapped[:, sa], x_swapped[:, sb] = (
                        ch.x_exp[:, sb].copy(),
                        ch.x_exp[:, sa].copy(),
                    )
                for idx in signed_idx:
                    s_idx = selected[idx]
                    x_swapped[:, s_idx] = -x_swapped[:, s_idx]
                ch_swap = replace(_swap_hands(ch), x_exp=x_swapped)

                scaler = FoldScaler.fit(
                    [ch],
                    explicit_names=spec.explicit_names,
                    source_names=EXPLICIT_DIFF_NAMES,
                    log1p_names=spec.log1p_names,
                    exp_std_floor=spec.exp_std_floor,
                )
                scorer = SegmentLocalDifficultyScorer(
                    c_hand=16,
                    c_dp=32,
                    d_exp=expected_dim,
                    bottleneck_dim=8,
                    hidden_dim=16,
                    dropout=0.0,
                    input_mode="mirror_invariant",
                    explicit_pair_indices=pair_idx,
                    explicit_signed_indices=signed_idx,
                )
                scorer.eval()
                ba, _, _ = scaler.collate([ch])
                bb, _, _ = scaler.collate([ch_swap])
                torch.testing.assert_close(
                    scorer(ba), scorer(bb), atol=1e-6, rtol=0
                )

    def test_s2_log_and_floor_are_independent(self) -> None:
        values = np.array([0.0, 0.01, 1.0, 3.0], dtype=np.float32)
        ch = _synthetic_chart(8, n_segs=1, units_per_seg=4, d_exp=54)
        x_exp = np.zeros((4, 54), dtype=np.float32)
        target_idx = EXPLICIT_DIFF_NAMES.index("local_bpm_log_jump")
        x_exp[:, target_idx] = values
        ch = replace(ch, x_exp=x_exp)

        spec_log = get_variant_spec("S2_LOG")
        spec_floor = get_variant_spec("S2_FLOOR")
        scaler_log = FoldScaler.fit(
            [ch],
            explicit_names=spec_log.explicit_names,
            source_names=EXPLICIT_DIFF_NAMES,
            log1p_names=spec_log.log1p_names,
            exp_std_floor=spec_log.exp_std_floor,
        )
        scaler_floor = FoldScaler.fit(
            [ch],
            explicit_names=spec_floor.explicit_names,
            source_names=EXPLICIT_DIFF_NAMES,
            log1p_names=spec_floor.log1p_names,
            exp_std_floor=spec_floor.exp_std_floor,
        )

        raw_vals = values.astype(np.float64)
        log_vals = np.log1p(np.maximum(raw_vals, 0.0))
        self.assertIn(target_idx, scaler_log.log1p_indices)
        self.assertNotIn(target_idx, scaler_floor.log1p_indices)

        # S2_LOG: log1p transform + default 1e-3 floor.
        self.assertAlmostEqual(
            float(scaler_log.exp_mean[target_idx]), float(log_vals.mean()), places=6
        )
        self.assertAlmostEqual(
            float(scaler_log.exp_std[target_idx]), float(log_vals.std()), places=6
        )
        self.assertAlmostEqual(float(scaler_log.exp_std[0]), 1e-3, places=6)

        # S2_FLOOR: raw values + 0.25 std floor.
        self.assertAlmostEqual(
            float(scaler_floor.exp_mean[target_idx]), float(raw_vals.mean()), places=6
        )
        self.assertAlmostEqual(
            float(scaler_floor.exp_std[target_idx]), float(raw_vals.std()), places=6
        )
        self.assertAlmostEqual(float(scaler_floor.exp_std[0]), 0.25, places=6)

    def test_empty_time_axis_forward_contracts(self) -> None:
        torch.manual_seed(3)
        bsz, c_h, c_d, d_exp = 2, 16, 32, 12
        meta = GaugeMetaBatch(
            n_judged=torch.zeros((bsz, 0)),
            duration_s=torch.ones((bsz, 0)),
            hcn_lane_s=torch.zeros((bsz, 0)),
            is_rest=torch.zeros((bsz, 0), dtype=torch.bool),
            valid=torch.zeros((bsz, 0), dtype=torch.bool),
            chart_total_judged=torch.ones(bsz),
        )
        from iidx_dp.difficulty_model import SubUnitFeatureBatch

        batch = SubUnitFeatureBatch(
            h_1p=torch.zeros((bsz, 0, c_h)),
            h_2p=torch.zeros((bsz, 0, c_h)),
            d_1p=torch.zeros((bsz, 0, c_d)),
            d_2p=torch.zeros((bsz, 0, c_d)),
            has_ev_1p=torch.zeros((bsz, 0), dtype=torch.bool),
            has_ev_2p=torch.zeros((bsz, 0), dtype=torch.bool),
            x_exp=torch.zeros((bsz, 0, d_exp)),
            segment_idx=torch.full((bsz, 0), -1, dtype=torch.int64),
            meta=meta,
        )
        scorer = SegmentLocalDifficultyScorer(
            c_hand=c_h,
            c_dp=c_d,
            d_exp=d_exp,
            bottleneck_dim=8,
            hidden_dim=16,
            dropout=0.0,
        )
        d_scorer = scorer(batch)
        self.assertEqual(tuple(d_scorer.shape), (bsz, 0))

        sim = DifferentiableGaugeSimulator(use_stamina=True)
        model = SegmentedDifficultySystem(scorer, sim)
        d_t, out = model(batch, return_trajectories=True)
        self.assertEqual(tuple(d_t.shape), (bsz, 0))
        self.assertEqual(tuple(out.d_eff.shape), (bsz, 0))
        self.assertEqual(tuple(out.fatigue.shape), (bsz, 0))
        self.assertTrue(torch.equal(out.s_star["ec"], torch.full((bsz,), sim.s_hi)))
        self.assertTrue(torch.equal(out.s_star["nc"], torch.full((bsz,), sim.s_hi)))
        self.assertTrue(torch.equal(out.s_star["hc"], torch.full((bsz,), sim.s_lo)))
        self.assertTrue(torch.equal(out.s_star["exh"], torch.full((bsz,), sim.s_lo)))
        self.assertEqual(tuple(out.has_gauge_updates.shape), (bsz,))
        self.assertFalse(bool(out.has_gauge_updates.any()))
        self.assertIsNotNone(out.trajectories)
        assert out.trajectories is not None
        for g in ("ec", "nc", "hc", "exh"):
            self.assertEqual(tuple(out.trajectories[g].shape), (bsz, 0))

        baseline = AnalyticalPoolingBaseline(
            SegmentLocalDifficultyScorer(
                c_hand=c_h,
                c_dp=c_d,
                d_exp=d_exp,
                bottleneck_dim=8,
                hidden_dim=16,
                dropout=0.0,
            )
        )
        d_b2, out_b2 = baseline(batch)
        self.assertEqual(tuple(d_b2.shape), (bsz, 0))
        self.assertEqual(tuple(out_b2.d_eff.shape), (bsz, 0))
        self.assertEqual(tuple(out_b2.fatigue.shape), (bsz, 0))
        self.assertIsNone(out_b2.trajectories)
        self.assertFalse(bool(out_b2.has_gauge_updates.any()))
        for g in ("ec", "hc", "exh", "zasa"):
            self.assertEqual(tuple(out_b2.pred[g].shape), (bsz,))
            self.assertTrue(bool(torch.isfinite(out_b2.pred[g]).all()))

    def test_multi_gauge_loss_masks_rows_without_gauge_updates(self) -> None:
        pred = {
            g: torch.tensor([1.0, 100.0], requires_grad=True)
            for g in ("ec", "hc", "exh", "zasa")
        }
        targets = {g: torch.zeros(2) for g in pred}
        masks = {g: torch.ones(2, dtype=torch.bool) for g in pred}
        target_std = {"ec": 1.0, "hc": 1.0, "exh": 1.0, "zasa": 1.0, "hc_ec": 1.0, "exh_hc": 1.0}

        loss_all_masked, parts = multi_gauge_loss(
            pred,
            targets,
            masks,
            target_std,
            has_gauge_updates=torch.tensor([False, False]),
        )
        self.assertEqual(float(loss_all_masked.item()), 0.0)
        self.assertEqual(parts["loss_reg"], 0.0)
        self.assertEqual(parts["loss_gap"], 0.0)

        pred_mixed = {
            g: torch.tensor([1.0, 100.0], requires_grad=True)
            for g in ("ec", "hc", "exh", "zasa")
        }
        loss_mixed, _ = multi_gauge_loss(
            pred_mixed,
            targets,
            masks,
            target_std,
            has_gauge_updates=torch.tensor([True, False]),
        )
        loss_single, _ = multi_gauge_loss(
            {g: pred_mixed[g][:1] for g in pred_mixed},
            {g: targets[g][:1] for g in pred_mixed},
            {g: masks[g][:1] for g in pred_mixed},
            target_std,
        )
        self.assertAlmostEqual(float(loss_mixed.item()), float(loss_single.item()), places=6)
        loss_mixed.backward()
        for g in pred_mixed:
            self.assertAlmostEqual(float(pred_mixed[g].grad[1].item()), 0.0, places=7)
            self.assertGreater(float(pred_mixed[g].grad[0].abs().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
