"""Offline unit tests for Stage B difficulty scorer, locality, and loss."""

from __future__ import annotations

from dataclasses import dataclass
import unittest

import numpy as np
import torch

from iidx_dp.difficulty_model import (
    AnalyticalPoolingBaseline,
    FoldScaler,
    SegmentLocalDifficultyScorer,
    SegmentedDifficultySystem,
    multi_gauge_loss,
    rollup_segment_difficulties,
)
from iidx_dp.gauge_sim import DifferentiableGaugeSimulator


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


def _synthetic_chart(seed: int, n_segs: int = 4, units_per_seg: int = 3) -> _DummyChart:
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
        x_exp=rng.normal(size=(t, 12)).astype(np.float32),
        subunit_segment_idx=seg_idx,
        n_judged=n_judged,
        duration_s=np.full(t, 1.5, dtype=np.float32),
        hcn_lane_s=rng.uniform(0.0, 0.5, size=t).astype(np.float32),
        is_rest=is_rest,
        chart_total_judged=float(n_judged.sum()),
        labels={"ec": 5.0 + 0.3 * seed, "hc": 8.0 + 0.3 * seed, "exh": 11.0 + 0.3 * seed, "zasa": 12.1 + 0.05 * seed},
    )


class TestDifficultyModel(unittest.TestCase):
    def test_strict_segment_locality(self) -> None:
        torch.manual_seed(7)
        ch0 = _synthetic_chart(0, n_segs=4, units_per_seg=3)
        ch1 = _synthetic_chart(1, n_segs=4, units_per_seg=3)
        scaler = FoldScaler.fit([ch0, ch1])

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
        scaler = FoldScaler.fit(charts)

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
            [ch], explicit_pair_indices=((0, 1), (2, 3)), explicit_signed_indices=(10,)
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
        ch_swap = _DummyChart(
            h_1p=ch.h_2p.copy(),
            h_2p=ch.h_1p.copy(),
            d_1p=ch.d_2p.copy(),
            d_2p=ch.d_1p.copy(),
            has_ev_1p=ch.has_ev_2p.copy(),
            has_ev_2p=ch.has_ev_1p.copy(),
            x_exp=x_swapped,
            subunit_segment_idx=ch.subunit_segment_idx.copy(),
            n_judged=ch.n_judged.copy(),
            duration_s=ch.duration_s.copy(),
            hcn_lane_s=ch.hcn_lane_s.copy(),
            is_rest=ch.is_rest.copy(),
            chart_total_judged=ch.chart_total_judged,
            labels=ch.labels,
        )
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
        scaler = FoldScaler.fit([ch])
        b_col, _, _ = scaler.collate([ch], collapse_to_segments=True)
        self.assertEqual(tuple(b_col.h_1p.shape), (1, 4, 16))


if __name__ == "__main__":
    unittest.main()
