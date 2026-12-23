"""Offline synthetic unit tests for iidx_dp.calibration."""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from iidx_dp.calibration import AxisCenterCalibrator, MeanCenterTransform
from iidx_dp.descriptors import l2_normalize
from iidx_dp.eval_retrieval import build_synthetic_triplets
from iidx_dp.time_grid import mirror_sample


def _mean_offdiag_cosine(vectors: np.ndarray) -> float:
    normed = l2_normalize(vectors).astype(np.float64)
    sims = normed @ normed.T
    mask = ~np.eye(len(normed), dtype=bool)
    return float(sims[mask].mean())


class TestMeanCenterCalibration(unittest.TestCase):
    def test_fit_transform_validation_and_unit_norm(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.normal(loc=5.0, scale=0.5, size=(64, 12)).astype(np.float32)

        tr = MeanCenterTransform.fit(x)
        self.assertEqual(tr.dim, 12)
        self.assertEqual(tr.mean.dtype, np.float32)

        out = tr.transform(x[:10])
        self.assertEqual(out.shape, (10, 12))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)

        for bad in (np.nan, np.inf, -np.inf):
            x_bad = x.copy()
            x_bad[0, 0] = bad
            with self.assertRaises(ValueError):
                MeanCenterTransform.fit(x_bad)
            with self.assertRaises(ValueError):
                tr.transform(x_bad[:4])

        with self.assertRaises(ValueError):
            tr.transform(x[:4, :6])
        with self.assertRaises(ValueError):
            tr.transform(np.zeros((0, 12), dtype=np.float32))
        with self.assertRaises(ValueError):
            MeanCenterTransform.fit(np.zeros((0, 12), dtype=np.float32))
        with self.assertRaises(ValueError):
            MeanCenterTransform.fit(np.zeros(12, dtype=np.float32))

    def test_removes_cone_anisotropy_and_widens_margin(self) -> None:
        rng = np.random.default_rng(7)
        n, dim = 400, 16
        mu = np.zeros(dim, dtype=np.float64)
        mu[0] = 35.0
        labels = np.arange(n) % 2
        delta = rng.normal(scale=0.4, size=(n, dim))
        delta[:, 1] += np.where(labels == 0, -1.0, 1.0)
        x = mu + delta

        raw = l2_normalize(x)
        self.assertGreater(_mean_offdiag_cosine(raw), 0.95)

        centered = MeanCenterTransform.fit(x).transform(x)
        self.assertLess(abs(_mean_offdiag_cosine(centered)), 0.05)

        same = labels[:, None] == labels[None, :]
        offdiag = ~np.eye(n, dtype=bool)
        raw_sims = raw @ raw.T
        cen_sims = centered @ centered.T
        raw_gap = float(raw_sims[same & offdiag].mean() - raw_sims[~same & offdiag].mean())
        cen_gap = float(cen_sims[same & offdiag].mean() - cen_sims[~same & offdiag].mean())
        self.assertGreater(cen_gap, raw_gap + 0.1)

    def test_save_load_roundtrip_pickle_free(self) -> None:
        rng = np.random.default_rng(42)
        raw_axes = {
            "one_hand": {"local_cnn": rng.normal(loc=2.0, size=(32, 8)).astype(np.float32)},
            "two_hand": {
                "local_cnn": rng.normal(loc=1.5, size=(32, 16)).astype(np.float32),
                "context_tr": rng.normal(loc=0.8, size=(32, 12)).astype(np.float32),
            },
        }
        cal = AxisCenterCalibrator.fit(raw_axes)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "axis_calibrator.npz"
            cal.save(path)
            self.assertTrue(path.is_file())
            reloaded = AxisCenterCalibrator.load(path)

        np.testing.assert_array_equal(cal.one_hand_local.mean, reloaded.one_hand_local.mean)
        np.testing.assert_array_equal(cal.two_hand_local.mean, reloaded.two_hand_local.mean)
        np.testing.assert_array_equal(cal.two_hand_context.mean, reloaded.two_hand_context.mean)

        q1 = rng.normal(size=(5, 8)).astype(np.float32)
        np.testing.assert_array_equal(
            cal.one_hand_local.transform(q1), reloaded.one_hand_local.transform(q1)
        )

    def test_missing_axis_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AxisCenterCalibrator.fit({"one_hand": {}, "two_hand": {}})

    @unittest.skipIf(torch is None, "torch optional dependency not installed")
    def test_encoder_mirror_invariance_and_1h_independence_with_calibrator(self) -> None:
        from iidx_dp.model import (
            DPChartEncoder,
            ModelConfig,
            encode_passages_multi_axis,
            encode_passages_raw_axes,
        )

        torch.manual_seed(0)
        cfg = ModelConfig(d_hand=16, d_model=32, n_layers=1, n_heads=2, dropout=0.0)
        model = DPChartEncoder(cfg)
        model.eval()

        triplets = build_synthetic_triplets()
        fit_samples = [t.anchor for t in triplets] + [t.negative for t in triplets]
        raw_fit = encode_passages_raw_axes(
            model, fit_samples, include_explicit=False, stack_both_1h=True
        )
        cal = AxisCenterCalibrator.fit(raw_fit)

        # 1. Exact 1P<->2P swap/mirror invariance on calibrated 2H axes.
        s_asym = next(t.anchor for t in triplets if t.name == "2h_mirror_1p2p_exact")
        s_mir = mirror_sample(s_asym)
        enc_mir = encode_passages_multi_axis(
            model, [s_asym, s_mir], calibrator=cal, include_explicit=False
        )
        for axis in ("local_cnn", "context_tr"):
            cos = float(np.dot(enc_mir["two_hand"][axis][0], enc_mir["two_hand"][axis][1]))
            self.assertAlmostEqual(cos, 1.0, places=5, msg=f"2H {axis} broke mirror invariance")

        # 2. Strict 1H independence from 2P mutations after centering.
        mutated_2p = np.zeros_like(s_asym.hand_2p)
        mutated_2p[::3, 1, 0] = 1.0
        s_mut = dataclasses.replace(s_asym, hand_2p=mutated_2p)
        enc_1h = encode_passages_multi_axis(
            model, [s_asym, s_mut], calibrator=cal, include_explicit=False
        )
        np.testing.assert_allclose(
            enc_1h["one_hand"]["local_cnn"][0],
            enc_1h["one_hand"]["local_cnn"][1],
            atol=1e-6,
        )

        # 3. Consistency between encode_passages_multi_axis and raw + MeanCenterTransform.
        raw_pair = encode_passages_raw_axes(
            model, [s_asym, s_mir], include_explicit=False, stack_both_1h=False
        )
        np.testing.assert_allclose(
            enc_mir["one_hand"]["local_cnn"],
            cal.one_hand_local.transform(raw_pair["one_hand"]["local_cnn"]),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            enc_mir["two_hand"]["local_cnn"],
            cal.two_hand_local.transform(raw_pair["two_hand"]["local_cnn"]),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            enc_mir["two_hand"]["context_tr"],
            cal.two_hand_context.transform(raw_pair["two_hand"]["context_tr"]),
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
