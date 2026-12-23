"""Offline synthetic unit tests for iidx_dp.masking."""

from __future__ import annotations

import unittest

import numpy as np

from iidx_dp.masking import SpanMaskConfig, apply_pre_cnn_mask_np, sample_span_masks


class TestMasking(unittest.TestCase):
    def test_span_masks_respect_ratio_and_mixed_joint_single_hand(self) -> None:
        rng = np.random.default_rng(123)
        cfg = SpanMaskConfig(mask_ratio=0.35, min_span_frames=40, max_span_frames=120, joint_prob=0.70)
        joint_frames = 0
        single_frames = 0
        coverages = []
        for _ in range(30):
            m1, m2 = sample_span_masks(1600, rng, cfg)
            self.assertEqual(m1.shape, (1600,))
            self.assertEqual(m2.shape, (1600,))
            coverages.append(0.5 * (m1.mean() + m2.mean()))
            joint_frames += int((m1 & m2).sum())
            single_frames += int((m1 ^ m2).sum())

        mean_cov = float(np.mean(coverages))
        self.assertGreater(mean_cov, 0.30)
        self.assertLess(mean_cov, 0.55)
        self.assertGreater(joint_frames, 0)
        self.assertGreater(single_frames, 0)

    def test_pre_cnn_mask_target_hiding_invariance(self) -> None:
        rng = np.random.default_rng(7)
        h1 = rng.random((4, 160, 72), dtype=np.float32)
        h2 = rng.random((4, 160, 72), dtype=np.float32)
        m1 = np.zeros((4, 160), dtype=bool)
        m2 = np.zeros((4, 160), dtype=bool)
        m1[:, 40:90] = True
        m2[:, 60:110] = True

        out1_a, out2_a = apply_pre_cnn_mask_np(h1, h2, m1, m2)
        # Mutate ONLY masked target entries arbitrarily.
        h1_mut = h1.copy()
        h2_mut = h2.copy()
        h1_mut[m1] = 999.0
        h2_mut[m2] = -777.0
        out1_b, out2_b = apply_pre_cnn_mask_np(h1_mut, h2_mut, m1, m2)

        np.testing.assert_array_equal(out1_a, out1_b)
        np.testing.assert_array_equal(out2_a, out2_b)
        self.assertTrue(np.all(out1_a[m1] == 0.0))
        self.assertTrue(np.all(out2_a[m2] == 0.0))


if __name__ == "__main__":
    unittest.main()
