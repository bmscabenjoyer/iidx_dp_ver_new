"""Fixed validation masks and reconstruction metrics on synthetic events."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from iidx_dp.corpus import Corpus
from iidx_dp.eval_hand import (
    evaluate, hold_validation_set, placement_metrics, timing_metrics, validation_set,
)
from iidx_dp.hand_model import HandModel
from tests.test_pretrain import _write_synthetic_corpus


class TestHandEvaluation(unittest.TestCase):
    def test_common_placement_set_and_model_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Corpus.open(_write_synthetic_corpus(Path(tmp)))
            h1 = validation_set(corpus, 5, False)
            h2 = validation_set(corpus, 5, True)
        for a, b in zip(h1, h2):
            np.testing.assert_array_equal(a.score_lanes, b.score_lanes)
            np.testing.assert_array_equal(a.tap_labels, b.tap_labels)
        model = HandModel(timing=True)
        result = evaluate(model, h2, 3)
        self.assertTrue(model.training)
        self.assertIsNone(result["irregular"])
        self.assertEqual(result["timing"]["uniform_mae_ms"], 0)
        self.assertIn("with_hold_empty", result)
        self.assertIn("with_hold_tap", result)
        self.assertIn("timing_k1", result)
        self.assertNotIn("timing", evaluate(model, h1, 2))
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Corpus.open(_write_synthetic_corpus(Path(tmp)))
            h_rows = hold_validation_set(corpus, 4)
        self.assertIsInstance(h_rows, list)
        if h_rows:
            res_h = evaluate(model, h1, 2, hold_rows=h_rows)
            self.assertIn("hold_val", res_h)
            self.assertGreater(res_h["hold_val"]["with_hold"]["rows"], 0)

    def test_exact_and_tied_ap_ignore_occupied_lanes(self):
        labels = np.zeros((2, 8), dtype=np.float32)
        labels[0, 0] = 1
        scores = np.full_like(labels, -1)
        scores[:, [0, 3]] = 1
        eligible = np.ones_like(labels, dtype=bool)
        eligible[:, 3] = False
        result = placement_metrics(scores, labels, eligible)
        self.assertAlmostEqual(result["scratch_ap"], 0.5)
        self.assertIsNone(result["key_ap"])
        self.assertEqual(result["exact"], 0.5)
        self.assertEqual(result["pred_zero"], 0.0)
        self.assertEqual(result["top1_hit"], 1.0)

    def test_pred_zero_and_hold_split_metrics(self):
        # Row 0: empty hold-only; Row 1: non-empty with lane 2 as highest negative logit.
        labels = np.zeros((2, 8), dtype=np.float32)
        labels[1, 2] = 1.0
        scores = np.full((2, 8), -2.0, dtype=np.float32)
        scores[1, 2] = -0.5
        eligible = np.ones((2, 8), dtype=bool)
        eligible[:, 1] = False
        result = placement_metrics(scores, labels, eligible)
        self.assertEqual(result["pred_zero"], 1.0)
        self.assertEqual(result["exact"], 0.5)
        self.assertEqual(result["exact_nonempty"], 0.5)
        self.assertEqual(result["top1_hit"], 1.0)

    def test_cumulative_time_error_excludes_right_anchor(self):
        target = np.array([0.125, 0.25, 0.125, 0.5])
        result = timing_metrics([(np.log(target), target, 400)])
        self.assertAlmostEqual(result["mae_ms"], 0)
        self.assertAlmostEqual(result["uniform_mae_ms"], (50 + 50 + 100) / 3)
        self.assertAlmostEqual(result["kl"], 0)
        self.assertGreater(result["uniform_kl"], 0)
