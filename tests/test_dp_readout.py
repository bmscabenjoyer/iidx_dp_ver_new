"""Offline synthetic checks for mirror-invariant DP retrieval."""

from pathlib import Path
from tempfile import TemporaryDirectory
import math
import unittest
from unittest.mock import Mock, call

import numpy as np
import pandas as pd
import torch

from iidx_dp.corpus import RAW_DP_LANES, TAP, ChartEvents, Corpus
from iidx_dp.dp_masking import swap_dp_inputs
from iidx_dp.dp_model import DPFusionModel, collate_dp_inputs
from iidx_dp.dp_readout import (
    DEFAULT_DP_WEIGHTS,
    DP_COORD_LAYERS,
    DP_EXPLICIT_DIM,
    DPReadoutCalibrator,
    _group_features,
    _pool_hand_seq,
    dp_explicit_features,
    extract_dp_sequences,
    factorized_dp_similarity,
    fit_dp_readout_from_corpus,
    grouped_event_log_rate,
)
from iidx_dp.hand_model import HandModel
from iidx_dp.hand_readout import HandReadoutCalibrator
from tests.test_dp_model import crop, unmasked


class DPReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self) -> None:
        torch.manual_seed(42)
        encoder = HandModel(timing=True, channels=16, transformer_layers=2)
        self.model = DPFusionModel(encoder, d_model=24, heads=4)
        self.sync = unmasked(crop(0, 200, 400), crop(0, 200, 400))
        self.alt = unmasked(crop(0, 200, 400), crop(100, 300, 500))
        self.solo = unmasked(crop(0, 200, 400), crop())
        self.empty = unmasked(crop(), crop())
        left, right = crop(0, 200, 400), crop(100, 300)
        left.holds[0, 7, 2] = 1
        left.holds[1:, 7, 0] = 1
        left.holds[2, 7, 4] = 1
        right.holds[0, 6, 3] = 1
        right.holds[1, 6, [1, 4]] = 1
        self.held = unmasked(left, right)
        self.rows = [self.sync, self.alt, self.held, self.solo]

    def fit(self, layer: str = "mid") -> DPReadoutCalibrator:
        hands, coords = extract_dp_sequences(self.model, self.rows, coord_layer=layer)
        cal = HandReadoutCalibrator.fit(
            [a for a, _ in hands], [row.hand_1p for row in self.rows]
        )
        return DPReadoutCalibrator.fit(
            hands, coords, self.rows, hand_calibrator=cal, coord_layer=layer
        )

    def test_event_features(self) -> None:
        sync, alt, held, solo = map(dp_explicit_features, self.rows)
        self.assertEqual(sync.shape, (DP_EXPLICIT_DIM,))
        self.assertEqual(sync.dtype, np.float32)
        np.testing.assert_allclose(sync[16:], [0, 0, 1, 1, 0, 1, np.log1p(5), 0])
        np.testing.assert_allclose(alt[16:], [0, 0, 0, 0, 1, 1, np.log1p(10), 0])
        np.testing.assert_allclose(held[16:18], [3 / 5, 3 / 5])
        np.testing.assert_array_equal(solo[18:22], 0)
        np.testing.assert_array_equal(dp_explicit_features(self.empty), 0)

    def test_group_rate_uses_shared_250ms_floor(self) -> None:
        times_ms = np.array([0.0, 10.0])
        self.assertTrue(
            math.isclose(
                grouped_event_log_rate(times_ms),
                math.log1p(4.0),
                rel_tol=1e-12,
            )
        )
        self.assertEqual(grouped_event_log_rate(np.array([0.0, 0.5])), 0.0)
        for row in self.rows:
            all_times = np.concatenate(
                (
                    row.hand_1p.visible_times_ms,
                    row.hand_2p.visible_times_ms,
                )
            ).astype(np.float64)
            self.assertEqual(
                _group_features(row.hand_1p, row.hand_2p)[1],
                grouped_event_log_rate(all_times),
            )
        with self.assertRaises(ValueError):
            grouped_event_log_rate(np.array([0.0, np.nan]))

    def test_sync_boundaries_and_grouped_scratches(self) -> None:
        a, b = crop(0, 100, 200, 300), crop(0.5, 101, 218, 319)
        a.taps[0, 0] = b.taps[0, 0] = 1
        row = unmasked(a, b)
        f = dp_explicit_features(row)
        np.testing.assert_array_equal(f, dp_explicit_features(swap_dp_inputs(row)))
        np.testing.assert_allclose(
            f[18:], [0.75, 0.25, 5 / 6, 1, np.log1p(6 / 0.319), 0.25 + 0.5 / 7]
        )

    def test_swap_invariance(self) -> None:
        rows = self.rows + [swap_dp_inputs(self.solo), self.empty]
        swapped = list(map(swap_dp_inputs, rows))
        for row, other in zip(rows, swapped):
            np.testing.assert_array_equal(
                dp_explicit_features(row), dp_explicit_features(other)
            )
        for layer in DP_COORD_LAYERS:
            cal = self.fit(layer)
            hands, coords = extract_dp_sequences(self.model, rows, coord_layer=layer)
            axes = cal.transform(hands, coords, rows)
            reversed_axes = cal.transform(
                [(b, a) for a, b in hands], [(b, a) for a, b in coords], swapped
            )
            mirror = cal.transform(
                *extract_dp_sequences(self.model, swapped, coord_layer=layer), swapped
            )
            self.assertEqual(axes.keys(), DEFAULT_DP_WEIGHTS.keys())
            for key, x in axes.items():
                np.testing.assert_array_equal(x, reversed_axes[key])
                self.assertEqual(x.dtype, np.float32)
                self.assertTrue(np.isfinite(x).all())
                np.testing.assert_allclose(x, mirror[key], atol=1e-5, rtol=0)
                # The silent pair has no pattern direction.
                end = -1 if key == "hand_pattern" else None
                cosine = (x[:end] * mirror[key][:end]).sum(axis=1)
                self.assertTrue(np.all(cosine >= 0.99999), key)
            np.testing.assert_array_equal(axes["hand_pattern"][-1], 0)
            scores = factorized_dp_similarity(axes, mirror)
            self.assertEqual(scores.dtype, np.float32)
            baseline = factorized_dp_similarity(axes, axes)
            np.testing.assert_allclose(scores, baseline, atol=1e-5, rtol=0)
            np.testing.assert_array_equal(
                baseline, factorized_dp_similarity(reversed_axes, axes)
            )
            self.assertTrue(np.all(scores.diagonal()[:-1] >= 0.99999))

    @torch.inference_mode()
    def test_extraction_layers_lengths_and_mode(self) -> None:
        batch = collate_dp_inputs([self.held])
        self.model.eval()
        mid = self.model.hand_encoder(batch.hand_1p).mid
        out = self.model(batch)
        self.model.train()
        for layer, expected in (("mid", out.mid_1p), ("final", out.h_1p)):
            hands, coords = extract_dp_sequences(
                self.model, [self.held, self.empty], coord_layer=layer, batch_size=1
            )
            self.assertTrue(self.model.training)
            self.assertFalse(self.model.hand_encoder.training)
            np.testing.assert_array_equal(hands[0][0], mid[0].numpy())
            np.testing.assert_array_equal(coords[0][0], expected[0].numpy())
            for pairs, width in ((hands, 16), (coords, 24)):
                self.assertEqual(pairs[0][1].shape, (2, width))
                for seq in pairs[1]:
                    self.assertEqual(seq.shape, (0, width))
                    self.assertEqual(seq.dtype, np.float32)
        with self.assertRaises(ValueError):
            extract_dp_sequences(self.model, self.rows, coord_layer="other")

    def test_pooling(self) -> None:
        seq = np.array([[1], [4], [2]], dtype=np.float32)
        np.testing.assert_array_equal(_pool_hand_seq(seq[:0]), [0, 0, 0])
        np.testing.assert_array_equal(_pool_hand_seq(seq[:1]), [1, 0, 0])
        np.testing.assert_allclose(_pool_hand_seq(seq), [7 / 3, seq.std(), 2.5])

    def test_pickle_free_roundtrip(self) -> None:
        cal = self.fit("final")
        sequences = extract_dp_sequences(self.model, self.rows, coord_layer="final")
        args = (*sequences, self.rows)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dp.npz"
            cal.save(path)
            with np.load(path, allow_pickle=False) as data:
                self.assertTrue(all(not a.dtype.hasobject for a in data.values()))
            restored = DPReadoutCalibrator.load(path)
        self.assertEqual(restored.coord_layer, "final")
        actual = restored.transform(*args)
        for key, expected in cal.transform(*args).items():
            np.testing.assert_array_equal(actual[key], expected)

    def test_train_positions(self) -> None:
        corpus = Mock(spec=Corpus)
        corpus.table.return_value = pd.DataFrame(
            {"source": ["iidx_dp", "bms_delta", "iidx_dp"], "level": [9, 11, 12]},
            index=[102, 100, 101],
        )
        corpus.chart_indices.return_value = np.array([3, 8, 7])
        lanes = np.zeros((4, RAW_DP_LANES), dtype=np.uint8)
        lanes[:, 1] = TAP
        times = np.arange(4) * 100.0
        corpus.events.return_value = ChartEvents(
            "syn", lanes, times, times / 400, np.array([0.0]), np.array([150.0]),
            np.zeros(RAW_DP_LANES, dtype=np.uint8),
        )
        cal = fit_dp_readout_from_corpus(self.model, corpus, n_crops=3)
        corpus.table.assert_called_once_with("train")
        corpus.chart_indices.assert_called_once_with("train")
        self.assertEqual(corpus.events.call_args_list, [call(7)] * 3)
        self.assertEqual(cal.hand_calibrator.layer, "mid")
        self.assertEqual(cal.hand_calibrator.mode, "ms_rate_resid")
        self.assertEqual(cal.hand_calibrator.lane_mean[1], 1.0)

    def test_weights(self) -> None:
        q = {"a": np.array([[2, 0]]), "b": np.array([[0, 2]])}
        c = {"a": np.eye(2), "b": np.eye(2)}
        scores = factorized_dp_similarity(q, c, weights={"a": 3, "b": 1})
        np.testing.assert_array_equal(scores, [[0.75, 0.25]])
        for bad in ({}, {"a": 0}, {"a": -1, "b": 2}, {"c": 1}, {"b": np.nan}):
            with self.assertRaises(ValueError):
                factorized_dp_similarity(q, c, weights=bad)


if __name__ == "__main__":
    unittest.main()
