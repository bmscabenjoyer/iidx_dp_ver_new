"""Offline unit tests for frozen single-hand player-observation probes."""

import tempfile
import unittest
from pathlib import Path

import torch

from iidx_dp.corpus import Corpus
from iidx_dp.eval_hand_probes import (
    build_hand_observation_probes,
    evaluate_hand_probes,
    evaluate_hand_probes_factorized,
    fit_train_center,
)
from iidx_dp.hand_model import HandModel
from iidx_dp.hand_readout import fit_hand_readout_from_corpus
from tests.test_pretrain import _write_synthetic_corpus


class TestHandProbes(unittest.TestCase):
    def test_probes_run_raw_centered_and_factorized(self):
        probes = build_hand_observation_probes()
        self.assertEqual(len(probes), 6)
        torch.manual_seed(0)
        model = HandModel(timing=True, transformer_layers=2).eval()
        raw = evaluate_hand_probes(model, axis="context")
        self.assertEqual(raw["total"], 6)
        self.assertFalse(raw["centered"])

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Corpus.open(_write_synthetic_corpus(Path(tmp)), allow_test=False)
            center = fit_train_center(model, corpus, axis="context", n_crops=6)
            cal = fit_hand_readout_from_corpus(model, corpus, layer="mid", mode="ms_rate_resid", n_crops=6)
        centered = evaluate_hand_probes(model, axis="context", center=center)
        self.assertTrue(centered["centered"])
        self.assertEqual(centered["total"], 6)
        fact = evaluate_hand_probes_factorized(model, cal, hold_weight=0.25)
        self.assertEqual(fact["total"], 6)
        self.assertEqual(fact["readout"], "ms_rate_resid")
        self.assertTrue(model.training is False)

    def test_evaluate_hand_probes_mid_axis(self):
        torch.manual_seed(0)
        h3_model = HandModel(timing=True, transformer_layers=2).eval()
        report = evaluate_hand_probes(h3_model, axis="mid")
        self.assertEqual(report["axis"], "mid")
        self.assertEqual(report["total"], 6)

        h2_model = HandModel(timing=True, transformer_layers=0).eval()
        with self.assertRaises(ValueError):
            evaluate_hand_probes(h2_model, axis="mid")


if __name__ == "__main__":
    unittest.main()
