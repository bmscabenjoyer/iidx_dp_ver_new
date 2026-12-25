"""Offline unit tests for frozen single-hand player-observation probes."""

import tempfile
import unittest
from pathlib import Path

import torch

from iidx_dp.corpus import Corpus
from iidx_dp.eval_hand_probes import (
    build_hand_observation_probes,
    evaluate_hand_probes,
    fit_train_center,
)
from iidx_dp.hand_model import HandModel
from tests.test_pretrain import _write_synthetic_corpus


class TestHandProbes(unittest.TestCase):
    def test_probes_run_raw_and_train_centered(self):
        probes = build_hand_observation_probes()
        self.assertEqual(len(probes), 7)
        torch.manual_seed(0)
        model = HandModel(timing=True, transformer_layers=2).eval()
        raw = evaluate_hand_probes(model, axis="context")
        self.assertEqual(raw["total"], 7)
        self.assertFalse(raw["centered"])

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Corpus.open(_write_synthetic_corpus(Path(tmp)), allow_test=False)
            center = fit_train_center(model, corpus, axis="context", n_crops=6)
        centered = evaluate_hand_probes(model, axis="context", center=center)
        self.assertTrue(centered["centered"])
        self.assertEqual(centered["total"], 7)
        self.assertTrue(model.training is False)


if __name__ == "__main__":
    unittest.main()
