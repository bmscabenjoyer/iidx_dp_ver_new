"""Offline synthetic tests for the controlled two-hand coordination probes."""

import unittest

import torch

from iidx_dp.dp_model import DPFusionModel
from iidx_dp.dp_readout import (
    DPReadoutCalibrator,
    extract_dp_sequences,
)
from iidx_dp.eval_dp_probes import (
    build_dp_coordination_probes,
    evaluate_dp_probes,
)
from iidx_dp.hand_model import HandModel
from iidx_dp.hand_readout import HandReadoutCalibrator


def _build_calibrator(
    model: DPFusionModel, rows: list
) -> DPReadoutCalibrator:
    hands, coords = extract_dp_sequences(model, rows, coord_layer="mid")
    pair_seqs = []
    pair_inputs = []
    for (seq_1p, seq_2p), row in zip(hands, rows):
        if len(seq_1p):
            pair_seqs.append(seq_1p)
            pair_inputs.append(row.hand_1p)
        if len(seq_2p):
            pair_seqs.append(seq_2p)
            pair_inputs.append(row.hand_2p)
    hand_cal = HandReadoutCalibrator.fit(pair_seqs, pair_inputs)
    return DPReadoutCalibrator.fit(
        hands, coords, rows, hand_calibrator=hand_cal, coord_layer="mid"
    )


class TestDPProbes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self) -> None:
        torch.manual_seed(42)
        encoder = HandModel(timing=True, channels=16, transformer_layers=2)
        self.model = DPFusionModel(
            encoder,
            d_model=24,
            n_layers=2,
            heads=4,
            dropout=0.0,
            freeze_hand_encoder=True,
        )
        self.probes = build_dp_coordination_probes()
        self.rows = [
            row
            for probe in self.probes
            for row in (probe.anchor, probe.positive, probe.negative)
        ]
        self.calibrator = _build_calibrator(self.model, self.rows)

    def test_builds_five_valid_probes(self) -> None:
        self.assertEqual(len(self.probes), 5)
        for probe in self.probes:
            self.assertTrue(probe.name)
            for row in (probe.anchor, probe.positive, probe.negative):
                self.assertGreater(len(row.hand_1p.taps), 0, probe.name)
                self.assertGreater(len(row.hand_2p.taps), 0, probe.name)
                self.assertEqual(
                    row.opp_hold_1p.shape[0], len(row.hand_1p.taps)
                )
                self.assertEqual(
                    row.opp_hold_2p.shape[0], len(row.hand_2p.taps)
                )

    def test_evaluates_all_modes_with_mirror_invariance(self) -> None:
        report = evaluate_dp_probes(self.model, self.calibrator)
        self.assertEqual(
            set(report),
            {"hand_pattern", "dp_coord", "dp_explicit", "factorized"},
        )
        for mode, result in report.items():
            self.assertEqual(result["total"], 5, mode)
            self.assertEqual(len(result["probes"]), 5, mode)
            self.assertGreaterEqual(result["mirror_min_cos"], 0.9999, mode)

    def test_matched_hand_control_and_explicit_coordination(self) -> None:
        report = evaluate_dp_probes(self.model, self.calibrator)
        hand_probe = next(
            p for p in report["hand_pattern"]["probes"]
            if p["probe"] == "sync_vs_alternation_matched_1h"
        )
        explicit_probe = next(
            p for p in report["dp_explicit"]["probes"]
            if p["probe"] == "sync_vs_alternation_matched_1h"
        )
        self.assertAlmostEqual(hand_probe["margin"], 0.0, places=5)
        self.assertGreater(explicit_probe["margin"], 0.0)
        self.assertTrue(explicit_probe["passed"])

    def test_preserves_model_training_state(self) -> None:
        self.model.train()
        evaluate_dp_probes(self.model, self.calibrator)
        self.assertTrue(self.model.training)
        self.assertFalse(self.model.hand_encoder.training)

        self.model.eval()
        evaluate_dp_probes(self.model, self.calibrator)
        self.assertFalse(self.model.training)
        self.assertFalse(self.model.hand_encoder.training)


if __name__ == "__main__":
    unittest.main()
