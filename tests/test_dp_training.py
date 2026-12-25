"""Offline two-hand reconstruction and CPU checkpoint checks."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from iidx_dp.corpus import Corpus
from iidx_dp.dp_masking import mask_dp
from iidx_dp.dp_model import DPFusionModel, collate_dp_inputs, load_frozen_h3
from iidx_dp.eval_dp import (
    dp_async_validation_set, dp_hold_validation_set, dp_loss, dp_validation_set,
    evaluate_dp, evaluate_frozen_h3_baseline,
)
from iidx_dp.hand_model import HandModel
from iidx_dp.pretrain_dp import main
from tests.test_corpus import _write_synthetic_corpus
from tests.test_dp_model import crop
from tests.test_dp_sampling import _async_chart, _sync_chart


class TestDPTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        charts = []
        for split in ("train", "val"):
            charts.append(_sync_chart(split + "_sync", has_holds=True, split=split))
            asynchronous = _async_chart(split + "_async")
            asynchronous[0]["split"] = split
            charts.append(asynchronous)
        self.corpus = _write_synthetic_corpus(self.root / "corpus", charts)
        torch.manual_seed(42)
        encoder = HandModel(timing=True, transformer_layers=2, dropout=0.1)
        self.h3 = self.root / "h3.pt"
        config = {"variant": "H3", "transformer_layers": 2, "dropout": 0.1}
        torch.save({"model": encoder.state_dict(), "config": config}, self.h3)

    def model(self) -> DPFusionModel:
        encoder, _ = load_frozen_h3(self.h3)
        return DPFusionModel(encoder, d_model=24, n_layers=2, heads=4)

    def test_mixed_loss_updates_only_fusion(self) -> None:
        model = self.model().eval()
        hands = (crop(0, 80, 200, 330, 400), crop(10, 200, 240))
        masks = (np.array([False, True, True, False, False]), np.array([False, True, False]))
        rows = [
            mask_dp(*hands, target_side=side, task=task, mask=masks[side])
            for task in ("placement", "timing") for side in (0, 1)
        ]
        output = model(collate_dp_inputs([ex.inputs for ex in rows]))
        for weight in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                dp_loss(output, rows, timing_weight=weight)
        for invalid in (replace(rows[0], target_side=-1), replace(rows[0], target_hand=None)):
            with self.assertRaises(ValueError):
                dp_loss(output, [invalid])
        loss = dp_loss(output, rows)
        self.assertTrue(torch.isfinite(loss))
        report = evaluate_dp(model, rows, len(rows))
        expected = 0.5 * (report["placement"]["loss"] + 10 * report["timing"]["kl"])
        self.assertAlmostEqual(loss.item(), expected, places=5)
        loss.backward()
        for parameter in model.hand_encoder.parameters():
            self.assertFalse(parameter.requires_grad)
            self.assertIsNone(parameter.grad)
        for parameter in model.parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        for head in (model.tap_head, model.gap_head[-1]):
            self.assertGreater(head.weight.grad.abs().sum().item(), 0)

    def test_matching_diagnostics_and_modes(self) -> None:
        model = self.model()
        corpus = Corpus.open(self.corpus, allow_test=False)
        rows = dp_validation_set(corpus, 3)
        subsets = {
            "hold_rows": dp_hold_validation_set(corpus, 2),
            "async_rows": dp_async_validation_set(corpus, 2),
        }
        report = evaluate_dp(model, rows, 2, **subsets)
        self.assertTrue(model.training)
        self.assertFalse(model.hand_encoder.training)
        baseline = evaluate_frozen_h3_baseline(model.hand_encoder, rows, 2, **subsets)
        self.assertFalse(model.hand_encoder.training)
        self.assertEqual(report.keys(), baseline.keys())
        keys = {"placement", "timing", "irregular", "timing_k1"}
        self.assertTrue(keys | {"hold_val", "async_val"} <= report.keys())
        for result in (report, baseline):
            self.assertEqual(result["async_val"].keys(), keys)
            self.assertGreater(result["hold_val"]["with_hold"]["rows"], 0)
        for key in ("placement", "timing"):
            self.assertEqual(report[key]["rows"], baseline[key]["rows"])
        model.eval()
        evaluate_dp(model, rows, 2)
        self.assertFalse(model.training)

    def train(self, name: str, steps: int, *extra: str) -> list[dict]:
        path = self.root / name
        with redirect_stdout(io.StringIO()):
            main([
                "--corpus", str(self.corpus), "--device", "cpu",
                "--h3-checkpoint", str(self.h3), "--out-dir", str(path),
                "--d-model", "24", "--n-layers", "2", "--heads", "4",
                "--dropout", "0.1", "--batch-size", "4", "--val-crops", "3",
                "--hold-val-crops", "2", "--async-val-crops", "2",
                "--warmup-steps", "1", "--schedule-steps", "4",
                "--steps", str(steps), *extra,
            ])
        return [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]

    def test_resume_matches_continuous_training(self) -> None:
        full = self.train("full", 4)
        self.train("paused", 2)
        checkpoint = self.root / "paused" / "latest.pt"
        resumed = self.train("paused", 4, "--resume", str(checkpoint))
        self.assertEqual(full[-1], resumed[-1])
        self.assertEqual([r["step"] for r in resumed if "frozen_h3_baseline" in r], [0])
        expected = torch.load(self.root / "full" / "latest.pt", weights_only=True)
        actual = torch.load(checkpoint, weights_only=True)
        self.assertEqual(expected["rng"], actual["rng"])
        for key in ("model", "optimizer", "torch_rng"):
            torch.testing.assert_close(expected[key], actual[key], atol=0, rtol=0)
        for flag in ("--async-val-crops", "--schedule-steps"):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                self.train("paused", 5, "--resume", str(checkpoint), flag, "5")

    def test_eval_only_preserves_checkpoints(self) -> None:
        records = self.train("run", 2)
        latest = self.root / "run" / "latest.pt"
        paths = (latest, latest.with_name("best.pt"))
        before = [(p.stat().st_mtime_ns, p.read_bytes()) for p in paths]
        report = self.train(
            "run", 2, "--resume", str(latest), "--eval-only", "--schedule-steps", "8"
        )[-1]
        self.assertEqual(before, [(p.stat().st_mtime_ns, p.read_bytes()) for p in paths])
        self.assertEqual(report.pop("frozen_h3_baseline"), records[0]["frozen_h3_baseline"])
        self.assertEqual(report, records[-1])
