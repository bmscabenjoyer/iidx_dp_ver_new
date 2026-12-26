"""Offline two-hand reconstruction and CPU checkpoint checks."""

import io
import json
import math
import tempfile
import unittest
import warnings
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


def _assert_finite_metrics(test: unittest.TestCase, records: list[dict]) -> None:
    def check(value: object) -> None:
        if isinstance(value, float):
            test.assertTrue(math.isfinite(value), value)
        elif isinstance(value, dict):
            for item in value.values():
                check(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                check(item)

    test.assertTrue(records)
    for record in records:
        check(record)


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
        fingerprint = Corpus.open(self.corpus, allow_test=False).fingerprint
        torch.manual_seed(42)
        encoder = HandModel(timing=True, transformer_layers=2, dropout=0.1)
        self.h3 = self.root / "h3.pt"
        config = {
            "variant": "H3", "transformer_layers": 2, "dropout": 0.1,
            "fingerprint": fingerprint,
        }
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
            self.assertEqual(
                result["hold_val"].keys(),
                {"placement", "with_hold", "with_hold_empty", "with_hold_tap", "with_opp_hold"},
            )
            self.assertGreater(result["hold_val"]["placement"]["rows"], 0)
            self.assertGreater(result["hold_val"]["with_opp_hold"]["rows"], 0)

        # Tap-only target against continuously held opposite hand must still populate hold_val.
        t_crop = crop(100, 200, 300, 400)
        o_crop = crop()
        o_crop.active_hold_at_start[2, 0] = 1
        opp_only = [mask_dp(t_crop, o_crop, target_side=0, task="placement",
                            mask=np.array([False, True, True, False]))]
        dp_rep = evaluate_dp(model, rows, 2, hold_rows=opp_only)
        h3_rep = evaluate_frozen_h3_baseline(model.hand_encoder, rows, 2, hold_rows=opp_only)
        for res in (dp_rep, h3_rep):
            self.assertIsNone(res["hold_val"]["with_hold"])
            self.assertEqual(res["hold_val"]["placement"]["rows"], 2)
            self.assertEqual(res["hold_val"]["with_opp_hold"]["rows"], 2)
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

    def train_bf16(self, name: str, steps: int, *extra: str) -> list[dict]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            records = self.train(name, steps, "--amp", "bf16", *extra)
        self.assertTrue(
            any(
                issubclass(w.category, RuntimeWarning) and "bf16" in str(w.message)
                for w in caught
            ),
            [str(w.message) for w in caught],
        )
        return records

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

    def test_fingerprint_and_checkpoint_collision_guards(self) -> None:
        bad_h3 = self.root / "bad_h3.pt"
        state = torch.load(self.h3, map_location="cpu", weights_only=True)
        state["config"]["fingerprint"] = "deadbeef"
        torch.save(state, bad_h3)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            main([
                "--corpus", str(self.corpus), "--device", "cpu",
                "--h3-checkpoint", str(bad_h3), "--out-dir", str(self.root / "bad_out"),
                "--steps", "1", "--batch-size", "2", "--val-crops", "1",
            ])

        collide_dir = self.root / "collide"
        collide_dir.mkdir()
        best_in = collide_dir / "best.pt"
        best_in.write_bytes(self.h3.read_bytes())
        with self.assertRaisesRegex(ValueError, "overwrite"):
            main([
                "--corpus", str(self.corpus), "--device", "cpu",
                "--h3-checkpoint", str(best_in), "--out-dir", str(collide_dir),
                "--steps", "1", "--batch-size", "2", "--val-crops", "1",
            ])

        stale_dir = self.root / "stale"
        stale_dir.mkdir()
        (stale_dir / "best.pt").write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            main([
                "--corpus", str(self.corpus), "--device", "cpu",
                "--h3-checkpoint", str(self.h3), "--out-dir", str(stale_dir),
                "--steps", "1", "--batch-size", "2", "--val-crops", "1",
            ])

    def test_amp_bf16_cpu_finite_and_resume_bit_identical(self) -> None:
        full = self.train_bf16("bf16-full", 4)
        self.train_bf16("bf16-paused", 2)
        checkpoint = self.root / "bf16-paused" / "latest.pt"
        resumed = self.train_bf16("bf16-paused", 4, "--resume", str(checkpoint))
        _assert_finite_metrics(self, full)
        _assert_finite_metrics(self, resumed)
        self.assertEqual(full[-1], resumed[-1])
        expected = torch.load(
            self.root / "bf16-full" / "latest.pt", weights_only=True
        )
        actual = torch.load(checkpoint, weights_only=True)
        self.assertEqual(expected["config"]["amp"], "bf16")
        self.assertEqual(expected["rng"], actual["rng"])
        for key in ("model", "optimizer", "torch_rng"):
            torch.testing.assert_close(expected[key], actual[key], atol=0, rtol=0)

    def test_amp_fp16_cpu_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fp16"):
            self.train("fp16", 1, "--amp", "fp16")

    def test_resume_rejects_amp_mismatch_and_eval_only_accepts_legacy_checkpoint(
        self,
    ) -> None:
        self.train("legacy-source", 1)
        state = torch.load(
            self.root / "legacy-source" / "latest.pt", weights_only=True
        )
        state["config"].pop("amp")
        state["config"].pop("amp_precision")
        legacy_dir = self.root / "legacy"
        legacy_dir.mkdir()
        legacy = legacy_dir / "latest.pt"
        torch.save(state, legacy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                self.train(
                    "legacy", 2, "--resume", str(legacy), "--amp", "bf16"
                )
        # Simulated CUDA FP16 --amp auto checkpoint must not silently resume as CPU fp32.
        state_auto = torch.load(
            self.root / "legacy-source" / "latest.pt", weights_only=True
        )
        state_auto["config"]["amp"] = "auto"
        state_auto["config"]["amp_precision"] = "fp16"
        auto_dir = self.root / "auto-fp16"
        auto_dir.mkdir()
        auto_ckpt = auto_dir / "latest.pt"
        torch.save(state_auto, auto_ckpt)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.train("auto-fp16", 2, "--resume", str(auto_ckpt), "--amp", "auto")
        evaluated = self.train_bf16(
            "legacy", 1, "--resume", str(legacy), "--eval-only"
        )
        _assert_finite_metrics(self, evaluated)
        self.assertIn("val", evaluated[-1])
