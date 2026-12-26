"""End-to-end CPU checkpoint checks on a temporary synthetic corpus."""

import io
import json
import math
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from iidx_dp.hand_masking import HandExample, TimingSpan
from iidx_dp.hand_objectives import placement_loss, timing_loss
from iidx_dp.pretrain_hand import main
from tests.test_pretrain import _write_synthetic_corpus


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


class TestHandObjectiveDtypes(unittest.TestCase):
    def test_losses_return_finite_float32_with_masked_lanes(self) -> None:
        labels = torch.zeros((2, 4, 8), dtype=torch.float32)
        labels[0, 0, 0] = 1.0
        labels[0, 1, 2] = 1.0
        labels[1, 0, 4] = 1.0
        # Masked lanes carry target weight that must be ignored.
        labels[0, 0, 6] = 1.0
        labels[1, 3, 7] = 1.0
        eligible = torch.ones((2, 4, 8), dtype=torch.bool)
        eligible[..., 5:] = False
        eligible[0, 2, :] = False
        eligible[1, 3, :] = False
        placement_logits = torch.tensor(
            [
                [[0.5, -1.0, 2.0, -0.5, 1.5, -2.0, 0.25, 0.75]],
                [[1.0, 0.25, -2.0, 0.75, -0.5, 1.0, -1.5, 2.0]],
            ],
            dtype=torch.float32,
        ).expand(2, 4, 8).clone()
        timing_logits = torch.tensor(
            [[0.5, -1.0, 2.0, -0.5], [1.0, 0.25, -2.0, 0.75]],
            dtype=torch.float32,
        )
        empty = HandExample(
            inputs=None,
            tap_labels=np.zeros((0, 8), dtype=np.float32),
            score_lanes=np.zeros((0, 8), dtype=bool),
            spans=(),
        )
        examples = [
            HandExample(
                inputs=empty.inputs,
                tap_labels=empty.tap_labels,
                score_lanes=empty.score_lanes,
                spans=(TimingSpan(
                    left=0, duration_ms=300.0,
                    shares=np.array([0.25, 0.25, 0.5], dtype=np.float32),
                ),),
            ),
            HandExample(
                inputs=empty.inputs,
                tap_labels=empty.tap_labels,
                score_lanes=empty.score_lanes,
                spans=(TimingSpan(
                    left=1, duration_ms=200.0,
                    shares=np.array([0.6, 0.4], dtype=np.float32),
                ),),
            ),
        ]
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                placement = placement_loss(
                    placement_logits.to(dtype), labels, eligible
                )
                timing = timing_loss(timing_logits.to(dtype), examples)
                for loss in (placement, timing):
                    self.assertEqual(loss.dtype, torch.float32)
                    self.assertEqual(loss.ndim, 0)
                    self.assertTrue(torch.isfinite(loss))


class TestHandTraining(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.corpus = _write_synthetic_corpus(self.root / "corpus")

    def train(self, variant, name, steps, *extra):
        path = self.root / name
        with redirect_stdout(io.StringIO()):
            main([
                "--corpus", str(self.corpus), "--device", "cpu",
                "--out-dir", str(path), "--variant", variant,
                "--batch-size", "4", "--val-crops", "3", "--hold-val-crops", "2",
                "--warmup-steps", "1", "--schedule-steps", "3",
                "--steps", str(steps), *extra,
            ])
        records = (path / "metrics.jsonl").read_text().splitlines()
        return torch.load(path / "latest.pt", weights_only=True), json.loads(records[-1])

    def metrics(self, name):
        path = self.root / name / "metrics.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def train_bf16(self, variant, name, steps, *extra):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = self.train(variant, name, steps, "--amp", "bf16", *extra)
        self.assertTrue(
            any(
                issubclass(w.category, RuntimeWarning) and "bf16" in str(w.message)
                for w in caught
            ),
            [str(w.message) for w in caught],
        )
        return result

    def test_resume_matches_continuous_training(self):
        for variant in ("H1", "H2", "H3"):
            with self.subTest(variant=variant):
                full, final = self.train(variant, variant + "-full", 3)
                self.train(variant, variant + "-paused", 1)
                checkpoint = str(self.root / (variant + "-paused") / "latest.pt")
                resumed, report = self.train(variant, variant + "-paused", 3, "--resume", checkpoint)
                self.assertEqual(final, report)
                self.assertEqual(full["rng"], resumed["rng"])
                self.assertTrue((self.root / (variant + "-paused") / "best.pt").exists())
                for key in ("model", "optimizer"):
                    torch.testing.assert_close(full[key], resumed[key], atol=0, rtol=0)
                counts = report["counts"]
                self.assertEqual(counts["placement"] + counts.get("timing", 0), 12)
                self.assertEqual("timing" in report["val"], variant in ("H2", "H3"))
                _, reevaluated = self.train(
                    variant, variant + "-paused", 3, "--resume", checkpoint, "--eval-only"
                )
                self.assertEqual(report, reevaluated)

    def test_reject_incompatible_resume(self):
        self.train("H1", "run", 1)
        checkpoint = str(self.root / "run" / "latest.pt")
        with self.assertRaises(FileExistsError):
            self.train("H1", "run", 2)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.train("H2", "run", 2, "--resume", checkpoint)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.train("H1", "run", 2, "--schedule-steps", "5", "--resume", checkpoint)
        # Resuming into a fresh output directory must still create best.pt there.
        self.train("H1", "run-fresh", 2, "--resume", checkpoint)
        self.assertTrue((self.root / "run-fresh" / "best.pt").exists())

    def test_amp_bf16_cpu_finite_and_resume_bit_identical(self):
        full, final = self.train_bf16("H3", "H3-bf16-full", 3)
        self.train_bf16("H3", "H3-bf16-paused", 1)
        checkpoint = str(self.root / "H3-bf16-paused" / "latest.pt")
        resumed, report = self.train_bf16(
            "H3", "H3-bf16-paused", 3, "--resume", checkpoint
        )
        _assert_finite_metrics(self, self.metrics("H3-bf16-full"))
        _assert_finite_metrics(self, self.metrics("H3-bf16-paused"))
        self.assertEqual(final, report)
        self.assertEqual(full["config"]["amp"], "bf16")
        self.assertEqual(full["rng"], resumed["rng"])
        for key in ("model", "optimizer", "torch_rng"):
            torch.testing.assert_close(full[key], resumed[key], atol=0, rtol=0)

    def test_amp_fp16_cpu_rejected(self):
        with self.assertRaisesRegex(ValueError, "fp16"):
            self.train("H1", "fp16", 1, "--amp", "fp16")

    def test_resume_rejects_amp_mismatch_and_eval_only_accepts_legacy_checkpoint(self):
        self.train("H3", "legacy-source", 1)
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
                    "H3", "legacy", 2, "--resume", str(legacy), "--amp", "bf16"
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
            self.train("H3", "auto-fp16", 2, "--resume", str(auto_ckpt), "--amp", "auto")
        _, evaluated = self.train_bf16(
            "H3", "legacy", 1, "--resume", str(legacy), "--eval-only"
        )
        _assert_finite_metrics(self, self.metrics("legacy"))
        self.assertIn("val", evaluated)
