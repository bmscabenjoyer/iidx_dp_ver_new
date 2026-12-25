"""End-to-end CPU checkpoint checks on a temporary synthetic corpus."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch

from iidx_dp.pretrain_hand import main
from tests.test_pretrain import _write_synthetic_corpus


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
