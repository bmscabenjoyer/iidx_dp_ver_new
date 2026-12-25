"""Offline checks for tempo-controlled single-hand retrieval."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from iidx_dp.corpus import HOLD_ACTIVE, HOLD_END, HOLD_START, TAP, Corpus
from iidx_dp.eval_hand_retrieval import _rank, main
from tests.test_corpus import _make_row, _write_synthetic_corpus


def _chart(name, song, split="val", bpm=150.0):
    beats = np.arange(25, dtype=np.float64)
    times = beats * (60_000 / bpm)
    lanes = np.zeros((len(beats), 16), dtype=np.uint8)
    lanes[:, [1, 14]] = TAP
    lanes[0, 3] = HOLD_START
    lanes[1:-1, 3] = HOLD_ACTIVE
    lanes[-1, 3] = HOLD_END
    row = _make_row(name, song, split, name, len(beats), has_holds=True)
    row.update(total_ms=times[-1], duration_ms=times[-1], bpm_min=bpm, bpm_max=bpm)
    return row, lanes, times, beats, np.array([0.0]), np.array([bpm])


class TestHandRetrieval(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = _write_synthetic_corpus(Path(folder.name), [
            _chart("train", "train", "train"),
            _chart("a", "first"),
            _chart("sibling", "first"),
            _chart("fast", "fast", bpm=200.0),
            _chart("b", "last"),
        ])

    def _run(self, *extra):
        stream = io.StringIO()
        with redirect_stdout(stream):
            main(["--corpus", str(self.root), "--random-variant", "H3",
                  "--center-crops", "8", *extra])
        return json.loads(stream.getvalue())

    def test_deterministic_json_and_sealed_corpus(self):
        target = self.root / "output" / "report.json"
        with patch.object(Corpus, "open", wraps=Corpus.open) as opened:
            report = self._run("--out-json", str(target))
            opened.assert_called_once_with(self.root, allow_test=False)
        self.assertEqual(json.loads(target.read_text()), report)
        self.assertEqual(report, self._run())
        self.assertEqual(report["obs6"]["total"], 6)
        self.assertEqual(set(report["methods"]), {
            "learned_only", "factorized", "hold_axis_only", "binary_hold_only",
        })

    def test_eligible_counts_and_song_exclusion(self):
        report = self._run()
        self.assertEqual(report["n_charts"], 4)
        # Starts 0, 8, 16. Only the outer pair is disjoint. Fast has no rivals.
        for group in ("hold", "no_hold"):
            self.assertEqual(report[f"n_passages_{group}"], 12)
            self.assertEqual(report[f"n_queries_{group}"], 6)
        self.assertEqual(report["n_passages_all"], 24)
        self.assertEqual(report["n_queries_all"],
                         report["n_queries_hold"] + report["n_queries_no_hold"])
        # Each sibling has three tied negatives, the last song has six.
        binary = report["methods"]["binary_hold_only"]["all"]
        self.assertAlmostEqual(binary["mrr"], (2 / 2.5 + 1 / 4) / 3)

    def test_even_selection_and_binary_ties(self):
        report = self._run("--max-charts", "2")
        self.assertEqual(report["n_charts"], 2)
        self.assertEqual(report["n_queries_all"], 8)
        for metrics in report["methods"]["binary_hold_only"].values():
            self.assertEqual(metrics["recall@1"], 0.0)
            self.assertAlmostEqual(metrics["mrr"], 1 / (1 + 0.5 * 3))

    def test_one_tied_negative(self):
        positive = np.array([True, False])
        for match in (True, False):
            scores = np.array([match, match])
            self.assertEqual(_rank(scores, positive, ~positive), 1.5)

    def test_no_eligible_queries(self):
        for flags in (("--max-charts", "1"), ("--min-events", "17")):
            with self.subTest(flags=flags):
                report = self._run(*flags)
                self.assertEqual(report["n_queries_all"], 0)
                for metrics in report["methods"].values():
                    self.assertIsNone(metrics["all"]["mrr"])


if __name__ == "__main__":
    unittest.main()
