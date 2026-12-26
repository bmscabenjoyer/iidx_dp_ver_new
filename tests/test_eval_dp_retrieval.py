"""Offline checks for tempo-controlled two-hand retrieval."""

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
from iidx_dp.dp_model import DPFusionModel
from iidx_dp.dp_readout import DEFAULT_DP_WEIGHTS, factorized_dp_similarity
from iidx_dp.eval_dp_retrieval import _passages, _ranks, _report, main
from iidx_dp.hand_model import HandModel
from iidx_dp.retrieval_metrics import best_positive_rank
from tests.test_corpus import _make_row, _write_synthetic_corpus


def _chart(name, song, split="val", bpm=150.0):
    beats = np.arange(25, dtype=np.float64)
    times = beats * (60_000 / bpm)
    lanes = np.zeros((len(beats), 16), dtype=np.uint8)
    lanes[:, [1, 14]] = TAP
    lanes[0, 12] = HOLD_START
    lanes[1:4, 12] = HOLD_ACTIVE
    lanes[4, 12] = HOLD_END
    lanes[18, 14] = 0  # Unmatched 1P event in the second and third windows.
    row = _make_row(name, song, split, name, len(beats), has_holds=True)
    row.update(total_ms=times[-1], duration_ms=times[-1], bpm_min=bpm, bpm_max=bpm)
    return row, lanes, times, beats, np.array([0.0]), np.array([bpm])


class TestDPRetrieval(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        cpu = patch("torch.cuda.is_available", return_value=False)
        cpu.start()
        self.addCleanup(cpu.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        excluded = _chart("low", "low")
        excluded[0]["level"] = 9
        self.root = _write_synthetic_corpus(Path(folder.name), [
            _chart("train", "train", "train"),
            _chart("a", "first"),
            excluded,
            _chart("sibling", "first"),
            _chart("fast", "fast", bpm=200.0),
            _chart("b", "last"),
        ])
        self.corpus = Corpus.open(self.root, allow_test=False)
        self.h3 = self.root / "h3.pt"
        self.dp = self.root / "dp.pt"
        h3_config = {
            "variant": "H3", "transformer_layers": 2,
            "fingerprint": self.corpus.fingerprint,
        }
        fusion = dict(d_model=24, n_layers=2, heads=3, dropout=0.0)
        config = dict(fusion, h3_config=h3_config, fingerprint=self.corpus.fingerprint)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            hand = HandModel(timing=True, transformer_layers=2)
            model = DPFusionModel(hand, **fusion)
        torch.save({"config": h3_config, "model": hand.state_dict()}, self.h3)
        torch.save({"config": config, "model": model.state_dict()}, self.dp)
        self.trained = ["--dp-checkpoint", str(self.dp)]
        self.random = ["--random-dp", "--h3-checkpoint", str(self.h3), "--seed", "9"]

    def _run(self, *extra):
        stream = io.StringIO()
        with redirect_stdout(stream):
            main(["--corpus", str(self.root), "--center-crops", "4", *extra])
        return stream.getvalue()

    def test_deterministic_json_and_sealed_corpus(self):
        for flags in (self.trained, self.random):
            with self.subTest(flags=flags):
                target = self.root / "output" / "report.json"
                with patch.object(Corpus, "open", wraps=Corpus.open) as opened:
                    output = self._run(*flags, "--out-json", str(target))
                    opened.assert_called_once_with(self.root, allow_test=False)
                self.assertEqual(target.read_text(), output)
                self.assertEqual(self._run(*flags), output)
                report = json.loads(output)
                self.assertEqual(set(report["methods"]), {
                    "hand_only", "dp_coord_only", "dp_explicit_only",
                    "hand_plus_explicit", "factorized",
                })
                self.assertEqual(report["n_charts"], 4)
                # Only starts 0 and 16 are disjoint. Fast has no matched rivals.
                for group, passages, queries in (
                    ("all", 12, 6), ("hold", 4, 3), ("no_hold", 8, 3), ("async", 8, 3)
                ):
                    self.assertEqual(report[f"n_passages_{group}"], passages)
                    self.assertEqual(report[f"n_queries_{group}"], queries)
                    for metrics in report["methods"].values():
                        self.assertIsNotNone(metrics[group]["recall@1"])
                        self.assertIsNotNone(metrics[group]["mrr"])
                self.assertEqual(report["n_queries_all"],
                                 report["n_queries_hold"] + report["n_queries_no_hold"])

    def test_even_selection_and_positional_filter(self):
        table = self.corpus.table("val").copy()
        table.index = np.arange(100, 100 + len(table))
        with patch.object(self.corpus, "table", return_value=table):
            count, meta, _ = _passages(self.corpus, 2, 16)
        self.assertEqual(count, 2)
        self.assertEqual(meta.chart.tolist(), ["a"] * 3 + ["b"] * 3)
        self.assertEqual(meta.async_2h.tolist(), [False, True, True] * 2)

        # Verify async_2h is symmetric when the unmatched event is on 2P instead of 1P.
        mirrored_chart = list(_chart("m", "m"))
        mirrored_lanes = mirrored_chart[1].copy()
        mirrored_lanes[18, 14] = TAP
        mirrored_lanes[18, 1] = 0
        mirrored_chart[1] = mirrored_lanes
        with tempfile.TemporaryDirectory() as d:
            c_m = Corpus.open(_write_synthetic_corpus(Path(d), [tuple(mirrored_chart)]), allow_test=False)
            _, meta_m, _ = _passages(c_m, 0, 16)
            self.assertEqual(meta_m.async_2h.tolist(), [False, True, True])

    def test_release_tap_passage_survives_retrieval_filter(self):
        row, lanes, times, beats, bpm_beats, bpm_values = _chart("release_tap", "release")
        lanes = lanes.copy()
        lanes[4, 12] |= TAP
        with tempfile.TemporaryDirectory() as d:
            corpus = Corpus.open(
                _write_synthetic_corpus(
                    Path(d), [(row, lanes, times, beats, bpm_beats, bpm_values)]
                ),
                allow_test=False,
            )
            count, meta, inputs = _passages(corpus, 0, 16)
        self.assertEqual(count, 1)
        self.assertTrue(((meta.chart == "release_tap") & (meta.start == 0.0)).any())
        self.assertEqual(len(meta), len(inputs))

    def test_song_exclusion_and_average_tie_rank(self):
        _, meta, _ = _passages(self.corpus, 0, 16)
        axes = {key: np.ones((len(meta), 1)) for key in DEFAULT_DP_WEIGHTS}
        report = _report(meta, _ranks(meta, axes))
        # Each sibling has three tied negatives, the last song has six.
        for metrics in report["methods"].values():
            self.assertAlmostEqual(metrics["all"]["mrr"], (2 / 2.5 + 1 / 4) / 3)
            self.assertEqual(metrics["all"]["recall@1"], 0.0)
        scores = np.array([0, 2, 3, 2, 1])
        positive = np.arange(len(scores)) < 2
        self.assertEqual(best_positive_rank(scores, positive, ~positive), 2.5)

    def test_method_weights_match_readout(self):
        _, meta, _ = _passages(self.corpus, 2, 16)
        rng = np.random.default_rng(42)
        axes = {}
        for key in DEFAULT_DP_WEIGHTS:
            values = rng.normal(size=(len(meta), 4))
            axes[key] = values / np.linalg.norm(values, axis=1, keepdims=True)
        ranks = _ranks(meta, axes)
        for column, weights in enumerate((
            {"hand_pattern": 1.0},
            {"dp_coord": 1.0},
            {"dp_explicit": 1.0},
            {"hand_pattern": 0.65, "dp_explicit": 0.35},
            DEFAULT_DP_WEIGHTS,
        )):
            scores = factorized_dp_similarity(axes, axes, weights=weights)
            for query, partner in ((0, 2), (2, 0), (3, 5), (5, 3)):
                rivals = scores[query, 3:] if query < 3 else scores[query, :3]
                expected = 1 + np.count_nonzero(rivals > scores[query, partner])
                self.assertEqual(ranks[query, column], expected)

    def test_fingerprint_mismatch(self):
        for path, flags in ((self.dp, self.trained), (self.h3, self.random)):
            with self.subTest(path=path):
                state = torch.load(path, map_location="cpu", weights_only=True)
                state["config"]["fingerprint"] = "different"
                torch.save(state, path)
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    self._run(*flags)

    def test_no_eligible_queries(self):
        for flags in (("--max-charts", "1"), ("--min-events", "33")):
            with self.subTest(flags=flags):
                output = self._run(*self.trained, "--coord-layer", "final", *flags)
                report = json.loads(output)
                self.assertEqual(report["n_queries_all"], 0)
                for metrics in report["methods"].values():
                    for group in metrics.values():
                        self.assertEqual(group, {"recall@1": None, "mrr": None})


if __name__ == "__main__":
    unittest.main()
