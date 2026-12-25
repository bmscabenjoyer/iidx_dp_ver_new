"""Synthetic tests for single-hand sampling with an in-memory corpus."""

import unittest

import numpy as np
import pandas as pd

from iidx_dp.corpus import HOLD_END, HOLD_START, TAP, ChartEvents
from iidx_dp.hand_masking import HandExample
from iidx_dp.hand_sampling import MAX_ATTEMPTS, HandSampler


def make_chart(chart_id, times, lanes):
    times = np.asarray(times, dtype=np.float64)
    return ChartEvents(
        chart_id=chart_id,
        lanes=np.asarray(lanes, dtype=np.uint8),
        times_ms=times,
        beats=times / 500.0,
        bpm_beats=np.array([0.0], dtype=np.float64),
        bpm_values=np.array([120.0], dtype=np.float64),
        active_at_start=np.zeros(16, dtype=np.uint8),
    )


def dense_chart(chart_id="dense"):
    times = np.arange(40, dtype=np.float64) * 100.0
    lanes = np.zeros((len(times), 16), dtype=np.uint8)
    lanes[:, 1] = TAP
    lanes[:, 14] = TAP
    return make_chart(chart_id, times, lanes)


def empty_chart(chart_id="empty"):
    return make_chart(
        chart_id,
        np.zeros(0, dtype=np.float64),
        np.zeros((0, 16), dtype=np.uint8),
    )


def conflict_chart(chart_id="conflict"):
    times = np.arange(40, dtype=np.float64) * 100.0
    lanes = np.zeros((len(times), 16), dtype=np.uint8)
    lanes[0, 1] = HOLD_START | TAP
    lanes[0, 14] = HOLD_START | TAP
    lanes[1:, 1] = TAP
    lanes[1:, 14] = TAP
    lanes[-1, 1] |= HOLD_END
    lanes[-1, 14] |= HOLD_END
    return make_chart(chart_id, times, lanes)


class FakeCorpus:
    """Only implements the table(split)/events(idx) surface used by the sampler."""

    def __init__(self, frame, charts, positions=None):
        self.frame = frame
        self.charts = charts
        self.positions = (
            np.arange(len(frame), dtype=np.int64)
            if positions is None
            else np.asarray(positions, dtype=np.int64)
        )
        self.splits = []
        self.requested_indices = []

    def table(self, split):
        self.splits.append(split)
        return self.frame.copy()

    def chart_indices(self, split):
        return np.asarray(self.positions, dtype=np.int64)

    def events(self, idx):
        index = int(idx)
        self.requested_indices.append(index)
        chart = self.charts[index]
        if isinstance(chart, Exception):
            raise chart
        return chart


def example_arrays(example):
    arrays = {}
    for name, value in vars(example.inputs).items():
        arrays[f"inputs.{name}"] = value
    arrays["tap_labels"] = example.tap_labels
    arrays["score_lanes"] = example.score_lanes
    for i, span in enumerate(example.spans):
        arrays[f"span.{i}.shares"] = span.shares
    return arrays


class TestHandSampling(unittest.TestCase):
    def test_iidx_dp_level_10_to_12_filtering_only(self):
        frame = pd.DataFrame(
            {
                "source": ["iidx_dp", "iidx_dp", "bms_delta", "iidx_dp",
                           "iidx_dp", "bms_delta", "iidx_dp"],
                "level": [10, 9, 10, 10, 11, 12, 12],
            },
            index=[101, 102, 103, 104, 105, 106, 107],
        )
        charts = {
            0: dense_chart("keep-10"),
            1: AssertionError("level 9 must not be sampled"),
            2: AssertionError("non-iidx_dp source must not be sampled"),
            3: dense_chart("keep-10b"),
            4: dense_chart("keep-11"),
            5: AssertionError("non-iidx_dp source must not be sampled"),
            6: dense_chart("keep-12"),
        }
        corpus = FakeCorpus(frame, charts)
        sampler = HandSampler(corpus, "train", seed=7)
        for i in range(20):
            task = "placement" if i % 2 == 0 else "timing"
            self.assertIsInstance(sampler.draw(task), HandExample)
        self.assertEqual(corpus.splits, ["train"])
        self.assertTrue(corpus.requested_indices)
        self.assertTrue(set(corpus.requested_indices) <= {0, 3, 4, 6})

    def test_same_seed_produces_deterministic_examples_and_masks(self):
        frame = pd.DataFrame(
            {"source": ["iidx_dp", "iidx_dp"], "level": [10, 12]},
            index=[2, 5],
        )
        charts = {0: dense_chart("a"), 1: dense_chart("b")}
        first = HandSampler(FakeCorpus(frame, charts), "train", seed=123)
        second = HandSampler(FakeCorpus(frame, charts), "train", seed=123)
        tasks = ["placement", "timing", "placement", "timing", "timing"]
        for task in tasks:
            left = first.draw(task)
            right = second.draw(task)
            left_arrays = example_arrays(left)
            right_arrays = example_arrays(right)
            self.assertEqual(set(left_arrays), set(right_arrays))
            for name in left_arrays:
                np.testing.assert_array_equal(
                    left_arrays[name], right_arrays[name], err_msg=name
                )
            self.assertEqual(left.inputs.tap_hidden.dtype, np.bool_)
            self.assertEqual(left.inputs.time_hidden.dtype, np.bool_)
            if task == "placement":
                self.assertFalse(left.inputs.time_hidden.any())
            else:
                self.assertFalse(left.inputs.tap_hidden.any())
                self.assertTrue(left.spans)
        self.assertEqual(first.counts["placement"], 2)
        self.assertEqual(first.counts["timing"], 3)

    def test_always_empty_raises_bounded_runtime_error(self):
        frame = pd.DataFrame(
            {"source": ["iidx_dp"], "level": [10]}, index=[0]
        )
        for task in ("placement", "timing"):
            with self.subTest(task=task):
                corpus = FakeCorpus(frame, {0: empty_chart()})
                sampler = HandSampler(corpus, "train", seed=3)
                with self.assertRaisesRegex(RuntimeError, "No usable"):
                    sampler.draw(task)
                self.assertEqual(sampler.counts["unusable"], MAX_ATTEMPTS)
                self.assertEqual(sampler.counts["conflict"], 0)

    def test_always_conflicting_tap_raises_bounded_runtime_error(self):
        frame = pd.DataFrame(
            {"source": ["iidx_dp"], "level": [10]}, index=[0]
        )
        for task in ("placement", "timing"):
            with self.subTest(task=task):
                corpus = FakeCorpus(frame, {0: conflict_chart()})
                sampler = HandSampler(corpus, "train", seed=3)
                with self.assertRaisesRegex(RuntimeError, "No usable"):
                    sampler.draw(task)
                self.assertEqual(sampler.counts["conflict"], MAX_ATTEMPTS)
                self.assertEqual(sampler.counts["unusable"], 0)

    def test_exact_16s_boundary_and_tied_timestamps_handled(self):
        frame = pd.DataFrame({"source": ["iidx_dp"], "level": [10]}, index=[0])
        lanes = np.zeros((3, 16), dtype=np.uint8)
        lanes[:, 1] = TAP
        lanes[:, 14] = TAP
        exact_16s = make_chart("exact16", [500.0, 8000.0, 16000.0], lanes)
        sampler = HandSampler(FakeCorpus(frame, {0: exact_16s}), "train", seed=5)
        ex = sampler.draw("timing")
        self.assertTrue(ex.spans)

        tied = make_chart("tied", [0.0, 100.0, 100.0], lanes)
        tied_sampler = HandSampler(FakeCorpus(frame, {0: tied}), "train", seed=5)
        with self.assertRaisesRegex(RuntimeError, "No usable"):
            tied_sampler.draw("timing")
        self.assertEqual(tied_sampler.counts["tied_ts"], MAX_ATTEMPTS)

    def test_uses_positional_chart_indices_not_dataframe_index_labels(self):
        frame = pd.DataFrame(
            {"source": ["iidx_dp", "iidx_dp"], "level": [10, 11]},
            index=[900, 901],
        )

        class PositionalCorpus(FakeCorpus):
            def chart_indices(self, split):
                return np.asarray(self.positions, dtype=np.int64)

            def events(self, idx):
                if int(idx) in (900, 901):
                    raise AssertionError("dataframe index labels must not be sampled")
                return super().events(idx)

        charts = {
            0: dense_chart("positional-0"),
            1: dense_chart("positional-1"),
        }
        corpus = PositionalCorpus(frame, charts, positions=[0, 1])
        sampler = HandSampler(corpus, "train", seed=11)
        self.assertEqual(list(sampler.indices), [0, 1])
        for _ in range(10):
            self.assertIsInstance(sampler.draw("timing"), HandExample)
        self.assertTrue(set(corpus.requested_indices) <= {0, 1})


if __name__ == "__main__":
    unittest.main()
