"""Synthetic tests for two-hand DP sampling with an in-memory-style corpus."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from iidx_dp.corpus import HOLD_ACTIVE, HOLD_END, HOLD_START, TAP, Corpus
from iidx_dp.dp_masking import DPExample
from iidx_dp.dp_sampling import ASYNC_GAP_MS, MAX_ATTEMPTS, DPSampler
from tests.test_corpus import _make_row, _write_synthetic_corpus


def _chart(name, times, lanes, *, split="train", level=12, has_holds=False):
    times = np.asarray(times, dtype=np.float64)
    beats = times / 500.0
    row = _make_row(name, f"group_{name}", split, name, len(times), has_holds=has_holds)
    row["level"] = level
    row.update(
        total_ms=float(times[-1]) if len(times) else 0.0,
        duration_ms=float(times[-1]) if len(times) else 0.0,
        bpm_min=120.0,
        bpm_max=120.0,
    )
    return row, lanes, times, beats, np.array([0.0]), np.array([120.0])


def _dense_lanes(n):
    lanes = np.zeros((n, 16), dtype=np.uint8)
    lanes[:, 1] = TAP
    lanes[:, 14] = TAP
    return lanes


def _sync_chart(name, has_holds=False, level=12, split="train"):
    n = 40
    times = np.arange(n, dtype=np.float64) * 400.0
    lanes = _dense_lanes(n)
    if has_holds:
        lanes[0, 3] = HOLD_START
        lanes[1:-1, 3] = HOLD_ACTIVE
        lanes[-1, 3] = HOLD_END
        lanes[0, 12] = HOLD_START
        lanes[1:-1, 12] = HOLD_ACTIVE
        lanes[-1, 12] = HOLD_END
    return _chart(name, times, lanes, split=split, level=level, has_holds=has_holds)


def _async_chart(name, level=12):
    n = 40
    p1_times = np.arange(n, dtype=np.float64) * 200.0
    p2_times = p1_times + 100.0
    times = np.sort(np.concatenate([p1_times, p2_times]))
    lanes = np.zeros((len(times), 16), dtype=np.uint8)
    for t in p1_times:
        lanes[int(np.searchsorted(times, t)), 1] = TAP
    for t in p2_times:
        lanes[int(np.searchsorted(times, t)), 14] = TAP
    return _chart(name, times, lanes, level=level)


def _silent_chart(name, level=12):
    n = 40
    times = np.arange(n, dtype=np.float64) * 400.0
    lanes = np.zeros((n, 16), dtype=np.uint8)
    lanes[:, 1] = TAP
    return _chart(name, times, lanes, level=level)


def _dp_arrays(example):
    arrays = {}
    for hand_name in ("hand_1p", "hand_2p"):
        hand = getattr(example.inputs, hand_name)
        for field in (
            "taps", "holds", "gaps", "gap_valid", "span_dur",
            "visible_times_ms", "tap_hidden", "time_hidden", "active_hold_at_start",
        ):
            arrays[f"{hand_name}.{field}"] = getattr(hand, field)
    for field in ("opp_hold_1p", "opp_hold_2p", "opp_hold_valid_1p", "opp_hold_valid_2p"):
        arrays[field] = getattr(example.inputs, field)
    if example.target_hand is not None:
        target = example.target_hand
        arrays["tap_labels"] = target.tap_labels
        arrays["score_lanes"] = target.score_lanes
        arrays["target.taps"] = target.inputs.taps
        arrays["target.tap_hidden"] = target.inputs.tap_hidden
        arrays["target.time_hidden"] = target.inputs.time_hidden
        for i, span in enumerate(target.spans):
            arrays[f"span.{i}.shares"] = span.shares
    return arrays


class TestDPSampling(unittest.TestCase):
    def _corpus(self, charts):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = _write_synthetic_corpus(Path(folder.name), charts)
        return Corpus.open(root, allow_test=False)

    def test_uses_positional_chart_indices_not_dataframe_index_labels(self):
        corpus = self._corpus([
            _sync_chart("a", level=10),
            _sync_chart("b", level=12),
            _sync_chart("val", split="val"),
        ])

        class ShiftedIndexCorpus:
            def __init__(self, wrapped):
                self.wrapped = wrapped
                self.requested = []

            def table(self, split):
                frame = self.wrapped.table(split).copy()
                frame.index = np.arange(len(frame)) + 900
                return frame

            def chart_indices(self, split):
                return self.wrapped.chart_indices(split)

            def events(self, idx):
                if int(idx) >= 900:
                    raise AssertionError("dataframe index labels must not be sampled")
                self.requested.append(int(idx))
                return self.wrapped.events(idx)

        shifted = ShiftedIndexCorpus(corpus)
        sampler = DPSampler(shifted, "train", seed=11)
        self.assertEqual(
            list(sampler.indices), list(corpus.chart_indices("train"))
        )
        for _ in range(10):
            self.assertIsInstance(sampler.draw("placement"), DPExample)
        self.assertTrue(shifted.requested)
        self.assertTrue(set(shifted.requested) <= set(sampler.indices))

    def test_same_seed_is_deterministic_for_both_tasks_and_target_sides(self):
        corpus = self._corpus([
            _sync_chart("a"),
            _async_chart("b"),
        ])
        first = DPSampler(corpus, "train", seed=123)
        second = DPSampler(corpus, "train", seed=123)
        tasks = ["placement", "timing"] * 6
        sides = set()
        for task in tasks:
            left = first.draw(task)
            right = second.draw(task)
            left_arrays = _dp_arrays(left)
            right_arrays = _dp_arrays(right)
            self.assertEqual(left.task, right.task)
            self.assertEqual(left.target_side, right.target_side)
            self.assertEqual(set(left_arrays), set(right_arrays))
            for name in left_arrays:
                np.testing.assert_array_equal(
                    left_arrays[name], right_arrays[name], err_msg=name
                )
            self.assertIsNotNone(left.target_hand)
            sides.add(left.target_side)
        self.assertEqual(sides, {0, 1})
        self.assertEqual(first.counts["placement"], 6)
        self.assertEqual(first.counts["timing"], 6)

    def test_require_holds_filters_and_accepts_hold_charts(self):
        hold_corpus = self._corpus([_sync_chart("holds", has_holds=True)])
        sampler = DPSampler(hold_corpus, "train", seed=5)
        for task in ("placement", "timing"):
            for _ in range(5):
                example = sampler.draw(task, require_holds=True)
                target = example.target_hand
                self.assertIsNotNone(target)
                masked_rows = target.score_lanes.any(axis=1)
                hold_rows = target.inputs.holds.any(axis=(1, 2))
                target_has_masked_hold = bool(
                    (masked_rows & hold_rows).any()
                )
                side = example.target_side
                opp_hold = (
                    example.inputs.opp_hold_1p
                    if side == 0
                    else example.inputs.opp_hold_2p
                )
                other_hand = example.inputs.hand_2p if side == 0 else example.inputs.hand_1p
                opp_has_any_hold = bool(
                    opp_hold.any() or other_hand.active_hold_at_start.any()
                )
                self.assertTrue(target_has_masked_hold or opp_has_any_hold)

        no_hold_corpus = self._corpus([_sync_chart("taps")])
        no_hold_sampler = DPSampler(no_hold_corpus, "train", seed=5)
        with self.assertRaisesRegex(RuntimeError, "No usable"):
            no_hold_sampler.draw("placement", require_holds=True)
        self.assertEqual(no_hold_sampler.counts["unusable"], MAX_ATTEMPTS)

    def test_release_tap_crop_is_not_retried_as_conflict(self):
        n = 40
        times = np.arange(n, dtype=np.float64) * 400.0
        lanes = _dense_lanes(n)
        lanes[0, 3] = HOLD_START
        lanes[1:-1, 3] = HOLD_ACTIVE
        lanes[-1, 3] = HOLD_END | TAP
        corpus = self._corpus([
            _chart("release_tap", times, lanes, has_holds=True)
        ])
        sampler = DPSampler(corpus, "train", seed=13)
        for _ in range(5):
            sampler.draw("placement")
        self.assertEqual(sampler.counts["conflict"], 0)

    def test_require_async_filters_and_accepts_async_charts(self):
        async_corpus = self._corpus([_async_chart("async")])
        sampler = DPSampler(async_corpus, "train", seed=9)
        for task in ("placement", "timing"):
            for _ in range(5):
                example = sampler.draw(task, require_async=True)
                hand_1p = example.inputs.hand_1p.taps
                hand_2p = example.inputs.hand_2p.taps
                self.assertGreater(len(hand_1p), 0)
                self.assertGreater(len(hand_2p), 0)
                self.assertEqual(example.target_side in (0, 1), True)
                target = example.target_hand
                self.assertIsNotNone(target)
                if example.target_side == 0:
                    visible = ~example.inputs.hand_1p.time_hidden
                    t_times = example.inputs.hand_1p.visible_times_ms[visible]
                    o_times = example.inputs.hand_2p.visible_times_ms[
                        ~example.inputs.hand_2p.time_hidden
                    ]
                else:
                    visible = ~example.inputs.hand_2p.time_hidden
                    t_times = example.inputs.hand_2p.visible_times_ms[visible]
                    o_times = example.inputs.hand_1p.visible_times_ms[
                        ~example.inputs.hand_1p.time_hidden
                    ]
                self.assertTrue(
                    bool((np.abs(t_times[:, None] - o_times[None, :]).min(axis=1)
                          > ASYNC_GAP_MS).any())
                )

        sync_corpus = self._corpus([_sync_chart("sync")])
        sync_sampler = DPSampler(sync_corpus, "train", seed=9)
        with self.assertRaisesRegex(RuntimeError, "No usable"):
            sync_sampler.draw("placement", require_async=True)
        self.assertEqual(sync_sampler.counts["unusable"], MAX_ATTEMPTS)

        # Mixed chart where only the masked interior timestamp (100 ms) is async must be rejected.
        lanes = np.zeros((3, 16), dtype=np.uint8)
        lanes[[0, 1, 2], 1] = TAP
        lanes[[0, 2], 14] = TAP
        mixed_corpus = self._corpus([_chart("mixed", [0.0, 100.0, 200.0], lanes)])
        mixed_sampler = DPSampler(mixed_corpus, "train", seed=0)
        with self.assertRaisesRegex(RuntimeError, "No usable"):
            mixed_sampler.draw("timing", require_async=True)

    def test_allows_silent_opposite_hand_when_async_not_required(self):
        corpus = self._corpus([_silent_chart("one_hand")])
        sampler = DPSampler(corpus, "train", seed=21)
        seen_sides = set()
        for i in range(10):
            task = "placement" if i % 2 == 0 else "timing"
            example = sampler.draw(task)
            self.assertIsInstance(example, DPExample)
            self.assertEqual(example.target_side, 0)
            self.assertEqual(len(example.inputs.hand_2p.tap_hidden), 0)
            self.assertEqual(
                example.inputs.opp_hold_1p.shape,
                (len(example.inputs.hand_1p.tap_hidden), 8),
            )
            self.assertFalse(example.inputs.opp_hold_1p.any())
            seen_sides.add(example.target_side)
        self.assertEqual(seen_sides, {0})
        with self.assertRaisesRegex(RuntimeError, "No usable"):
            DPSampler(corpus, "train", seed=21).draw("placement", require_async=True)


if __name__ == "__main__":
    unittest.main()
