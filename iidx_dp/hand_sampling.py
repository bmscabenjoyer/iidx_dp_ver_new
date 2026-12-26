"""Uniform chart, side and physical-time sampling for single-hand MAE."""

from collections import Counter
from typing import Literal

import numpy as np

from iidx_dp.corpus import HOLD_ACTIVE, HOLD_END, HOLD_START, Corpus
from iidx_dp.hand_masking import (
    HandExample, TapConflictError, Task, TiedTimestampError, extract_hand, mask_hand, sample_mask,
)

CROP_MS = 16_000.0
MAX_ATTEMPTS = 64


class HandSampler:
    def __init__(
        self,
        corpus: Corpus,
        split: Literal["train", "val"],
        seed: int,
        *,
        only_hold_charts: bool = False,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError("expected train or val")
        table = corpus.table(split)
        keep = (table.source == "iidx_dp") & table.level.isin([10, 11, 12])
        indices = corpus.chart_indices(split)[keep.to_numpy()]
        if only_hold_charts:
            hold_mask = int(HOLD_START | HOLD_END)
            indices = np.array([
                int(idx) for idx in indices
                if (
                    ((ev := corpus.events(int(idx))).lanes & hold_mask).any()
                    or (ev.active_at_start & int(HOLD_ACTIVE)).any()
                )
            ], dtype=np.int64)
        self.indices = indices
        if not len(self.indices) and not only_hold_charts:
            raise ValueError(f"no IIDX DP10-12 charts in {split}")
        self.corpus = corpus
        self.rng = np.random.default_rng(seed)
        self.counts: Counter[str] = Counter()

    def draw(self, task: Task, *, require_holds: bool = False) -> HandExample:
        """Retry the same task so empty crops cannot change the H2 mixture."""
        if not len(self.indices):
            raise RuntimeError(f"No eligible charts available for {task}")
        for _ in range(MAX_ATTEMPTS):
            index = int(self.rng.choice(self.indices))
            side = int(self.rng.integers(2))
            chart = self.corpus.events(index)
            # Align window bounds to chart active range, avoiding intro silence oversampling.
            first = float(chart.times_ms[0]) if len(chart) else 0.0
            last = float(chart.times_ms[-1]) if len(chart) else 0.0
            if last < CROP_MS:
                start = 0.0
            else:
                lo = max(0.0, first - 0.1 * CROP_MS)
                hi = max(lo, last - 0.9 * CROP_MS)
                start = float(self.rng.uniform(lo, hi)) if hi > lo else lo
            crop = extract_hand(chart, side, start, start + CROP_MS)
            hidden = sample_mask(len(crop.taps), task, self.rng)
            try:
                example = mask_hand(crop, task, hidden)
            except TapConflictError:
                self.counts["conflict"] += 1
                continue
            except TiedTimestampError:
                self.counts["tied_ts"] += 1
                continue
            if not example.spans and not example.score_lanes.any():
                self.counts["unusable"] += 1
                continue
            if require_holds:
                masked_rows = example.score_lanes.any(axis=1)
                hold_rows = example.inputs.holds.any(axis=(1, 2))
                has_masked_hold = bool((masked_rows & hold_rows).any())
                if not has_masked_hold:
                    self.counts["unusable"] += 1
                    continue
            self.counts[task] += 1
            self.counts[f"{task}_rows"] += int(
                hidden.sum() if example.spans else example.score_lanes.any(axis=1).sum()
            )
            return example
        raise RuntimeError(f"No usable {task} crop in {MAX_ATTEMPTS} attempts")
