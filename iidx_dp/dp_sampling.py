"""Uniform chart, target-side and physical-time sampling for two-hand DP MAE."""

from collections import Counter
from typing import Literal

import numpy as np

from iidx_dp.corpus import HOLD_ACTIVE, HOLD_END, HOLD_START, Corpus
from iidx_dp.dp_masking import DPExample, extract_dp_window, mask_dp
from iidx_dp.hand_masking import (
    TapConflictError, Task, TiedTimestampError, sample_mask,
)

CROP_MS = 16_000.0
MAX_ATTEMPTS = 64
ASYNC_GAP_MS = 18.0


class DPSampler:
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
        indices = corpus.chart_indices(split)[keep.to_numpy(dtype=bool, na_value=False)]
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

    def draw(
        self,
        task: Task,
        *,
        require_holds: bool = False,
        require_async: bool = False,
    ) -> DPExample:
        """Retry the same task so unusable two-hand crops cannot change the mixture."""
        if not len(self.indices):
            raise RuntimeError(f"No eligible charts available for {task}")
        for _ in range(MAX_ATTEMPTS):
            index = int(self.rng.choice(self.indices))
            target_side = int(self.rng.integers(2))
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
            crop_1p, crop_2p = extract_dp_window(chart, start, start + CROP_MS)
            target_crop = crop_1p if target_side == 0 else crop_2p
            other_crop = crop_2p if target_side == 0 else crop_1p
            hidden = sample_mask(len(target_crop.taps), task, self.rng)
            try:
                example = mask_dp(
                    crop_1p, crop_2p, target_side=target_side, task=task, mask=hidden
                )
            except TapConflictError:
                self.counts["conflict"] += 1
                continue
            except TiedTimestampError:
                self.counts["tied_ts"] += 1
                continue
            target = example.target_hand
            if target is None or (not target.spans and not target.score_lanes.any()):
                self.counts["unusable"] += 1
                continue
            if require_holds:
                masked_rows = target.score_lanes.any(axis=1)
                hold_rows = target.inputs.holds.any(axis=(1, 2))
                target_has_masked_hold = bool((masked_rows & hold_rows).any())
                opp_hold_target = (
                    example.inputs.opp_hold_1p
                    if target_side == 0
                    else example.inputs.opp_hold_2p
                )
                opp_has_any_hold = bool(
                    opp_hold_target.any() or other_crop.active_hold_at_start.any()
                )
                if not (target_has_masked_hold or opp_has_any_hold):
                    self.counts["unusable"] += 1
                    continue
            if require_async:
                t_in = example.inputs.hand_1p if target_side == 0 else example.inputs.hand_2p
                o_in = example.inputs.hand_2p if target_side == 0 else example.inputs.hand_1p
                t_vis = t_in.visible_times_ms[~t_in.time_hidden]
                o_vis = o_in.visible_times_ms[~o_in.time_hidden]
                if len(t_vis) == 0 or len(o_vis) == 0:
                    self.counts["unusable"] += 1
                    continue
                nearest = np.abs(t_vis[:, None] - o_vis[None, :]).min(axis=1)
                if not bool((nearest > ASYNC_GAP_MS).any()):
                    self.counts["unusable"] += 1
                    continue
            self.counts[task] += 1
            self.counts[f"{task}_rows"] += int(
                hidden.sum() if target.spans else target.score_lanes.any(axis=1).sum()
            )
            return example
        raise RuntimeError(f"No usable {task} crop in {MAX_ATTEMPTS} attempts")
