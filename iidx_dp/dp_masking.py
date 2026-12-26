"""Two-hand DP event masking and zero-leakage opposite-hand hold occupancy.

Only `DPInputs` may cross the Stage 2 encoder boundary. Opposite-hand hold
occupancy is evaluated strictly at visible query timestamps (`~time_hidden`)
and zeroed wherever a timestamp is masked, preventing hidden-time leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from iidx_dp.corpus import HAND_LANES, ChartEvents
from iidx_dp.hand_masking import (
    HandCrop,
    HandExample,
    HandInputs,
    extract_hand,
    mask_hand,
)

DPTask = Literal["placement", "timing", "none"]


@dataclass(frozen=True)
class DPInputs:
    """Strictly visible inputs for Stage 2 dual-stream two-hand DP fusion."""

    hand_1p: HandInputs
    hand_2p: HandInputs
    opp_hold_1p: np.ndarray  # (L1, 8) float32: 2P hold occupancy at visible 1P times
    opp_hold_2p: np.ndarray  # (L2, 8) float32: 1P hold occupancy at visible 2P times
    opp_hold_valid_1p: np.ndarray  # (L1,) bool: ~hand_1p.time_hidden
    opp_hold_valid_2p: np.ndarray  # (L2,) bool: ~hand_2p.time_hidden


@dataclass(frozen=True)
class DPExample:
    """Two-hand Stage 2 example keeping visible inputs separate from target labels."""

    inputs: DPInputs
    target_side: int  # 0 (1P), 1 (2P), or -1 (unmasked inference)
    task: DPTask
    target_hand: HandExample | None


def extract_dp_window(
    ev: ChartEvents, start_ms: float, end_ms: float
) -> tuple[HandCrop, HandCrop]:
    """Extract independent canonical 1P and 2P event crops over `[start_ms, end_ms)`."""
    return (
        extract_hand(ev, 0, start_ms, end_ms),
        extract_hand(ev, 1, start_ms, end_ms),
    )


def opposite_hold_occupancy(
    other_inputs: HandInputs,
    visible_times_ms: np.ndarray,
    time_hidden: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute binary 8-lane hold occupancy on `other_inputs` at visible query times.

    Zero-leakage invariant: depends strictly on `other_inputs` (never raw hidden
    timestamps). Rows with `time_hidden[i] == True`, or query timestamps strictly
    inside a hidden timing span `(t_left, t_right)` of `other_inputs`, receive
    all-zero occupancy and `opp_hold_valid[i] = False`.
    """
    n = len(visible_times_ms)
    if len(time_hidden) != n:
        raise ValueError("visible_times_ms and time_hidden must have equal length")

    opp_hold = np.zeros((n, HAND_LANES), dtype=np.float32)
    opp_valid = ~np.asarray(time_hidden, dtype=bool)
    visible_idx = np.flatnonzero(opp_valid)
    if len(visible_idx) == 0:
        return opp_hold, opp_valid

    # Build contiguous groups on `other_inputs`: visible rows and hidden timing spans.
    other_times = other_inputs.visible_times_ms
    other_hidden = other_inputs.time_hidden
    other_holds = other_inputs.holds
    n_other = len(other_times)

    # Identify open intervals (t_left, t_right) where `other_inputs` has hidden times.
    hidden_spans: list[tuple[float, float]] = []
    idx_o = 0
    while idx_o < n_other:
        if not other_hidden[idx_o]:
            idx_o += 1
            continue
        left = idx_o - 1
        while idx_o < n_other and other_hidden[idx_o]:
            idx_o += 1
        right = idx_o
        if left >= 0 and right < n_other:
            hidden_spans.append((float(other_times[left]), float(other_times[right])))
        else:
            # Unbounded hidden timestamp cannot localize occupancy anywhere.
            hidden_spans.append((-float("inf"), float("inf")))

    # Sort visible query timestamps so the single forward walk handles any order/ties.
    q_times = np.asarray(visible_times_ms, dtype=np.float32)[visible_idx]
    order = np.argsort(q_times, kind="mergesort")
    sorted_idx = visible_idx[order]
    sorted_t = q_times[order]

    holding = (other_inputs.active_hold_at_start.sum(axis=1) > 0.0).astype(bool)

    def _apply_row(row_idx: int, state: np.ndarray) -> np.ndarray:
        ends = other_holds[row_idx, :, 4] > 0.0
        starts = (other_holds[row_idx, :, 2] > 0.0) | (other_holds[row_idx, :, 3] > 0.0)
        return (state & ~ends) | starts

    # Walk `other_inputs` events using visible timestamps only; hidden rows are applied
    # atomically once the query timestamp reaches their right visible anchor `t_right`.
    j = 0
    for q_pos, t_val in zip(sorted_idx.tolist(), sorted_t.tolist()):
        if any(t_lo < t_val < t_hi for t_lo, t_hi in hidden_spans):
            opp_valid[q_pos] = False
            continue

        while j < n_other:
            if not other_hidden[j]:
                if float(other_times[j]) < t_val:
                    holding = _apply_row(j, holding)
                    j += 1
                    continue
                break
            # Hidden span [j..right-1]: find right visible anchor.
            r = j
            while r < n_other and other_hidden[r]:
                r += 1
            if r < n_other and float(other_times[r]) <= t_val:
                # All hidden events strictly preceded t_right <= t_val; apply in order.
                for h_idx in range(j, r):
                    holding = _apply_row(h_idx, holding)
                j = r
                continue
            break

        # Include holds active up to a release at `t_val` or starting at `t_val`.
        occ = holding.copy()
        k = j
        while k < n_other and (not other_hidden[k]) and float(other_times[k]) == t_val:
            starts = (other_holds[k, :, 2] > 0.0) | (other_holds[k, :, 3] > 0.0)
            occ = occ | starts
            k += 1
        opp_hold[q_pos] = occ.astype(np.float32)

    return opp_hold, opp_valid


def mask_dp(
    crop_1p: HandCrop,
    crop_2p: HandCrop,
    *,
    target_side: int,
    task: DPTask,
    mask: np.ndarray | None = None,
) -> DPExample:
    """Build a zero-leakage Stage 2 example by masking `target_side` before `H3`.

    For unmasked inference pass `task="none", target_side=-1, mask=None`.
    """
    if task == "none":
        if target_side != -1:
            raise ValueError(f'task="none" requires target_side=-1, got {target_side}')
        if mask is not None:
            raise ValueError('task="none" does not accept a mask')
        ex_1p = mask_hand(crop_1p, "placement", np.zeros(len(crop_1p.taps), dtype=bool))
        ex_2p = mask_hand(crop_2p, "placement", np.zeros(len(crop_2p.taps), dtype=bool))
        target_ex: HandExample | None = None
    elif task in ("placement", "timing"):
        if target_side not in (0, 1):
            raise ValueError(f"target_side must be 0 or 1 for task={task!r}, got {target_side}")
        if mask is None:
            raise ValueError(f"mask is required for task={task!r}")
        if target_side == 0:
            ex_1p = mask_hand(crop_1p, task, mask)
            ex_2p = mask_hand(crop_2p, "placement", np.zeros(len(crop_2p.taps), dtype=bool))
            target_ex = ex_1p
        else:
            ex_1p = mask_hand(crop_1p, "placement", np.zeros(len(crop_1p.taps), dtype=bool))
            ex_2p = mask_hand(crop_2p, task, mask)
            target_ex = ex_2p
    else:
        raise ValueError(f"unknown DP task: {task!r}")

    opp_1p, val_1p = opposite_hold_occupancy(
        ex_2p.inputs, ex_1p.inputs.visible_times_ms, ex_1p.inputs.time_hidden
    )
    opp_2p, val_2p = opposite_hold_occupancy(
        ex_1p.inputs, ex_2p.inputs.visible_times_ms, ex_2p.inputs.time_hidden
    )
    inputs = DPInputs(
        hand_1p=ex_1p.inputs,
        hand_2p=ex_2p.inputs,
        opp_hold_1p=opp_1p,
        opp_hold_2p=opp_2p,
        opp_hold_valid_1p=val_1p,
        opp_hold_valid_2p=val_2p,
    )
    return DPExample(inputs=inputs, target_side=target_side, task=task, target_hand=target_ex)


def unmasked_dp_inputs(crop_1p: HandCrop, crop_2p: HandCrop) -> DPInputs:
    """Return strictly visible `DPInputs` for an unmasked inference crop."""
    return mask_dp(crop_1p, crop_2p, target_side=-1, task="none").inputs


def swap_dp_inputs(dp: DPInputs) -> DPInputs:
    """Swap 1P and 2P streams cleanly for exact mirror-invariance checks."""
    return DPInputs(
        hand_1p=dp.hand_2p,
        hand_2p=dp.hand_1p,
        opp_hold_1p=dp.opp_hold_2p,
        opp_hold_2p=dp.opp_hold_1p,
        opp_hold_valid_1p=dp.opp_hold_valid_2p,
        opp_hold_valid_2p=dp.opp_hold_valid_1p,
    )
