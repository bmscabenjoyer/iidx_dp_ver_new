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
    other_crop: HandCrop,
    visible_times_ms: np.ndarray,
    time_hidden: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute binary 8-lane hold occupancy on `other_crop` at visible query times.

    Zero-leakage invariant: rows with `time_hidden[i] == True` receive all-zero
    occupancy and `opp_hold_valid[i] == False` without reading hidden timestamps.
    """
    n = len(visible_times_ms)
    if len(time_hidden) != n:
        raise ValueError("visible_times_ms and time_hidden must have equal length")

    opp_hold = np.zeros((n, HAND_LANES), dtype=np.float32)
    opp_valid = ~np.asarray(time_hidden, dtype=bool)
    visible_idx = np.flatnonzero(opp_valid)
    if len(visible_idx) == 0:
        return opp_hold, opp_valid

    # Sort visible query timestamps so the single forward walk handles any order/ties.
    q_times = np.asarray(visible_times_ms, dtype=np.float32)[visible_idx]
    order = np.argsort(q_times, kind="mergesort")
    sorted_idx = visible_idx[order]
    sorted_t = q_times[order]

    holding = (other_crop.active_hold_at_start.sum(axis=1) > 0.0).astype(bool)
    other_times = other_crop.times_ms
    other_holds = other_crop.holds
    n_other = len(other_times)

    # Track `j` = first event in `other_crop` with time >= current query time `t`.
    j = 0
    for q_pos, t_val in zip(sorted_idx.tolist(), sorted_t.tolist()):
        while j < n_other and float(other_times[j]) < t_val:
            ends = other_holds[j, :, 4] > 0.0
            starts = (other_holds[j, :, 2] > 0.0) | (other_holds[j, :, 3] > 0.0)
            holding = (holding & ~ends) | starts
            j += 1

        # Include holds active up to a release at `t_val` or starting at `t_val`.
        occ = holding.copy()
        k = j
        while k < n_other and float(other_times[k]) == t_val:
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
        crop_2p, ex_1p.inputs.visible_times_ms, ex_1p.inputs.time_hidden
    )
    opp_2p, val_2p = opposite_hold_occupancy(
        crop_1p, ex_2p.inputs.visible_times_ms, ex_2p.inputs.time_hidden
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
