"""Masked two-hand reconstruction loss and fixed validation diagnostics."""

import math

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from iidx_dp.corpus import Corpus
from iidx_dp.dp_masking import DPExample
from iidx_dp.dp_model import DPFusionModel, DPOutput, collate_dp_inputs
from iidx_dp.dp_sampling import DPSampler
from iidx_dp.eval_hand import _hold_breakdown, evaluate, placement_metrics, timing_metrics
from iidx_dp.hand_masking import HandExample
from iidx_dp.hand_model import HandModel
from iidx_dp.hand_objectives import DEFAULT_TIMING_WEIGHT, placement_loss, timing_loss

DP_VAL_SEED = 20261226
_ASYNC_KEYS = ("placement", "timing", "irregular", "timing_k1")


def _target(ex: DPExample) -> HandExample:
    if ex.target_hand is None or ex.target_side not in (0, 1):
        raise ValueError("expected a masked target_hand and target_side 0 or 1")
    return ex.target_hand


def dp_loss(
    output: DPOutput,
    examples: list[DPExample],
    *,
    timing_weight: float = DEFAULT_TIMING_WEIGHT,
) -> Tensor:
    """Pool eligible lanes and bounded spans, then weight task means by crop count."""
    if not math.isfinite(timing_weight) or timing_weight <= 0:
        raise ValueError(f"timing_weight must be finite and positive, got {timing_weight}")
    taps = (output.tap_logits_1p, output.tap_logits_2p)
    gaps = (output.gap_logits_1p, output.gap_logits_2p)
    logits, labels, eligible = [], [], []
    gap_rows, timed = [], []
    for i, ex in enumerate(examples):
        target = _target(ex)
        mask = target.score_lanes.any(axis=1)
        if mask.any():
            logits.append(taps[ex.target_side][i, :len(mask)][mask])
            labels.append(target.tap_labels[mask])
            eligible.append(target.score_lanes[mask])
        if target.spans:
            gap_rows.append(gaps[ex.target_side][i])
            timed.append(target)

    n_place, n_time = len(logits), len(timed)
    device = taps[0].device
    if n_place:
        placement = placement_loss(
            torch.cat(logits), torch.as_tensor(np.concatenate(labels), device=device),
            torch.as_tensor(np.concatenate(eligible), device=device),
        )
    else:
        placement = taps[0][:0].sum()
    # Stream lengths differ. Only the bounded slices inside timing_loss are scored.
    if not n_time:
        return placement
    timing = timing_loss(pad_sequence(gap_rows, batch_first=True), timed)
    return (placement * n_place + timing_weight * timing * n_time) / (n_place + n_time)


def dp_validation_set(corpus: Corpus, size: int) -> list[DPExample]:
    sampler = DPSampler(corpus, "val", DP_VAL_SEED)
    rows = [sampler.draw("placement") for _ in range(size)]
    rows.extend(sampler.draw("timing") for _ in range(size))
    return rows


def dp_hold_validation_set(corpus: Corpus, size: int) -> list[DPExample]:
    if size <= 0:
        return []
    sampler = DPSampler(corpus, "val", DP_VAL_SEED + 1, only_hold_charts=True)
    rows = []
    for _ in range(size):
        try:
            rows.append(sampler.draw("placement", require_holds=True))
        except RuntimeError:
            break
    return rows


def dp_async_validation_set(corpus: Corpus, size: int) -> list[DPExample]:
    if size <= 0:
        return []
    sampler = DPSampler(corpus, "val", DP_VAL_SEED + 2)
    rows = []
    for task in ("placement", "timing"):
        for _ in range(size):
            try:
                rows.append(sampler.draw(task, require_async=True))
            except RuntimeError:
                break
    return rows


def _opp_hold_rows(rows: list[DPExample]) -> np.ndarray:
    """Return boolean mask over scored placement rows where the opposite hand holds any lane."""
    flags = []
    for ex in rows:
        target = _target(ex)
        mask = target.score_lanes.any(axis=1)
        if mask.any():
            opp = ex.inputs.opp_hold_1p if ex.target_side == 0 else ex.inputs.opp_hold_2p
            flags.append(opp[mask].any(axis=1))
    return np.concatenate(flags) if flags else np.zeros(0, dtype=bool)


def _metrics(model: DPFusionModel, rows: list[DPExample], batch_size: int) -> tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
    device = next(model.parameters()).device
    placement, spans = [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        output = model(collate_dp_inputs([ex.inputs for ex in batch], device))
        taps = (output.tap_logits_1p.cpu().numpy(), output.tap_logits_2p.cpu().numpy())
        gaps = (output.gap_logits_1p.cpu(), output.gap_logits_2p.cpu())
        for i, ex in enumerate(batch):
            target = _target(ex)
            mask = target.score_lanes.any(axis=1)
            if mask.any():
                placement.append((
                    taps[ex.target_side][i, :len(mask)][mask],
                    target.tap_labels[mask], target.score_lanes[mask],
                    target.inputs.holds.any(axis=(1, 2))[mask],
                ))
            for span in target.spans:
                scores = gaps[ex.target_side][i, span.left:span.left + len(span.shares)]
                spans.append((scores.log_softmax(0).numpy(), span.shares, span.duration_ms))

    report = {}
    arrays = None
    if placement:
        arrays = tuple(map(np.concatenate, zip(*placement)))
        report["placement"] = placement_metrics(*arrays[:3])
        report.update(_hold_breakdown(*arrays))
    if spans:
        report["timing"] = timing_metrics(spans)
        irregular = [s for s in spans if np.ptp(s[1]) * s[2] > 0.01]
        report["irregular"] = timing_metrics(irregular) if irregular else None
        k1 = [s for s in spans if len(s[1]) == 2]
        report["timing_k1"] = timing_metrics(k1) if k1 else None
    return report, arrays


def _hold_val_summary(
    holds_report: dict,
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    opp_mask: np.ndarray,
) -> dict:
    scores, labels, eligible, _held = arrays
    return {
        "placement": holds_report["placement"],
        "with_hold": holds_report["with_hold"],
        "with_hold_empty": holds_report["with_hold_empty"],
        "with_hold_tap": holds_report["with_hold_tap"],
        "with_opp_hold": (
            placement_metrics(scores[opp_mask], labels[opp_mask], eligible[opp_mask])
            if opp_mask.any() else None
        ),
    }


@torch.inference_mode()
def evaluate_dp(
    model: DPFusionModel,
    rows: list[DPExample],
    batch_size: int,
    *,
    hold_rows: list[DPExample] | None = None,
    async_rows: list[DPExample] | None = None,
) -> dict:
    """Evaluate only the masked side of each two-hand crop."""
    training = model.training
    model.eval()
    try:
        report, _ = _metrics(model, rows, batch_size)
        if hold_rows:
            holds, hold_arrays = _metrics(model, hold_rows, batch_size)
            if hold_arrays is not None:
                report["hold_val"] = _hold_val_summary(holds, hold_arrays, _opp_hold_rows(hold_rows))
        if async_rows:
            subset, _ = _metrics(model, async_rows, batch_size)
            report["async_val"] = {k: subset.get(k) for k in _ASYNC_KEYS}
        return report
    finally:
        model.train(training)


@torch.inference_mode()
def evaluate_frozen_h3_baseline(
    hand_encoder: HandModel,
    rows: list[DPExample],
    batch_size: int,
    *,
    hold_rows: list[DPExample] | None = None,
    async_rows: list[DPExample] | None = None,
) -> dict:
    """Score H3 alone with identical target hands, timestamps and masks."""
    from iidx_dp.eval_hand import _collect_predictions

    report = evaluate(hand_encoder, [_target(ex) for ex in rows], batch_size)
    if hold_rows:
        device = next(hand_encoder.parameters()).device
        training = hand_encoder.training
        hand_encoder.eval()
        try:
            hold_pred, _ = _collect_predictions(
                hand_encoder, [_target(ex) for ex in hold_rows], batch_size, device
            )
        finally:
            hand_encoder.train(training)
        if hold_pred:
            arrays = tuple(map(np.concatenate, zip(*hold_pred)))
            holds = {"placement": placement_metrics(*arrays[:3]), **_hold_breakdown(*arrays)}
            report["hold_val"] = _hold_val_summary(holds, arrays, _opp_hold_rows(hold_rows))
    if async_rows:
        subset = evaluate(hand_encoder, [_target(ex) for ex in async_rows], batch_size)
        report["async_val"] = {k: subset.get(k) for k in _ASYNC_KEYS}
    return report
