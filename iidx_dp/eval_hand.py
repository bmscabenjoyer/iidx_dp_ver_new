"""Fixed-mask single-hand reconstruction diagnostics on validation charts."""

import numpy as np
import torch

from iidx_dp.corpus import Corpus
from iidx_dp.hand_masking import HandExample
from iidx_dp.hand_model import HandModel, collate_inputs
from iidx_dp.hand_objectives import placement_loss
from iidx_dp.hand_sampling import HandSampler

VAL_SEED = 20261225


def validation_set(corpus: Corpus, size: int, timing: bool) -> list[HandExample]:
    """Generate placement first so H1, H2 and H3 see exactly the same masks."""
    sampler = HandSampler(corpus, "val", VAL_SEED)
    rows = [sampler.draw("placement") for _ in range(size)]
    if timing:
        rows.extend(sampler.draw("timing") for _ in range(size))
    return rows


def hold_validation_set(corpus: Corpus, size: int) -> list[HandExample]:
    """Fixed hold-bearing validation placement crops for low-variance hold metrics."""
    if size <= 0:
        return []
    sampler = HandSampler(corpus, "val", VAL_SEED + 1, only_hold_charts=True)
    if not len(sampler.indices):
        return []
    rows = []
    for _ in range(size):
        try:
            rows.append(sampler.draw("placement", require_holds=True))
        except RuntimeError:
            break
    return rows


def _ap(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Non-interpolated AP, evaluating tied scores at a single threshold."""
    if not labels.any():
        return None
    order = np.argsort(-scores)
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    tp = labels[order].cumsum()[ends]
    return float(np.dot(np.diff(np.r_[0, tp]), tp / (ends + 1)) / tp[-1])


def placement_metrics(
    scores: np.ndarray, labels: np.ndarray, eligible: np.ndarray,
) -> dict:
    """Flattened masked rows (N, 8), with scratch at column zero."""
    pred = (scores >= 0) & eligible
    truth = labels > 0.5
    exact = ((pred == truth) | ~eligible).all(axis=1)
    pred_zero = (pred.sum(axis=1) == 0).mean()
    # Force at least one top-1 eligible lane to separate ranking quality from BCE threshold bias.
    masked_scores = np.where(eligible, scores, -np.inf)
    top1_lane = np.argmax(masked_scores, axis=1)
    nonempty_truth = labels.sum(axis=1) > 0
    top1_hit = (
        float(truth[np.arange(len(truth)), top1_lane][nonempty_truth].mean())
        if nonempty_truth.any() else None
    )
    pred_nonempty = pred.copy()
    zero_rows = pred_nonempty.sum(axis=1) == 0
    pred_nonempty[zero_rows, top1_lane[zero_rows]] = True
    exact_nonempty = ((pred_nonempty == truth) | ~eligible).all(axis=1)

    result = {"rows": len(scores)}
    for name, columns in (("scratch", slice(1)), ("key", slice(1, 8))):
        keep = eligible[:, columns]
        result[f"{name}_ap"] = _ap(labels[:, columns][keep], scores[:, columns][keep])
    result["exact"] = float(exact.mean())
    result["exact_nonempty"] = float(exact_nonempty.mean())
    result["pred_zero"] = float(pred_zero)
    result["top1_hit"] = top1_hit
    result["loss"] = float(placement_loss(
        torch.from_numpy(scores), torch.from_numpy(labels), torch.from_numpy(eligible)
    ))
    return result


def timing_metrics(spans: list[tuple[np.ndarray, np.ndarray, float]]) -> dict:
    """Per-span KL and per-hidden-event MAE against equal gap shares."""
    kl = []
    baseline_kl = []
    errors = []
    baseline_errors = []
    for log_probs, target, duration in spans:
        uniform = np.full_like(target, 1 / len(target))
        kl.append(target @ (np.log(target) - log_probs))
        baseline_kl.append(target @ (np.log(target) - np.log(uniform)))
        for shares, dest in ((np.exp(log_probs), errors), (uniform, baseline_errors)):
            offsets = np.cumsum(shares - target)[:-1] * duration
            dest.extend(np.abs(offsets))
    return {
        "spans": len(kl), "rows": len(errors),
        "kl": float(np.mean(kl)), "uniform_kl": float(np.mean(baseline_kl)),
        "mae_ms": float(np.mean(errors)),
        "uniform_mae_ms": float(np.mean(baseline_errors)),
    }


def _collect_predictions(
    model: HandModel, rows: list[HandExample], batch_size: int, device: torch.device,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray, float]]]:
    placement = []
    spans = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        output = model(collate_inputs([e.inputs for e in batch], device))
        taps = output.tap_logits.cpu().numpy()
        gaps = output.gap_logits.cpu() if output.gap_logits is not None else None
        for i, ex in enumerate(batch):
            mask = ex.score_lanes.any(axis=1)
            if mask.any():
                placement.append((
                    taps[i, :len(mask)][mask], ex.tap_labels[mask], ex.score_lanes[mask],
                    ex.inputs.holds.any(axis=(1, 2))[mask],
                ))
            for span in ex.spans:
                if gaps is None:
                    raise ValueError("timing evaluation requires H2/H3")
                scores = gaps[i, span.left:span.left + len(span.shares)]
                spans.append((scores.log_softmax(0).numpy(), span.shares, span.duration_ms))
    return placement, spans


def _hold_breakdown(
    scores: np.ndarray, labels: np.ndarray, eligible: np.ndarray, held: np.ndarray,
) -> dict:
    held = np.asarray(held, dtype=bool)
    has_tap = labels.sum(axis=1) > 0
    subsets = (
        ("with_hold", held),
        ("with_hold_empty", held & ~has_tap),
        ("with_hold_tap", held & has_tap),
        ("without_hold", ~held),
    )
    return {
        name: placement_metrics(scores[sub], labels[sub], eligible[sub]) if sub.any() else None
        for name, sub in subsets
    }


@torch.inference_mode()
def evaluate(
    model: HandModel,
    rows: list[HandExample],
    batch_size: int,
    *,
    hold_rows: list[HandExample] | None = None,
) -> dict:
    """Aggregate across all crops so batch padding cannot affect denominators."""
    device = next(model.parameters()).device
    training = model.training
    model.eval()
    try:
        placement, spans = _collect_predictions(model, rows, batch_size, device)
        hold_placement = (
            _collect_predictions(model, hold_rows, batch_size, device)[0]
            if hold_rows else []
        )
    finally:
        model.train(training)

    report = {}
    if placement:
        scores, labels, eligible, held = map(np.concatenate, zip(*placement))
        report["placement"] = placement_metrics(scores, labels, eligible)
        report.update(_hold_breakdown(scores, labels, eligible, held))
    if hold_placement:
        h_scores, h_labels, h_eligible, h_held = map(np.concatenate, zip(*hold_placement))
        h_report = _hold_breakdown(h_scores, h_labels, h_eligible, h_held)
        report["hold_val"] = {k: h_report[k] for k in ("with_hold", "with_hold_empty", "with_hold_tap")}
    if spans:
        report["timing"] = timing_metrics(spans)
        # Ignore floating-point noise in otherwise equally spaced timestamps.
        irregular = [s for s in spans if np.ptp(s[1]) * s[2] > 0.01]
        report["irregular"] = timing_metrics(irregular) if irregular else None
        k1 = [s for s in spans if len(s[1]) == 2]
        report["timing_k1"] = timing_metrics(k1) if k1 else None
    return report
