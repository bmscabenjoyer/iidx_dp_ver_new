"""Decoder supervision for single-hand masked events."""

import math

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from iidx_dp.hand_masking import HandExample
from iidx_dp.hand_model import HandOutput

# Empirically balances backbone gradient norms between placement (~1.2) and timing KL (~0.05).
DEFAULT_TIMING_WEIGHT = 10.0


def placement_loss(logits: Tensor, labels: Tensor, eligible: Tensor) -> Tensor:
    """BCE per eligible lane plus half the mean CE over nonempty chords."""
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    binary = (bce * eligible).sum() / eligible.sum().clamp_min(1)
    positives = labels * eligible
    count = positives.sum(-1)
    # A finite floor keeps all-masked rows and zero target weights well-defined.
    scores = logits.masked_fill(~eligible, torch.finfo(logits.dtype).min)
    ce = -(positives * scores.log_softmax(-1)).sum(-1) / count.clamp_min(1)
    return binary + 0.5 * ce.sum() / (count > 0).sum().clamp_min(1)


def timing_loss(logits: Tensor, examples: list[HandExample]) -> Tensor:
    """Mean KL over bounded spans, including both anchor gaps."""
    logits = logits.float()
    scores = []
    targets = []
    for row, example in enumerate(examples):
        for span in example.spans:
            scores.append(logits[row, span.left:span.left + len(span.shares)])
            targets.append(span.shares)
    if not scores:
        return logits.sum() * 0
    padded = pad_sequence(scores, batch_first=True, padding_value=-torch.inf)
    shares = np.zeros(tuple(padded.shape), dtype=np.float32)
    for i, target in enumerate(targets):
        shares[i, :len(target)] = target
    truth = torch.as_tensor(shares, device=logits.device)
    log_probs = padded.log_softmax(-1).masked_fill(truth == 0, 0)
    return F.kl_div(log_probs, truth, reduction="batchmean")


def hand_loss(
    output: HandOutput,
    examples: list[HandExample],
    *,
    timing_weight: float = DEFAULT_TIMING_WEIGHT,
) -> Tensor:
    """Combine task means according to the number of supervised crops."""
    if not math.isfinite(timing_weight) or timing_weight <= 0:
        raise ValueError(f"timing_weight must be finite and positive, got {timing_weight}")
    logits = output.tap_logits
    labels = np.zeros(tuple(logits.shape), dtype=np.float32)
    eligible = np.zeros_like(labels, dtype=bool)
    for i, example in enumerate(examples):
        n = len(example.tap_labels)
        labels[i, :n] = example.tap_labels
        eligible[i, :n] = example.score_lanes
    placement = placement_loss(
        logits, torch.as_tensor(labels, device=logits.device),
        torch.as_tensor(eligible, device=logits.device),
    )
    n_time = sum(bool(e.spans) for e in examples)
    if not n_time:
        return placement
    if output.gap_logits is None:
        raise ValueError("timing supervision requires the H2 head")
    timing = timing_loss(output.gap_logits, examples)
    n_place = int(eligible.any(axis=(1, 2)).sum())
    return (placement * n_place + timing_weight * timing * n_time) / (n_place + n_time)
