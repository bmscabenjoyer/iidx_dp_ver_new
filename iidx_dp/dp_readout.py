"""Mirror-invariant retrieval axes for unmasked, canonical two-hand events."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch

from iidx_dp.corpus import Corpus
from iidx_dp.dp_masking import DPInputs, extract_dp_window, mask_dp
from iidx_dp.dp_model import DPFusionModel, collate_dp_inputs
from iidx_dp.dp_sampling import CROP_MS, DPSampler
from iidx_dp.hand_masking import HandInputs, TapConflictError, TiedTimestampError
from iidx_dp.hand_model import HandOutput
from iidx_dp.hand_readout import HandReadoutCalibrator, _l2_normalize, hold_axis_features

DP_EXPLICIT_DIM = 24
DEFAULT_DP_WEIGHTS = {"hand_pattern": 0.40, "dp_coord": 0.35, "dp_explicit": 0.25}
DP_COORD_LAYERS = ("mid", "final")
SeqPair = tuple[np.ndarray, np.ndarray]


def grouped_event_log_rate(times_ms: np.ndarray) -> float:
    """Return log1p grouped-event rate with a 250 ms effective span floor."""
    times = np.asarray(times_ms, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("times_ms must be 1-D")
    if not np.isfinite(times).all():
        raise ValueError("times_ms must be finite")
    if len(times) == 0:
        return 0.0
    times = np.sort(times)
    groups = [float(times[0])]
    for t in times[1:]:
        if float(t) - groups[-1] > 0.5:
            groups.append(float(t))
    g_count = len(groups)
    if g_count < 2:
        return 0.0
    span_s = max((groups[-1] - groups[0]) / 1000.0, 0.25)
    return float(math.log1p((g_count - 1) / span_s))


def _symmetric(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate((0.5 * (a + b), np.abs(a - b)))


def _group_features(a: HandInputs, b: HandInputs) -> tuple[float, float, float]:
    # Anchor each group at its earliest time. Swapping sides only exchanges
    # singleton labels, preserving every inequality and both-hand intersection.
    events = sorted(
        (float(t), side, tap[0] > 0.5)
        for side, hand in enumerate((a, b))
        for t, tap in zip(hand.visible_times_ms, hand.taps)
    )
    times = []
    sides = []
    scratches = []
    for t, side, scratch in events:
        if not times or t - times[-1] > 0.5:
            times.append(t)
            sides.append(set())
            scratches.append(set())
        sides[-1].add(side)
        if scratch:
            scratches[-1].add(side)
    alternations = sum(
        len(x) == len(y) == 1 and x != y for x, y in zip(sides, sides[1:])
    )
    intervals = len(times) - 1
    rate = grouped_event_log_rate(np.array([e[0] for e in events], dtype=np.float64))
    both = sum(len(s) == 2 for s in scratches) / max(len(times), 1)
    return alternations / max(intervals, 1), rate, both


def dp_explicit_features(dp: DPInputs) -> np.ndarray:
    """Return 16 symmetric hold and 8 coordination features as (24,) float32."""
    a, b = dp.hand_1p, dp.hand_2p
    holds = _symmetric(hold_axis_features(a), hold_axis_features(b))
    n1, n2 = len(a.taps), len(b.taps)
    n = n1 + n2
    if not n:
        return np.r_[holds, np.zeros(8, dtype=np.float32)]

    cross = bilateral = scratch = 0
    for hand, opp in ((a, dp.opp_hold_1p), (b, dp.opp_hold_2p)):
        other = opp.any(axis=1)
        own = hand.holds[..., :4].any(axis=(1, 2))
        cross += other.sum()
        bilateral += (own & other).sum()
        scratch += (hand.taps[:, 0] > 0.5).sum()

    # A swap transposes the distance matrix, exchanging the two integer counts.
    dt = np.abs(a.visible_times_ms[:, None].astype(np.float64) - b.visible_times_ms)

    def sync(matches: np.ndarray) -> float:
        return (matches.any(axis=0).sum() + matches.any(axis=1).sum()) / n

    alt, rate, both = _group_features(a, b)
    coord = np.array([
        cross / n, bilateral / n, sync(dt <= 18), sync(dt < 1),
        alt, 1 - abs(n1 - n2) / n, rate, scratch / n + 0.5 * both,
    ], dtype=np.float32)
    return np.concatenate((holds, coord))


@torch.inference_mode()
def extract_dp_sequences(
    model: DPFusionModel, rows: list[DPInputs], *, coord_layer: str = "mid",
    batch_size: int = 32,
) -> tuple[list[SeqPair], list[SeqPair]]:
    """Return unpadded H3 mid and fused float32 (L, channels) pairs per crop."""
    if coord_layer not in DP_COORD_LAYERS or batch_size < 1:
        raise ValueError("expected coord_layer 'mid' or 'final' and positive batch_size")
    device = next(model.parameters()).device
    training = model.training
    hands, coords = [], []
    mids = []

    def capture(module: torch.nn.Module, args: tuple, out: HandOutput) -> None:
        assert out.mid is not None
        mids.append(out.mid)

    # Fusion invokes the shared encoder in 1P, 2P order.
    hook = model.hand_encoder.register_forward_hook(capture)
    try:
        model.eval()
        for start in range(0, len(rows), batch_size):
            sub = rows[start : start + batch_size]
            mids.clear()
            out = model(collate_dp_inputs(sub, device))
            fused = (
                (out.mid_1p, out.mid_2p) if coord_layer == "mid" else (out.h_1p, out.h_2p)
            )
            for tensors, dest in ((mids, hands), (fused, coords)):
                a, b = (t.float().cpu().numpy() for t in tensors)
                for i, row in enumerate(sub):
                    n1, n2 = len(row.hand_1p.taps), len(row.hand_2p.taps)
                    dest.append((a[i, :n1], b[i, :n2]))
    finally:
        hook.remove()
        model.train(training)
    return hands, coords


def _pool_hand_seq(seq: np.ndarray) -> np.ndarray:
    x = seq.astype(np.float64, copy=False)
    if not len(x):
        return np.zeros(3 * x.shape[1])
    delta = np.abs(np.diff(x, axis=0)).mean(0) if len(x) > 1 else np.zeros_like(x[0])
    return np.concatenate((x.mean(0), x.std(0), delta))


def _descriptors(
    hands: list[SeqPair], coords: list[SeqPair], rows: list[DPInputs],
) -> tuple[np.ndarray, np.ndarray]:
    if not rows or not len(hands) == len(coords) == len(rows):
        raise ValueError("sequences and inputs must be non-empty and equal length")
    pooled = [_symmetric(_pool_hand_seq(a), _pool_hand_seq(b)) for a, b in coords]
    explicit = [dp_explicit_features(row) for row in rows]
    return np.stack(pooled), np.asarray(explicit, dtype=np.float64)


@dataclass(frozen=True)
class DPReadoutCalibrator:
    """Train-fitted centers and scales for three independent cosine axes."""

    coord_layer: str
    hand_calibrator: HandReadoutCalibrator
    coord_mean: np.ndarray  # (6 * D,) float64
    rate_mean: float
    rate_std: float
    explicit_mean: np.ndarray  # (24,) float64
    explicit_std: np.ndarray  # (24,) float64
    rate_weight: float = 0.35

    @classmethod
    def fit(
        cls, hand_seqs: list[SeqPair], coord_seqs: list[SeqPair], inputs: list[DPInputs],
        *, hand_calibrator: HandReadoutCalibrator, coord_layer: str = "mid",
        rate_weight: float = 0.35,
    ) -> DPReadoutCalibrator:
        if coord_layer not in DP_COORD_LAYERS:
            raise ValueError(f"unknown coord_layer {coord_layer!r}")
        pooled, explicit = _descriptors(hand_seqs, coord_seqs, inputs)
        rates = explicit[:, -2]
        return cls(
            coord_layer, hand_calibrator, pooled.mean(0),
            float(rates.mean()), max(float(rates.std()), 1e-6),
            explicit.mean(0), np.maximum(explicit.std(0), 1e-4), rate_weight,
        )

    def transform(
        self, hand_seqs: list[SeqPair], coord_seqs: list[SeqPair], inputs: list[DPInputs],
    ) -> dict[str, np.ndarray]:
        """Return L2-normalized float32 axes, with zero patterns for silent hands."""
        pooled, explicit = _descriptors(hand_seqs, coord_seqs, inputs)
        cal = self.hand_calibrator

        def pattern(seq: np.ndarray, hand: HandInputs) -> np.ndarray:
            if not len(seq):
                width = len(cal.pattern_mean) + int(cal.rate_weight > 0)
                return np.zeros(width, dtype=np.float32)
            return cal.transform([seq], [hand])["pattern"][0]

        patterns = np.stack([
            _symmetric(pattern(a, row.hand_1p), pattern(b, row.hand_2p))
            for (a, b), row in zip(hand_seqs, inputs)
        ])
        rate = (explicit[:, -2] - self.rate_mean) / self.rate_std
        centered = _l2_normalize(pooled - self.coord_mean)
        coord = np.column_stack((centered, self.rate_weight * rate))
        z = (explicit - self.explicit_mean) / self.explicit_std
        return {
            "hand_pattern": _l2_normalize(patterns).astype(np.float32),
            "dp_coord": _l2_normalize(coord).astype(np.float32),
            "dp_explicit": _l2_normalize(z).astype(np.float32),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = vars(self).copy()
        hand = data.pop("hand_calibrator")
        data.update({f"hand_{k}": v for k, v in vars(hand).items()})
        np.savez(path, **data)

    @classmethod
    def load(cls, path: Path) -> DPReadoutCalibrator:
        with np.load(path, allow_pickle=False) as data:
            dp, hand = {}, {}
            for key, arr in data.items():
                target = hand if key.startswith("hand_") else dp
                target[key.removeprefix("hand_")] = arr.item() if arr.ndim == 0 else arr
        return cls(hand_calibrator=HandReadoutCalibrator(**hand), **dp)


def fit_dp_readout_from_corpus(
    model: DPFusionModel, corpus: Corpus, *, coord_layer: str = "mid",
    n_crops: int | None = None, center_crops: int = 512,
    seed: int = 20261226, device: str = "cpu",
) -> DPReadoutCalibrator:
    """Use DPSampler's positional IIDX DP10-12 train filter without masking."""
    target_crops = center_crops if n_crops is None else n_crops
    if target_crops < 1:
        raise ValueError("crops must be positive")
    model.to(device)
    sampler = DPSampler(corpus, "train", seed)
    rng = sampler.rng
    rows = []
    for _ in range(target_crops * 16):
        ev = corpus.events(int(rng.choice(sampler.indices)))
        if not len(ev):
            continue
        lo = max(0.0, ev.times_ms[0] - 0.1 * CROP_MS)
        hi = max(lo, ev.times_ms[-1] - 0.9 * CROP_MS)
        start = 0.0 if ev.times_ms[-1] < CROP_MS else rng.uniform(lo, hi)
        crops = extract_dp_window(ev, start, start + CROP_MS)
        if not any(len(c.taps) for c in crops):
            continue
        try:
            rows.append(mask_dp(*crops, target_side=-1, task="none").inputs)
        except (TapConflictError, TiedTimestampError):
            continue
        if len(rows) == target_crops:
            break
    if not rows:
        raise RuntimeError("No valid train crops available to fit DP readout")
    hands, coords = extract_dp_sequences(model, rows, coord_layer=coord_layer)
    pairs = [(s, h) for pair, row in zip(hands, rows)
             for s, h in zip(pair, (row.hand_1p, row.hand_2p)) if len(s)]
    seqs, inputs = zip(*pairs)
    cal = HandReadoutCalibrator.fit(list(seqs), list(inputs))
    return DPReadoutCalibrator.fit(
        hands, coords, rows, hand_calibrator=cal, coord_layer=coord_layer,
    )


def factorized_dp_similarity(
    query_axes: dict[str, np.ndarray], cand_axes: dict[str, np.ndarray],
    *, weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Return weighted cosine similarities (N_q, N_c) as float32."""
    weights = DEFAULT_DP_WEIGHTS if weights is None else weights
    total = sum(weights.values())
    if not np.isfinite(total) or total <= 0 or min(weights.values()) < 0:
        raise ValueError("weights must be finite, non-negative and have positive sum")
    scores = 0.0
    for key, weight in weights.items():
        if key not in query_axes or key not in cand_axes:
            raise ValueError(f"missing axis {key!r}")
        q = _l2_normalize(query_axes[key].astype(np.float64))
        c = _l2_normalize(cand_axes[key].astype(np.float64))
        scores += (weight / total) * (q @ c.T)
    return scores.astype(np.float32)
