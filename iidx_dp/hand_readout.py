"""Factorized single-hand retrieval readout: learned pattern/timing + explicit hold axis.

Operates directly on unmasked `HandInputs` (raw physical ms, no 10 ms grid round-trip).
For pattern similarity, CN and HCN are merged into physical key-hold geometry while
preserving BSS/MSS scratch-hold junctions; full CN/HCN distinction remains in raw
`ChartEvents` for downstream difficulty estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from iidx_dp.corpus import HAND_LANES, Corpus
from iidx_dp.hand_masking import HandInputs, TapConflictError, extract_hand, mask_hand
from iidx_dp.hand_model import HandModel, collate_inputs
from iidx_dp.hand_sampling import CROP_MS

LayerName = Literal["local", "mid", "context"]
ReadoutMode = Literal["ms_rate_resid", "mean_std_delta"]

HOLD_AXIS_NAMES: tuple[str, ...] = (
    "key_hold_row_ratio",
    "key_hold_with_tap_ratio",
    "key_hold_start_rate",
    "key_hold_mean_lanes",
    "key_hold_time_frac",
    "scratch_hold_row_ratio",
    "scratch_hold_junction_rate",
    "scratch_hold_time_frac",
)
HOLD_AXIS_DIM: int = len(HOLD_AXIS_NAMES)
DEFAULT_HOLD_WEIGHT: float = 0.25
DEFAULT_RATE_WEIGHT: float = 0.35
DEFAULT_RESID_ALPHA: float = 1.0


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def hold_axis_features(inputs: HandInputs) -> np.ndarray:
    """Compute 8-dim physical hold descriptor directly from unmasked HandInputs.

    Merges CN/HCN (`std | alt`) into physical key-hold state while preserving
    scratch-hold reversal junctions (`end & start` on canonical lane 0).
    """
    n = len(inputs.taps)
    entering = inputs.active_hold_at_start.any(axis=1)
    if n == 0:
        key = entering[1:].any()
        scratch = entering[0]
        return np.array(
            [key, 0, 0, entering[1:].sum(), key, scratch, 0, scratch],
            dtype=np.float32,
        )

    h = inputs.holds  # (L, 8, 5): [in_std, in_alt, start_std, start_alt, end]
    in_active = (h[..., 0] > 0.5) | (h[..., 1] > 0.5)
    starts = (h[..., 2] > 0.5) | (h[..., 3] > 0.5)
    ends = h[..., 4] > 0.5
    any_hold = in_active | starts | ends

    key_in = in_active[:, 1:]
    key_starts = starts[:, 1:]
    key_any = any_hold[:, 1:]
    scr_starts = starts[:, 0]
    scr_ends = ends[:, 0]
    scr_any = any_hold[:, 0]

    has_tap = (inputs.taps > 0.5).any(axis=1)
    times = inputs.visible_times_ms.astype(np.float64)
    if inputs.duration_ms > 0:
        duration_ms = inputs.duration_ms
    else:
        # Older inputs describe only the interval between visible anchors.
        times -= times[0]
        duration_ms = times[-1]
    dur_s = max(duration_ms, 250.0) / 1000.0

    # Each interior interval carries the state entering its right endpoint.
    exiting = (in_active[-1] & ~ends[-1]) | starts[-1]
    states = np.vstack((entering, in_active[1:], exiting))
    dt = np.diff(times, prepend=0.0, append=duration_ms)
    key_frac = scr_frac = 0.0
    if duration_ms > 0:
        key_frac = dt[states[:, 1:].any(axis=1)].sum() / duration_ms
        scr_frac = dt[states[:, 0]].sum() / duration_ms

    return np.array(
        [
            float(key_any.any(axis=1).mean()),
            float((key_any.any(axis=1) & has_tap).mean()),
            float(np.log1p(key_starts.sum() / dur_s)),
            float(key_in.sum(axis=1).mean()),
            key_frac,
            float(scr_any.mean()),
            float(np.log1p((scr_ends & scr_starts).sum() / dur_s)),
            scr_frac,
        ],
        dtype=np.float32,
    )


def _event_rate(inputs: HandInputs) -> float:
    n = len(inputs.taps)
    if n < 2:
        return 0.0
    dur_s = max(float(inputs.visible_times_ms[-1] - inputs.visible_times_ms[0]) / 1000.0, 0.25)
    return (n - 1) / dur_s


def _lane_histogram(inputs: HandInputs) -> np.ndarray:
    if len(inputs.taps) == 0:
        return np.zeros((HAND_LANES,), dtype=np.float64)
    return inputs.taps.mean(axis=0).astype(np.float64)


def _pool_sequences(seqs: list[np.ndarray], mode: ReadoutMode) -> np.ndarray:
    if not seqs:
        raise ValueError("seqs must be non-empty")
    channels = int(seqs[0].shape[1])
    out_dim = channels * (3 if mode == "mean_std_delta" else 2)
    out = np.zeros((len(seqs), out_dim), dtype=np.float64)
    for i, seq in enumerate(seqs):
        if len(seq) == 0:
            continue
        mu = seq.mean(axis=0)
        sd = seq.std(axis=0)
        if mode == "mean_std_delta":
            dh_sd = (seq[1:] - seq[:-1]).std(axis=0) if len(seq) >= 2 else np.zeros((channels,), dtype=np.float64)
            out[i] = np.concatenate((mu, sd, dh_sd))
        else:
            out[i] = np.concatenate((mu, sd))
    return out


@torch.inference_mode()
def extract_hand_sequences(
    model: HandModel,
    rows: list[HandInputs],
    *,
    layer: LayerName = "mid",
    batch_size: int = 32,
) -> list[np.ndarray]:
    """Return unpadded per-event float64 sequences `(L_i, C)` from `layer`."""
    if layer not in ("local", "mid", "context"):
        raise ValueError(f"unknown layer {layer!r}")
    device = next(model.parameters()).device
    training = model.training
    model.eval()
    seqs: list[np.ndarray] = []
    try:
        for start in range(0, len(rows), batch_size):
            sub = rows[start : start + batch_size]
            batch = collate_inputs(sub, device)
            out = model(batch)
            if layer == "mid":
                if out.mid is None:
                    raise ValueError('layer="mid" requires HandModel with transformer_layers >= 2')
                tensor = out.mid
            else:
                tensor = out.local if layer == "local" else out.context
            arr = tensor.cpu().numpy().astype(np.float64)
            for i, row in enumerate(sub):
                seqs.append(arr[i, : len(row.taps)])
    finally:
        model.train(training)
    return seqs


@dataclass(frozen=True)
class HandReadoutCalibrator:
    """Train-fitted centering, optional lane residualization/rate, and hold scaler."""

    layer: LayerName
    mode: ReadoutMode
    pattern_mean: np.ndarray  # (D,) float64
    lane_mean: np.ndarray  # (8,) float64
    lane_proj: np.ndarray  # (8, D) float64
    resid_alpha: float
    rate_mean: float
    rate_std: float
    rate_weight: float
    hold_mean: np.ndarray  # (8,) float64
    hold_std: np.ndarray  # (8,) float64

    @classmethod
    def fit(
        cls,
        seqs: list[np.ndarray],
        inputs: list[HandInputs],
        *,
        layer: LayerName = "mid",
        mode: ReadoutMode = "ms_rate_resid",
        resid_alpha: float | None = None,
        rate_weight: float | None = None,
        ridge_lambda: float = 1e-2,
    ) -> HandReadoutCalibrator:
        if len(seqs) != len(inputs) or not seqs:
            raise ValueError("seqs and inputs must be non-empty and equal length")
        if mode not in ("ms_rate_resid", "mean_std_delta"):
            raise ValueError(f"unknown readout mode {mode!r}")
        alpha = (DEFAULT_RESID_ALPHA if mode == "ms_rate_resid" else 0.0) if resid_alpha is None else float(resid_alpha)
        r_weight = (DEFAULT_RATE_WEIGHT if mode == "ms_rate_resid" else 0.0) if rate_weight is None else float(rate_weight)

        pooled = _pool_sequences(seqs, mode)
        pattern_mean = pooled.mean(axis=0)
        centered = pooled - pattern_mean

        lane_hist = np.stack([_lane_histogram(r) for r in inputs], axis=0)
        lane_mean = lane_hist.mean(axis=0)
        lane_c = lane_hist - lane_mean
        gram = lane_c.T @ lane_c + float(ridge_lambda) * len(lane_c) * np.eye(HAND_LANES)
        lane_proj = np.linalg.solve(gram, lane_c.T @ centered)

        rates = np.log1p([_event_rate(r) for r in inputs])
        rate_mean = float(rates.mean())
        rate_std = float(max(rates.std(), 1e-6))

        holds = np.stack([hold_axis_features(r).astype(np.float64) for r in inputs], axis=0)
        hold_mean = holds.mean(axis=0)
        hold_std = np.maximum(holds.std(axis=0), 1e-4)

        return cls(
            layer=layer,
            mode=mode,
            pattern_mean=pattern_mean,
            lane_mean=lane_mean,
            lane_proj=lane_proj,
            resid_alpha=alpha,
            rate_mean=rate_mean,
            rate_std=rate_std,
            rate_weight=r_weight,
            hold_mean=hold_mean,
            hold_std=hold_std,
        )

    def transform(self, seqs: list[np.ndarray], inputs: list[HandInputs]) -> dict[str, np.ndarray]:
        """Return L2-normalized `{'pattern': (N, D), 'hold': (N, 8)}` float32 axes."""
        if len(seqs) != len(inputs) or not seqs:
            raise ValueError("seqs and inputs must be non-empty and equal length")
        pooled = _pool_sequences(seqs, self.mode)
        vec = pooled - self.pattern_mean
        if self.resid_alpha > 0.0:
            lane_c = np.stack([_lane_histogram(r) for r in inputs], axis=0) - self.lane_mean
            vec = vec - self.resid_alpha * (lane_c @ self.lane_proj)
        vec = _l2_normalize(vec)
        if self.rate_weight > 0.0:
            rates = np.log1p([_event_rate(r) for r in inputs])
            rate_col = ((rates - self.rate_mean) / self.rate_std)[:, None] * self.rate_weight
            vec = _l2_normalize(np.concatenate((vec, rate_col), axis=1))

        holds = np.stack([hold_axis_features(r).astype(np.float64) for r in inputs], axis=0)
        hold_z = _l2_normalize((holds - self.hold_mean) / self.hold_std)
        return {
            "pattern": vec.astype(np.float32),
            "hold": hold_z.astype(np.float32),
        }

    def save(self, path: Path) -> None:
        """Persist calibrator to a pickle-free `.npz` file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            layer=np.array(self.layer, dtype="U16"),
            mode=np.array(self.mode, dtype="U32"),
            pattern_mean=self.pattern_mean,
            lane_mean=self.lane_mean,
            lane_proj=self.lane_proj,
            resid_alpha=np.array(self.resid_alpha, dtype=np.float64),
            rate_mean=np.array(self.rate_mean, dtype=np.float64),
            rate_std=np.array(self.rate_std, dtype=np.float64),
            rate_weight=np.array(self.rate_weight, dtype=np.float64),
            hold_mean=self.hold_mean,
            hold_std=self.hold_std,
        )

    @classmethod
    def load(cls, path: Path) -> HandReadoutCalibrator:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                layer=str(data["layer"].item()),
                mode=str(data["mode"].item()),
                pattern_mean=np.array(data["pattern_mean"], dtype=np.float64),
                lane_mean=np.array(data["lane_mean"], dtype=np.float64),
                lane_proj=np.array(data["lane_proj"], dtype=np.float64),
                resid_alpha=float(data["resid_alpha"].item()),
                rate_mean=float(data["rate_mean"].item()),
                rate_std=float(data["rate_std"].item()),
                rate_weight=float(data["rate_weight"].item()),
                hold_mean=np.array(data["hold_mean"], dtype=np.float64),
                hold_std=np.array(data["hold_std"], dtype=np.float64),
            )


def factorized_hand_similarity(
    query_axes: dict[str, np.ndarray],
    cand_axes: dict[str, np.ndarray],
    *,
    hold_weight: float = DEFAULT_HOLD_WEIGHT,
) -> np.ndarray:
    """Weighted cosine similarity `(N_q, N_c)` combining learned pattern and explicit hold axes."""
    if not (0.0 <= hold_weight <= 1.0):
        raise ValueError(f"hold_weight must be in [0, 1], got {hold_weight}")
    q_pat = _l2_normalize(query_axes["pattern"].astype(np.float64))
    c_pat = _l2_normalize(cand_axes["pattern"].astype(np.float64))
    sim = (1.0 - hold_weight) * (q_pat @ c_pat.T)
    if hold_weight > 0.0:
        q_hold = _l2_normalize(query_axes["hold"].astype(np.float64))
        c_hold = _l2_normalize(cand_axes["hold"].astype(np.float64))
        sim = sim + hold_weight * (q_hold @ c_hold.T)
    return sim.astype(np.float32)


def symmetric_maxsim(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    *,
    token_mean: np.ndarray | None = None,
    window: int = 3,
) -> float:
    """Symmetric Chamfer/MaxSim over sliding `window`-event motifs for candidate re-ranking."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if len(seq_a) == 0 or len(seq_b) == 0:
        return 0.0
    if seq_a.shape[1] != seq_b.shape[1]:
        raise ValueError(f"channel mismatch: {seq_a.shape[1]} vs {seq_b.shape[1]}")

    eff = min(window, len(seq_a), len(seq_b))
    expected_dim = eff * seq_a.shape[1]
    if token_mean is not None and token_mean.shape[-1] != expected_dim:
        raise ValueError(f"token_mean dim ({token_mean.shape[-1]}) != expected ({expected_dim})")

    def _window_tokens(seq: np.ndarray) -> np.ndarray:
        if eff == 1:
            toks = seq
        else:
            toks = np.concatenate([seq[i : len(seq) - eff + 1 + i] for i in range(eff)], axis=1)
        if token_mean is not None:
            toks = toks - token_mean
        return _l2_normalize(toks)

    ua = _window_tokens(seq_a)
    ub = _window_tokens(seq_b)
    sim = ua @ ub.T
    return 0.5 * (float(sim.max(axis=1).mean()) + float(sim.max(axis=0).mean()))


def sample_train_unmasked_inputs(
    corpus: Corpus,
    *,
    n_crops: int = 512,
    seed: int = 20261225,
) -> list[HandInputs]:
    """Sample unmasked IIDX DP10-12 train crops strictly from the `train` split."""
    table = corpus.table("train")
    keep = (table.source == "iidx_dp") & table.level.isin([10, 11, 12])
    indices = corpus.chart_indices("train")[keep.to_numpy()]
    if not len(indices):
        raise ValueError("no IIDX DP10-12 charts in train")
    rng = np.random.default_rng(seed)
    inputs: list[HandInputs] = []
    attempts = 0
    while len(inputs) < n_crops and attempts < n_crops * 16:
        attempts += 1
        ev = corpus.events(int(rng.choice(indices)))
        if len(ev) == 0:
            continue
        first, last = float(ev.times_ms[0]), float(ev.times_ms[-1])
        lo = max(0.0, first - 0.1 * CROP_MS)
        hi = max(lo, last - 0.9 * CROP_MS)
        start = 0.0 if last < CROP_MS else (float(rng.uniform(lo, hi)) if hi > lo else lo)
        crop = extract_hand(ev, int(rng.integers(2)), start, start + CROP_MS)
        if len(crop.taps) < 4:
            continue
        try:
            ex = mask_hand(crop, "placement", np.zeros(len(crop.taps), dtype=bool))
        except TapConflictError:
            continue
        inputs.append(ex.inputs)
    if not inputs:
        raise RuntimeError("No valid train crops available to fit hand readout")
    return inputs


def fit_hand_readout_from_corpus(
    model: HandModel,
    corpus: Corpus,
    *,
    layer: LayerName = "mid",
    mode: ReadoutMode = "ms_rate_resid",
    n_crops: int = 512,
    seed: int = 20261225,
    resid_alpha: float | None = None,
    rate_weight: float | None = None,
) -> HandReadoutCalibrator:
    """Fit a `HandReadoutCalibrator` strictly on unmasked IIDX DP10-12 train crops."""
    train_inputs = sample_train_unmasked_inputs(corpus, n_crops=n_crops, seed=seed)
    train_seqs = extract_hand_sequences(model, train_inputs, layer=layer)
    return HandReadoutCalibrator.fit(
        train_seqs,
        train_inputs,
        layer=layer,
        mode=mode,
        resid_alpha=resid_alpha,
        rate_weight=rate_weight,
    )
