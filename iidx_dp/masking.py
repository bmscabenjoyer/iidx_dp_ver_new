"""Zero-leakage pre-CNN span masking for Stage 1 Masked Span Reconstruction.

Samples contiguous time spans (default 400-1,200 ms, wider than the CNN stem's
~420 ms receptive field) with ~70% joint both-hand masking and ~30% single-hand
masking. Masked lane channels are strictly zeroed before entering the CNN while
shared rhythm/BPM channels remain visible as rhythmic scaffolding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpanMaskConfig:
    """Hyperparameters for pre-CNN temporal span masking (in 10 ms frame units)."""

    mask_ratio: float = 0.35
    min_span_frames: int = 40   # 400 ms at 10 ms/frame
    max_span_frames: int = 120  # 1200 ms at 10 ms/frame
    joint_prob: float = 0.70    # ~70% both-hand spans, ~30% single-hand spans

    def __post_init__(self) -> None:
        if not (0.0 < self.mask_ratio < 1.0):
            raise ValueError(f"mask_ratio must be in (0, 1), got {self.mask_ratio}")
        if not (1 <= self.min_span_frames <= self.max_span_frames):
            raise ValueError(
                f"min_span_frames={self.min_span_frames} and max_span_frames={self.max_span_frames} "
                "must satisfy 1 <= min_span_frames <= max_span_frames"
            )
        if not (0.0 <= self.joint_prob <= 1.0):
            raise ValueError(f"joint_prob must be in [0, 1], got {self.joint_prob}")


def sample_span_masks(
    n_frames: int,
    rng: np.random.Generator,
    cfg: SpanMaskConfig = SpanMaskConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `(mask_1p, mask_2p)` boolean arrays of shape `(n_frames,)`."""
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")

    mask_1p = np.zeros(n_frames, dtype=bool)
    mask_2p = np.zeros(n_frames, dtype=bool)

    min_len = min(cfg.min_span_frames, max(1, n_frames // 4))
    max_len = min(cfg.max_span_frames, max(min_len, n_frames // 2))
    target_masked = cfg.mask_ratio * 2.0 * n_frames

    # Iteratively place contiguous spans until average masked coverage meets target.
    for _ in range(max(16, int(n_frames // max(1, min_len)) * 4)):
        if float(mask_1p.sum() + mask_2p.sum()) >= target_masked:
            break
        span_len = int(rng.integers(min_len, max_len + 1))
        start = int(rng.integers(0, max(1, n_frames - span_len + 1)))
        end = min(n_frames, start + span_len)

        if float(rng.random()) < cfg.joint_prob:
            mask_1p[start:end] = True
            mask_2p[start:end] = True
        else:
            if int(rng.integers(0, 2)) == 0:
                mask_1p[start:end] = True
            else:
                mask_2p[start:end] = True

    # Short crops can otherwise be fully masked; keep at least one visible frame per hand.
    if n_frames >= 2:
        if mask_1p.all():
            mask_1p[int(rng.integers(0, n_frames))] = False
        if mask_2p.all():
            mask_2p[int(rng.integers(0, n_frames))] = False

    return mask_1p, mask_2p


def apply_pre_cnn_mask_np(
    hand_1p: np.ndarray,
    hand_2p: np.ndarray,
    mask_1p: np.ndarray,
    mask_2p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return copies of `hand_1p` and `hand_2p` with all masked frames strictly zeroed.

    Supports both single `(T, C)` and batched `(B, T, C)` float32 arrays.
    """
    m1 = np.asarray(mask_1p, dtype=bool)
    m2 = np.asarray(mask_2p, dtype=bool)
    out_1p = np.array(hand_1p, dtype=np.float32, copy=True)
    out_2p = np.array(hand_2p, dtype=np.float32, copy=True)
    out_1p[m1] = 0.0
    out_2p[m2] = 0.0
    return out_1p, out_2p
