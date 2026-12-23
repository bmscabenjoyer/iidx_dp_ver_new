"""Train-fitted mean-centering calibration for learned multi-axis retrieval.

Raw MAE passage embeddings live in a narrow positive cone (anisotropy: off-diagonal
cosine ~0.94-0.96), which collapses learned-axis margins relative to z-scored
explicit descriptors. Subtracting the `train`-fitted mean before L2 normalization
centers each learned axis without distorting tempo-carrying variance directions
and preserves exact 1P<->2P swap symmetry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from iidx_dp.descriptors import l2_normalize


def _as_finite_2d(vectors: np.ndarray, *, dim: int | None = None) -> np.ndarray:
    """Validate and convert an embedding matrix to float64 with explicit shape checks."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or len(arr) == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D array with at least one column, got {arr.shape}")
    if dim is not None and arr.shape[1] != dim:
        raise ValueError(f"Expected vectors with dim {dim}, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("vectors must contain only finite values (no NaN or Inf)")
    return arr


@dataclass(frozen=True)
class MeanCenterTransform:
    """Subtract a `train`-fitted mean vector, then L2-normalize to the unit sphere."""

    mean: np.ndarray  # (D,) float32

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    @classmethod
    def fit(cls, vectors: np.ndarray) -> MeanCenterTransform:
        """Fit the mean vector in float64 and store as float32."""
        arr = _as_finite_2d(vectors)
        return cls(mean=arr.mean(axis=0).astype(np.float32))

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        """Center `(N, D)` raw embeddings and L2-normalize to float32 unit vectors."""
        arr = _as_finite_2d(vectors, dim=self.dim).astype(np.float32)
        return l2_normalize(arr - self.mean)


@dataclass(frozen=True)
class AxisCenterCalibrator:
    """Train-fitted mean-centering calibrators for the three learned retrieval axes."""

    one_hand_local: MeanCenterTransform
    two_hand_local: MeanCenterTransform
    two_hand_context: MeanCenterTransform

    @classmethod
    def fit(cls, raw_axes: dict[str, dict[str, np.ndarray]]) -> AxisCenterCalibrator:
        """Fit centering transforms on raw pre-L2 training passage embeddings."""
        try:
            h1_local = raw_axes["one_hand"]["local_cnn"]
            h2_local = raw_axes["two_hand"]["local_cnn"]
            h2_ctx = raw_axes["two_hand"]["context_tr"]
        except KeyError as exc:
            raise ValueError(f"raw_axes is missing required learned axis: {exc}") from exc
        return cls(
            one_hand_local=MeanCenterTransform.fit(h1_local),
            two_hand_local=MeanCenterTransform.fit(h2_local),
            two_hand_context=MeanCenterTransform.fit(h2_ctx),
        )

    def save(self, path: str | Path) -> None:
        """Save centering vectors to a pickle-free `.npz` file."""
        # Write via an open file handle so NumPy does not append a duplicate `.npz` suffix.
        with open(path, "wb") as handle:
            np.savez(
                handle,
                one_hand_local_mean=np.asarray(self.one_hand_local.mean, dtype=np.float32),
                two_hand_local_mean=np.asarray(self.two_hand_local.mean, dtype=np.float32),
                two_hand_context_mean=np.asarray(self.two_hand_context.mean, dtype=np.float32),
            )

    @classmethod
    def load(cls, path: str | Path) -> AxisCenterCalibrator:
        """Load centering vectors saved by `save` without pickle."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                one_hand_local=MeanCenterTransform(
                    mean=np.asarray(data["one_hand_local_mean"], dtype=np.float32)
                ),
                two_hand_local=MeanCenterTransform(
                    mean=np.asarray(data["two_hand_local_mean"], dtype=np.float32)
                ),
                two_hand_context=MeanCenterTransform(
                    mean=np.asarray(data["two_hand_context_mean"], dtype=np.float32)
                ),
            )
