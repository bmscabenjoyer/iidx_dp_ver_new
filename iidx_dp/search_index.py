"""In-memory split/combined multi-axis search index for DP chart passages.

The index stores five independently L2-normalized axes in `index.npz`
(`hand_pattern`, `dp_coord`, `dp_explicit`, `dp_hold`, `dp_sync`) together
with passage records in `meta.json`. `split` scoring uses the 4-axis schema
(`hand_pattern`, `dp_coord`, `dp_hold`, `dp_sync`); `combined` scoring uses
the 3-axis schema with the full 24-dim `dp_explicit` axis.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from iidx_dp.corpus import SealedSplitError


def _sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

INDEX_SCHEMA_VERSION: int = 2
AXES_4: tuple[str, ...] = ("hand_pattern", "dp_coord", "dp_hold", "dp_sync")
AXES_COMBINED: tuple[str, ...] = ("hand_pattern", "dp_coord", "dp_explicit")
DEFAULT_4AXIS_WEIGHTS: dict[str, float] = {
    "hand_pattern": 0.40,
    "dp_coord": 0.35,
    "dp_hold": 0.125,
    "dp_sync": 0.125,
}
DEFAULT_COMBINED_WEIGHTS: dict[str, float] = {
    "hand_pattern": 0.40,
    "dp_coord": 0.35,
    "dp_explicit": 0.25,
}

_AXIS_DIMS: dict[str, int | None] = {
    "hand_pattern": None,
    "dp_coord": None,
    "dp_explicit": 24,
    "dp_hold": 16,
    "dp_sync": 8,
}
_REQUIRED_AXES: tuple[str, ...] = ("hand_pattern", "dp_coord", "dp_hold", "dp_sync")


class SearchIndex:
    """In-memory multi-axis search index loaded from `(index.npz, meta.json)`."""

    def __init__(
        self,
        name: str,
        label: str,
        root: Path,
        corpus_fingerprint: str,
    ) -> None:
        if not isinstance(corpus_fingerprint, str) or not corpus_fingerprint.strip():
            raise ValueError("corpus_fingerprint must be a non-empty string")

        self.name = name
        self.label = label
        self.root = Path(root)
        meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        if meta.get("test_sealed") is not True:
            raise ValueError(f"Index {self.root} is not marked test_sealed=True")
        if meta.get("corpus_fingerprint") != corpus_fingerprint:
            raise ValueError(f"Index {self.root} fingerprint does not match corpus")

        expected_sha = meta.get("index_sha256")
        if expected_sha is not None:
            actual_sha = _sha256_file(self.root / "index.npz")
            if actual_sha != expected_sha:
                raise ValueError(f"Index {self.root} index.npz SHA-256 mismatch")

        self.meta = meta
        records: list[dict[str, Any]] = meta["records"]
        if any(r.get("split") == "test" for r in records):
            raise SealedSplitError(f"Index {self.root} contains sealed test records")
        if any(r.get("split") not in ("train", "val") for r in records):
            raise ValueError(f"Index {self.root} contains non-train/val records")
        for i, rec in enumerate(records):
            if rec.get("id") != i:
                raise ValueError("Record id sequence mismatch")
        self.records = records

        schema_version = meta.get("index_schema_version")
        if schema_version is not None and schema_version not in (1, INDEX_SCHEMA_VERSION):
            raise ValueError(f"Unsupported index_schema_version={schema_version!r}")

        with np.load(self.root / "index.npz", allow_pickle=False) as z:
            missing = [k for k in _REQUIRED_AXES if k not in z.files]
            if missing:
                raise ValueError(f"index.npz missing required axes: {missing}")
            axes: dict[str, np.ndarray | None] = {
                k: np.asarray(z[k], dtype=np.float32) for k in _REQUIRED_AXES
            }
            axes["dp_explicit"] = (
                np.asarray(z["dp_explicit"], dtype=np.float32)
                if "dp_explicit" in z.files
                else None
            )

        if schema_version == INDEX_SCHEMA_VERSION and axes["dp_explicit"] is None:
            raise ValueError(
                f"Index {self.root} schema v{INDEX_SCHEMA_VERSION} requires dp_explicit"
            )

        n = len(records)
        for k, arr in axes.items():
            if arr is None:
                continue
            expected_dim = _AXIS_DIMS[k]
            if arr.ndim != 2 or arr.shape[0] != n:
                raise ValueError(
                    f"Axis {k} shape {arr.shape} incompatible with {n} records"
                )
            if expected_dim is not None and arr.shape[1] != expected_dim:
                raise ValueError(
                    f"Axis {k} width {arr.shape[1]} != expected {expected_dim}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"Axis {k} contains non-finite values")
        self.axes: dict[str, np.ndarray | None] = axes

        self.splits = np.array([r["split"] for r in records])
        self.song_groups = np.array([r["song_group_id"] for r in records])
        self.log_bpm = np.array([float(r["log_bpm"]) for r in records], dtype=np.float64)
        self.n_events = np.array([int(r["n_events"]) for r in records], dtype=np.int32)
        self.has_hold = np.array([bool(r["has_hold"]) for r in records], dtype=bool)
        self.chart_idx_arr = np.array(
            [int(r["chart_idx"]) for r in records], dtype=np.int64
        )

        charts: dict[int, dict[str, Any]] = {}
        self.by_chart: dict[int, list[int]] = {}
        for pos, rec in enumerate(records):
            cid = int(rec["chart_idx"])
            self.by_chart.setdefault(cid, []).append(pos)
            if cid not in charts:
                charts[cid] = {
                    "chart_idx": cid,
                    "chart_id": rec["chart_id"],
                    "title": rec["title"],
                    "diftype": rec["diftype"],
                    "level": rec["level"],
                    "split": rec["split"],
                    "bpm": rec["bpm"],
                    "n_passages": 0,
                    "has_hold": False,
                }
            charts[cid]["n_passages"] += 1
            if rec["has_hold"]:
                charts[cid]["has_hold"] = True
        self.charts = sorted(charts.values(), key=lambda c: (c["title"].lower(), c["diftype"]))

    def score_query(
        self,
        query_id: int,
        *,
        weights: dict[str, float] | None = None,
        axis_mode: str = "split",
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return exact unrounded float32 scores and per-axis cosines for `query_id`."""
        if axis_mode == "split":
            allowed: tuple[str, ...] = AXES_4
            defaults: Mapping[str, float] = DEFAULT_4AXIS_WEIGHTS
        elif axis_mode == "combined":
            allowed = AXES_COMBINED
            defaults = DEFAULT_COMBINED_WEIGHTS
        else:
            raise ValueError(
                f"axis_mode must be 'split' or 'combined', got {axis_mode!r}"
            )
        if not (0 <= int(query_id) < len(self.records)):
            raise IndexError(f"query_id {query_id} out of range")
        query_id = int(query_id)

        raw_weights: Mapping[str, float] = defaults if weights is None else weights
        if not isinstance(raw_weights, Mapping):
            raise ValueError("weights must be a mapping")
        clean_weights: dict[str, float] = {}
        for key, value in raw_weights.items():
            if key not in allowed:
                raise ValueError(
                    f"Weight axis {key!r} is not allowed for axis_mode={axis_mode!r}"
                )
            try:
                w_val = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Weight for {key!r} must be numeric") from exc
            if not math.isfinite(w_val) or w_val < 0.0:
                raise ValueError(
                    f"Weight for {key!r} must be finite and >= 0, got {value!r}"
                )
            clean_weights[str(key)] = w_val
        if sum(clean_weights.values()) <= 0.0:
            raise ValueError("Weights must have a positive sum")

        if axis_mode == "combined" and self.axes.get("dp_explicit") is None:
            raise ValueError(
                f"Index {self.root} has no dp_explicit axis for combined scoring"
            )

        n = len(self.records)
        per_axis: dict[str, np.ndarray] = {}
        active_weights: dict[str, float] = {}
        for axis in allowed:
            mat = self.axes.get(axis)
            if mat is None:
                raise ValueError(f"Index {self.root} is missing axis {axis!r}")
            q_vec = mat[query_id]
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm <= 1e-6:
                per_axis[axis] = np.zeros(n, dtype=np.float32)
            else:
                per_axis[axis] = (mat @ q_vec).astype(np.float32)
            w_a = clean_weights.get(axis, 0.0)
            if w_a > 0.0 and q_norm > 1e-6:
                active_weights[axis] = w_a

        total_w = sum(active_weights.values())
        if not active_weights or total_w <= 0.0:
            raise ValueError("Query has no active search axes")

        weighted = np.zeros(n, dtype=np.float64)
        for axis, w_a in active_weights.items():
            weighted += w_a * per_axis[axis].astype(np.float64)
        scores = (weighted / total_w).astype(np.float32)
        return scores, per_axis

    def search(
        self,
        query_id: int,
        *,
        weights: dict[str, float] | None = None,
        k: int = 10,
        bpm_tol: float = 0.0,
        split_filter: str = "all",
        hold_filter: str = "all",
        min_events: int = 1,
        exclude_same_song: bool = True,
        axis_mode: str = "split",
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Return the query record and top-k hits ordered by exact float32 scores."""
        if not (0 <= int(query_id) < len(self.records)):
            raise IndexError(f"query_id {query_id} out of range")
        query_id = int(query_id)
        scores, per_axis = self.score_query(
            query_id, weights=weights, axis_mode=axis_mode
        )

        mask = self.n_events >= max(0, int(min_events))
        mask[query_id] = False
        if exclude_same_song:
            mask &= self.song_groups != self.song_groups[query_id]
        if bpm_tol > 0:
            mask &= np.abs(self.log_bpm - self.log_bpm[query_id]) <= bpm_tol
        if split_filter in ("train", "val"):
            mask &= self.splits == split_filter
        if hold_filter == "hold":
            mask &= self.has_hold
        elif hold_filter == "no_hold":
            mask &= ~self.has_hold

        valid_ids = np.flatnonzero(mask)
        if len(valid_ids) == 0:
            return self.records[query_id], []

        # Sort on unrounded scores; the secondary key breaks exact ties by smaller id.
        ordered = valid_ids[np.lexsort((valid_ids, -scores[valid_ids]))][
            : max(0, int(k))
        ]

        hits: list[dict[str, Any]] = []
        for rank, idx in enumerate(ordered.tolist(), start=1):
            rec = dict(self.records[idx])
            rec["rank"] = rank
            rec["score"] = round(float(scores[idx]), 4)
            rec["score_1h"] = round(float(per_axis["hand_pattern"][idx]), 3)
            rec["score_2h"] = round(float(per_axis["dp_coord"][idx]), 3)
            if "dp_hold" in per_axis:
                rec["score_hold"] = round(float(per_axis["dp_hold"][idx]), 3)
            if "dp_sync" in per_axis:
                rec["score_sync"] = round(float(per_axis["dp_sync"][idx]), 3)
            if "dp_explicit" in per_axis:
                rec["score_explicit"] = round(float(per_axis["dp_explicit"][idx]), 3)
            hits.append(rec)
        return self.records[query_id], hits
