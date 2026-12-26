"""Matched 4-axis interactive search evaluation and paired anchor comparison.

This module evaluates a schema-v2 :class:`SearchIndex` with the exact unrounded
float32 scoring path used by the interactive search server, compares the event
index against the grid encoder on the exact same passage cohort, and builds a
deterministic midpoint-anchored paired comparison between fixed 4-bar passages
and variable-length segmented passages over common song families.

The sealed ``test`` split is never read or evaluated here.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from iidx_dp.corpus import Corpus, SealedSplitError
from iidx_dp.eval_retrieval import DEFAULT_AXIS_WEIGHTS
from iidx_dp.model import (
    DPChartEncoder,
    ModelConfig,
    encode_passages_multi_axis,
)
from iidx_dp.retrieval_metrics import best_positive_rank
from iidx_dp.search_index import SearchIndex
from iidx_dp.time_grid import FRAME_MS, rasterize_window

GRID_AXIS_WEIGHTS: dict[str, float] = dict(DEFAULT_AXIS_WEIGHTS)
SUBSET_NAMES: tuple[str, ...] = ("all", "hold", "no_hold", "async", "high_async")
SYSTEM_NAMES: tuple[str, ...] = (
    "grid_fixed",
    "event_fixed_24",
    "event_fixed_split",
    "event_segmented_24",
    "event_segmented_split",
    "grid_segmented",
)


# ---------------------------------------------------------------------------
# Record-level helpers
# ---------------------------------------------------------------------------


def is_high_async_record(rec: dict) -> bool:
    """Return whether a passage has bilateral support and high async fraction.

    Both hands must contribute at least 8 events and at least 35% of the
    opposite-hand nearest-time distances must exceed 18 ms (see
    `build_seg_index.compute_async_stats`). Requiring both sides prevents
    one-handed / hold-only windows from being mislabeled as high async.
    """
    return (
        int(rec.get("n1", 0)) >= 8
        and int(rec.get("n2", 0)) >= 8
        and float(rec.get("async_fraction", 0.0)) >= 0.35
    )


def compute_async_fraction(
    ev: Any, start_event_idx: int, end_event_idx: int
) -> float:
    """Delegate async fraction computation to `build_seg_index.compute_async_stats`."""
    from iidx_dp.build_seg_index import compute_async_stats

    frac, _n1, _n2 = compute_async_stats(ev, int(start_event_idx), int(end_event_idx))
    return float(frac)


def _record_arrays(index: SearchIndex) -> dict[str, np.ndarray]:
    recs = index.records
    return {
        "ids": np.asarray([int(r.get("id", i)) for i, r in enumerate(recs)], dtype=np.int64),
        "chart_ids": np.asarray([str(r.get("chart_id", "")) for r in recs], dtype=object),
        "song_groups": np.asarray(
            [str(r.get("song_group_id", "")) for r in recs], dtype=object
        ),
        "start_ms": np.asarray(
            [float(r.get("start_ms", 0.0)) for r in recs], dtype=np.float64
        ),
        "end_ms": np.asarray([float(r.get("end_ms", 0.0)) for r in recs], dtype=np.float64),
        "log_bpm": np.asarray(index.log_bpm, dtype=np.float64),
        "n_events": np.asarray(index.n_events, dtype=np.int64),
    }


def _candidate_ok(
    index: SearchIndex,
    arrays: dict[str, np.ndarray],
    *,
    min_events: int,
    allowed_candidate_mask: np.ndarray | None,
) -> np.ndarray:
    n = len(index.records)
    mask = arrays["n_events"] >= int(min_events)
    if allowed_candidate_mask is not None:
        allowed = np.asarray(allowed_candidate_mask, dtype=bool).reshape(-1)
        if allowed.shape != (n,):
            raise ValueError(
                f"allowed_candidate_mask shape {allowed.shape} != ({n},)"
            )
        mask = mask & allowed
    return mask


def _query_target_masks(
    arrays: dict[str, np.ndarray],
    qid: int,
    candidate_ok: np.ndarray,
    *,
    bpm_log_tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = int(qid)
    matched = (np.abs(arrays["log_bpm"] - arrays["log_bpm"][q]) <= float(bpm_log_tol)) & candidate_ok
    disjoint = (
        (arrays["end_ms"] <= arrays["start_ms"][q])
        | (arrays["start_ms"] >= arrays["end_ms"][q])
    )
    positive = (
        matched
        & (arrays["chart_ids"] == arrays["chart_ids"][q])
        & disjoint
        & (arrays["ids"] != arrays["ids"][q])
    )
    negative = matched & (arrays["song_groups"] != arrays["song_groups"][q])
    return matched, positive, negative


def _is_record_eligible(
    index: SearchIndex,
    arrays: dict[str, np.ndarray],
    qid: int,
    candidate_ok: np.ndarray,
    *,
    bpm_log_tol: float,
    min_events: int,
) -> bool:
    if int(index.n_events[qid]) < int(min_events):
        return False
    _matched, positive, negative = _query_target_masks(
        arrays, qid, candidate_ok, bpm_log_tol=bpm_log_tol
    )
    return bool(positive.any() and negative.any())


def _validate_split(split: str) -> None:
    if split == "test":
        raise SealedSplitError("eval_search never evaluates the sealed test split")
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")


def _cohort_query_ids(
    index: SearchIndex,
    *,
    split: str,
    level: int | None,
    min_events: int,
) -> np.ndarray:
    _validate_split(split)
    qids: list[int] = []
    for i, rec in enumerate(index.records):
        if rec.get("split") != split:
            continue
        if level is not None and int(rec.get("level", -1)) != int(level):
            continue
        if bool(rec.get("is_rest", False)):
            continue
        if int(index.n_events[i]) < int(min_events):
            continue
        qids.append(i)
    return np.asarray(qids, dtype=np.int64)


# ---------------------------------------------------------------------------
# Matched query pairing
# ---------------------------------------------------------------------------


def _common_song_group_mask(
    fixed_index: SearchIndex, segmented_index: SearchIndex
) -> tuple[np.ndarray, np.ndarray]:
    fixed_groups = set(str(g) for g in fixed_index.song_groups.tolist())
    seg_groups = set(str(g) for g in segmented_index.song_groups.tolist())
    common = sorted(fixed_groups & seg_groups)
    if not common:
        return (
            np.zeros(len(fixed_index.records), dtype=bool),
            np.zeros(len(segmented_index.records), dtype=bool),
        )
    common_arr = np.asarray(common, dtype=object)
    fixed_mask = np.isin(fixed_index.song_groups, common_arr)
    seg_mask = np.isin(segmented_index.song_groups, common_arr)
    return fixed_mask, seg_mask


def pair_fixed_and_segmented_queries(
    fixed_index: SearchIndex,
    segmented_index: SearchIndex,
    *,
    bpm_log_tol: float = 0.10,
    min_events: int = 16,
    split: str = "val",
    level: int | None = 12,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Pair each fixed anchor with the unique eligible segmented passage at its midpoint.

    Candidate pools on both sides are restricted to `song_group_id` values present
    in BOTH indices. Anchor eligibility requires the requested split/level,
    ``n_events >= min_events``, and at least one tempo-matched same-chart disjoint
    positive plus one different-song negative. When duplicate fixed anchors map to
    the same segmented passage, only the fixed anchor whose midpoint is closest to
    the segment midpoint survives; exact ties prefer the smaller fixed record id.
    """
    _validate_split(split)
    fixed_arrays = _record_arrays(fixed_index)
    seg_arrays = _record_arrays(segmented_index)
    fixed_allowed, seg_allowed = _common_song_group_mask(fixed_index, segmented_index)
    fixed_candidate_ok = _candidate_ok(
        fixed_index,
        fixed_arrays,
        min_events=min_events,
        allowed_candidate_mask=fixed_allowed,
    )
    seg_candidate_ok = _candidate_ok(
        segmented_index,
        seg_arrays,
        min_events=min_events,
        allowed_candidate_mask=seg_allowed,
    )

    # Non-rest segmented records indexed by chart_id.
    seg_by_chart: dict[str, list[int]] = {}
    for sid, rec in enumerate(segmented_index.records):
        if bool(rec.get("is_rest", False)):
            continue
        seg_by_chart.setdefault(str(rec.get("chart_id", "")), []).append(sid)

    seg_elig_cache: dict[int, bool] = {}

    def _seg_eligible(sid: int) -> bool:
        if sid not in seg_elig_cache:
            seg_elig_cache[sid] = _is_record_eligible(
                segmented_index,
                seg_arrays,
                sid,
                seg_candidate_ok,
                bpm_log_tol=bpm_log_tol,
                min_events=min_events,
            )
        return seg_elig_cache[sid]

    native_fixed_ids = [
        i
        for i, rec in enumerate(fixed_index.records)
        if rec.get("split") == split
        and (level is None or int(rec.get("level", -1)) == int(level))
        and int(fixed_index.n_events[i]) >= int(min_events)
        and not bool(rec.get("is_rest", False))
    ]

    seg_starts = seg_arrays["start_ms"]
    seg_ends = seg_arrays["end_ms"]
    # seg_id -> (distance_to_seg_midpoint, fixed_id, fixed_query_id)
    best_by_seg: dict[int, tuple[float, int, int]] = {}

    for fid in native_fixed_ids:
        if not _is_record_eligible(
            fixed_index,
            fixed_arrays,
            fid,
            fixed_candidate_ok,
            bpm_log_tol=bpm_log_tol,
            min_events=min_events,
        ):
            continue
        rec = fixed_index.records[fid]
        midpoint = 0.5 * (float(rec.get("start_ms", 0.0)) + float(rec.get("end_ms", 0.0)))
        chart_id = str(rec.get("chart_id", ""))
        covering = [
            sid
            for sid in seg_by_chart.get(chart_id, [])
            if float(seg_starts[sid]) <= midpoint < float(seg_ends[sid])
        ]
        if len(covering) != 1:
            continue
        sid = covering[0]
        if not _seg_eligible(sid):
            continue
        seg_midpoint = 0.5 * (float(seg_starts[sid]) + float(seg_ends[sid]))
        distance = abs(midpoint - seg_midpoint)
        fixed_id = int(rec.get("id", fid))
        candidate_key = (distance, fixed_id, int(fid))
        previous = best_by_seg.get(sid)
        if previous is None or (distance, fixed_id) < (previous[0], previous[1]):
            best_by_seg[sid] = candidate_key

    ordered_seg_ids = sorted(best_by_seg.keys())
    paired_fixed_ids = np.asarray(
        [best_by_seg[sid][2] for sid in ordered_seg_ids], dtype=np.int64
    )
    paired_seg_ids = np.asarray(ordered_seg_ids, dtype=np.int64)

    fixed_candidate_charts = set(
        fixed_arrays["chart_ids"][fixed_candidate_ok].tolist()
    )
    seg_candidate_charts = set(seg_arrays["chart_ids"][seg_candidate_ok].tolist())
    n_candidate_charts = len(fixed_candidate_charts & seg_candidate_charts)

    n_native = len(native_fixed_ids)
    n_matched = len(ordered_seg_ids)
    stats = {
        "n_native_queries": int(n_native),
        "n_matched_queries": int(n_matched),
        "n_excluded_queries": int(n_native - n_matched),
        "n_candidate_charts": int(n_candidate_charts),
    }
    return paired_fixed_ids, paired_seg_ids, stats


# ---------------------------------------------------------------------------
# Shared evaluation core
# ---------------------------------------------------------------------------


def _subset_report(ranks: list[float]) -> dict[str, Any]:
    if len(ranks) == 0:
        return {
            "n_queries": 0,
            "recall@1": None,
            "recall@5": None,
            "mrr": None,
        }
    values = np.asarray(ranks, dtype=np.float64)
    return {
        "n_queries": int(len(ranks)),
        "recall@1": float(np.mean(values == 1.0)),
        "recall@5": float(np.mean(values <= 5.0)),
        "mrr": float(np.mean(1.0 / values)),
    }


def _evaluate_index_queries(
    index: SearchIndex,
    *,
    query_ids: np.ndarray,
    score_fn: Callable[[int], np.ndarray],
    bpm_log_tol: float,
    min_events: int,
    allowed_candidate_mask: np.ndarray | None,
    extra_report: Mapping[str, Any] | None = None,
) -> dict:
    arrays = _record_arrays(index)
    candidate_ok = _candidate_ok(
        index,
        arrays,
        min_events=min_events,
        allowed_candidate_mask=allowed_candidate_mask,
    )
    qids = np.asarray(query_ids, dtype=np.int64).reshape(-1)
    n_records = len(index.records)
    for raw_qid in qids.tolist():
        if not (0 <= int(raw_qid) < n_records):
            raise IndexError(f"query_id {raw_qid} out of range")

    evaluated: list[tuple[int, float]] = []
    candidate_counts: list[int] = []
    for qid in qids.tolist():
        _matched, positive, negative = _query_target_masks(
            arrays, int(qid), candidate_ok, bpm_log_tol=bpm_log_tol
        )
        if not np.any(positive) or not np.any(negative):
            continue
        scores = score_fn(int(qid))
        rank = best_positive_rank(scores, positive, negative)
        if not math.isfinite(rank):
            continue
        evaluated.append((int(qid), float(rank)))
        candidate_counts.append(int(np.count_nonzero(positive | negative)))

    subset_ranks: dict[str, list[float]] = {name: [] for name in SUBSET_NAMES}
    for qid, rank in evaluated:
        rec = index.records[qid]
        subset_ranks["all"].append(rank)
        if bool(rec.get("has_hold", False)):
            subset_ranks["hold"].append(rank)
        else:
            subset_ranks["no_hold"].append(rank)
        if float(rec.get("async_fraction", 0.0)) > 0.0:
            subset_ranks["async"].append(rank)
        if is_high_async_record(rec):
            subset_ranks["high_async"].append(rank)

    subsets = {name: _subset_report(subset_ranks[name]) for name in SUBSET_NAMES}
    candidate_charts = sorted(set(arrays["chart_ids"][candidate_ok].tolist()))
    report: dict[str, Any] = {
        "query_ids": [int(q) for q in qids.tolist()],
        "n_native_queries": int(len(qids)),
        "n_matched_queries": int(len(evaluated)),
        "n_excluded_queries": int(len(qids) - len(evaluated)),
        "n_candidate_charts": int(len(candidate_charts)),
        "n_candidates_per_query": (
            float(np.mean(candidate_counts)) if candidate_counts else 0.0
        ),
        "subsets": subsets,
    }
    # Top-level subset aliases keep report access convenient while retaining
    # the explicit `subsets` container for programmatic consumers.
    report.update(subsets)
    if extra_report:
        report.update(dict(extra_report))
    return report


# ---------------------------------------------------------------------------
# Public evaluators
# ---------------------------------------------------------------------------


def evaluate_search_index(
    index: SearchIndex,
    *,
    query_ids: np.ndarray,
    axis_mode: str,
    bpm_log_tol: float = 0.10,
    min_events: int = 16,
    allowed_candidate_mask: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
) -> dict:
    """Evaluate an index's interactive 4-axis / combined-24 scoring path."""
    if axis_mode not in ("split", "combined"):
        raise ValueError(
            f"axis_mode must be 'split' or 'combined', got {axis_mode!r}"
        )
    if not math.isfinite(float(bpm_log_tol)) or float(bpm_log_tol) < 0.0:
        raise ValueError("bpm_log_tol must be finite and non-negative")

    def score_fn(qid: int) -> np.ndarray:
        scores, _per_axis = index.score_query(
            int(qid), weights=weights, axis_mode=axis_mode
        )
        return scores

    return _evaluate_index_queries(
        index,
        query_ids=query_ids,
        score_fn=score_fn,
        bpm_log_tol=bpm_log_tol,
        min_events=min_events,
        allowed_candidate_mask=allowed_candidate_mask,
        extra_report={"axis_mode": axis_mode},
    )


def _load_grid_encoder(
    grid_checkpoint: Path, corpus_fingerprint: str, device: str
) -> DPChartEncoder:
    path = Path(grid_checkpoint)
    state = torch_load_checkpoint(path, device=device)
    fingerprint = state.get("corpus_fingerprint")
    config_obj = state.get("config")
    if fingerprint is None and isinstance(config_obj, dict):
        fingerprint = config_obj.get("corpus_fingerprint", config_obj.get("fingerprint"))
    if fingerprint != corpus_fingerprint:
        raise ValueError("Grid checkpoint corpus_fingerprint mismatch")

    raw_cfg = state.get("model_config")
    if raw_cfg is None:
        raw_cfg = config_obj
    if not isinstance(raw_cfg, dict):
        raise ValueError("Grid checkpoint missing model_config")
    valid_fields = {f.name for f in fields(ModelConfig)}
    cfg_kwargs = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    cfg = ModelConfig(**cfg_kwargs)
    model = DPChartEncoder(cfg).to(device).eval()
    state_dict = state.get("model_state", state.get("model"))
    if state_dict is None:
        state_dict = state.get("state_dict")
    if state_dict is None:
        raise ValueError("Grid checkpoint missing model_state")
    model.load_state_dict(state_dict)
    return model.eval()


def torch_load_checkpoint(path: Path, device: str = "cpu") -> dict:
    """Load a PyTorch checkpoint strictly with ``weights_only=True``."""
    import torch

    return torch.load(path, map_location=device, weights_only=True)


def _fit_grid_calibrators(
    model: DPChartEncoder, corpus: Corpus, device: str
) -> tuple[Any, Any, Any]:
    from iidx_dp.pretrain import fit_retrieval_calibrators_from_corpus

    return fit_retrieval_calibrators_from_corpus(
        model,
        corpus,
        device=device,
        sources=("iidx_dp",),
        max_charts=None,
        stride_bars=4,
    )


def _encode_grid_axes(
    index: SearchIndex,
    corpus: Corpus,
    model: DPChartEncoder,
    scaler_1h: Any,
    scaler_2h: Any,
    calibrator: Any,
    *,
    device: str,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    recs = index.records
    axis_names = tuple(GRID_AXIS_WEIGHTS.keys())
    chunks: dict[str, list[np.ndarray]] = {axis: [] for axis in axis_names}
    for lo in range(0, len(recs), int(batch_size)):
        batch = recs[lo : lo + int(batch_size)]
        samples = []
        for rec in batch:
            ev = corpus.events(int(rec["chart_idx"]))
            samples.append(
                rasterize_window(
                    ev,
                    float(rec["start_ms"]),
                    float(rec["end_ms"]),
                    frame_ms=FRAME_MS,
                )
            )
        encoded = encode_passages_multi_axis(
            model,
            samples,
            device=device,
            scaler_1h=scaler_1h,
            scaler_2h=scaler_2h,
            calibrator=calibrator,
            include_explicit=True,
        )
        two_hand = encoded["two_hand"]
        for axis in axis_names:
            chunks[axis].append(np.asarray(two_hand[axis], dtype=np.float32))
    if not recs:
        return {axis: np.zeros((0, 0), dtype=np.float32) for axis in axis_names}
    return {
        axis: np.concatenate(chunks[axis], axis=0).astype(np.float32)
        for axis in axis_names
    }


def _make_grid_scorer(
    axes: dict[str, np.ndarray], weights: Mapping[str, float] = GRID_AXIS_WEIGHTS
) -> Callable[[int], np.ndarray]:
    # Match SearchIndex.score_query's exact float32 per-axis cosine contract.
    axis_items = [(axis, float(w)) for axis, w in weights.items() if float(w) > 0.0]

    def score_fn(qid: int) -> np.ndarray:
        n = len(next(iter(axes.values()))) if axes else 0
        weighted = np.zeros(n, dtype=np.float64)
        total_w = 0.0
        for axis, w in axis_items:
            mat = axes[axis]
            q_vec = mat[qid]
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm <= 1e-6:
                continue
            per_axis = (mat @ q_vec).astype(np.float32)
            weighted += w * per_axis.astype(np.float64)
            total_w += w
        if total_w <= 0.0:
            raise ValueError("Query has no active search axes")
        return (weighted / total_w).astype(np.float32)

    return score_fn


class GridPassageScorer:
    """SearchIndex-compatible scorer backed by grid encoder axes over fixed passages."""

    def __init__(
        self,
        index: SearchIndex,
        axes: dict[str, np.ndarray],
        *,
        weights: Mapping[str, float] = GRID_AXIS_WEIGHTS,
    ) -> None:
        self.index = index
        self.records = index.records
        self.meta = dict(getattr(index, "meta", {}))
        self.name = "grid_fixed"
        self.root = getattr(index, "root", "")
        for attr in (
            "splits",
            "song_groups",
            "log_bpm",
            "n_events",
            "has_hold",
            "chart_idx_arr",
            "charts",
            "by_chart",
        ):
            if hasattr(index, attr):
                setattr(self, attr, getattr(index, attr))
        self.axes = {
            str(axis): np.asarray(mat, dtype=np.float32) for axis, mat in axes.items()
        }
        self.weights = {str(axis): float(weight) for axis, weight in weights.items()}
        self._score_fn = _make_grid_scorer(self.axes, self.weights)

    def score_query(
        self,
        query_id: int,
        *,
        axis_mode: str = "split",
        weights: Mapping[str, float] | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return grid weighted scores and per-axis cosines for one passage query."""
        if axis_mode not in ("split", "grid"):
            raise ValueError(f"axis_mode must be 'split' or 'grid', got {axis_mode!r}")
        if not (0 <= int(query_id) < len(self.records)):
            raise IndexError(f"query_id {query_id} out of range")
        qid = int(query_id)
        if weights is None:
            scorer = self._score_fn
        else:
            scorer = _make_grid_scorer(self.axes, weights)
        scores = np.asarray(scorer(qid), dtype=np.float32)
        n = len(self.records)
        per_axis: dict[str, np.ndarray] = {}
        for axis, mat in self.axes.items():
            q_vec = mat[qid]
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm <= 1e-6:
                per_axis[axis] = np.zeros(n, dtype=np.float32)
            else:
                per_axis[axis] = (mat @ q_vec).astype(np.float32)
        return scores, per_axis


def build_grid_passage_scorer(
    index: SearchIndex,
    *,
    corpus: Corpus,
    grid_checkpoint: Path,
    device: str = "cpu",
    weights: Mapping[str, float] | None = None,
) -> GridPassageScorer:
    """Encode an index's fixed passages with a grid checkpoint into a scorer object."""
    corpus_fingerprint = str(getattr(corpus, "fingerprint", ""))
    index_fingerprint = getattr(index, "meta", {}).get("corpus_fingerprint")
    if not corpus_fingerprint or index_fingerprint != corpus_fingerprint:
        raise ValueError("Grid scorer SearchIndex corpus_fingerprint mismatch")
    model = _load_grid_encoder(Path(grid_checkpoint), corpus_fingerprint, device)
    scaler_1h, scaler_2h, calibrator = _fit_grid_calibrators(model, corpus, device)
    axes = _encode_grid_axes(
        index,
        corpus,
        model,
        scaler_1h,
        scaler_2h,
        calibrator,
        device=device,
    )
    return GridPassageScorer(
        index, axes, weights=GRID_AXIS_WEIGHTS if weights is None else weights
    )


def _evaluate_grid_axes(
    index: SearchIndex,
    axes: dict[str, np.ndarray],
    *,
    query_ids: np.ndarray,
    bpm_log_tol: float,
    min_events: int,
    allowed_candidate_mask: np.ndarray | None,
) -> dict:
    return _evaluate_index_queries(
        index,
        query_ids=query_ids,
        score_fn=_make_grid_scorer(axes),
        bpm_log_tol=bpm_log_tol,
        min_events=min_events,
        allowed_candidate_mask=allowed_candidate_mask,
        extra_report={
            "axis_mode": "grid",
            "axis_weights": {k: float(v) for k, v in GRID_AXIS_WEIGHTS.items()},
        },
    )


def evaluate_grid_on_index_passages(
    index: SearchIndex,
    *,
    corpus: Corpus,
    grid_checkpoint: Path,
    query_ids: np.ndarray,
    bpm_log_tol: float = 0.10,
    min_events: int = 16,
    allowed_candidate_mask: np.ndarray | None = None,
    device: str = "cpu",
) -> dict:
    """Evaluate a grid `DPChartEncoder` checkpoint on an index's exact passages."""
    model = _load_grid_encoder(grid_checkpoint, corpus.fingerprint, device)
    scaler_1h, scaler_2h, calibrator = _fit_grid_calibrators(model, corpus, device)
    axes = _encode_grid_axes(
        index,
        corpus,
        model,
        scaler_1h,
        scaler_2h,
        calibrator,
        device=device,
    )
    return _evaluate_grid_axes(
        index,
        axes,
        query_ids=query_ids,
        bpm_log_tol=bpm_log_tol,
        min_events=min_events,
        allowed_candidate_mask=allowed_candidate_mask,
    )


# ---------------------------------------------------------------------------
# Matched multi-system evaluation
# ---------------------------------------------------------------------------


def _common_song_masks(
    fixed_index: SearchIndex, segmented_index: SearchIndex
) -> tuple[np.ndarray, np.ndarray]:
    return _common_song_group_mask(fixed_index, segmented_index)


def evaluate_matched_search(
    fixed_index: SearchIndex,
    segmented_index: SearchIndex,
    *,
    corpus: Corpus,
    grid_checkpoint: Path,
    seed: int = 42,
    device: str = "cpu",
    split: str = "val",
    level: int | None = 12,
    bpm_log_tol: float = 0.10,
    min_events: int = 16,
) -> dict:
    """Evaluate all six matched systems and the paired anchor comparison."""
    _validate_split(split)
    if not math.isfinite(float(bpm_log_tol)) or float(bpm_log_tol) < 0.0:
        raise ValueError("bpm_log_tol must be finite and non-negative")

    # Fail fast on checkpoint/corpus mismatch before expensive calibration.
    model = _load_grid_encoder(grid_checkpoint, corpus.fingerprint, device)
    scaler_1h, scaler_2h, calibrator = _fit_grid_calibrators(model, corpus, device)
    fixed_axes = _encode_grid_axes(
        fixed_index, corpus, model, scaler_1h, scaler_2h, calibrator, device=device
    )
    seg_axes = _encode_grid_axes(
        segmented_index, corpus, model, scaler_1h, scaler_2h, calibrator, device=device
    )

    fixed_qids = _cohort_query_ids(
        fixed_index, split=split, level=level, min_events=min_events
    )
    seg_qids = _cohort_query_ids(
        segmented_index, split=split, level=level, min_events=min_events
    )

    def eval_event(index: SearchIndex, qids: np.ndarray, axis_mode: str, allowed=None) -> dict:
        return evaluate_search_index(
            index,
            query_ids=qids,
            axis_mode=axis_mode,
            bpm_log_tol=bpm_log_tol,
            min_events=min_events,
            allowed_candidate_mask=allowed,
        )

    grid_fixed = _evaluate_grid_axes(
        fixed_index,
        fixed_axes,
        query_ids=fixed_qids,
        bpm_log_tol=bpm_log_tol,
        min_events=min_events,
        allowed_candidate_mask=None,
    )
    event_fixed_24 = eval_event(fixed_index, fixed_qids, "combined")
    event_fixed_split = eval_event(fixed_index, fixed_qids, "split")

    grid_segmented = _evaluate_grid_axes(
        segmented_index,
        seg_axes,
        query_ids=seg_qids,
        bpm_log_tol=bpm_log_tol,
        min_events=min_events,
        allowed_candidate_mask=None,
    )
    event_segmented_24 = eval_event(segmented_index, seg_qids, "combined")
    event_segmented_split = eval_event(segmented_index, seg_qids, "split")

    paired_fixed_ids, paired_seg_ids, pair_stats = pair_fixed_and_segmented_queries(
        fixed_index,
        segmented_index,
        bpm_log_tol=bpm_log_tol,
        min_events=min_events,
        split=split,
        level=level,
    )
    fixed_allowed, seg_allowed = _common_song_masks(fixed_index, segmented_index)
    paired_grid_fixed = _evaluate_grid_axes(
        fixed_index,
        fixed_axes,
        query_ids=paired_fixed_ids,
        bpm_log_tol=bpm_log_tol,
        min_events=min_events,
        allowed_candidate_mask=fixed_allowed,
    )
    paired_event_fixed_24 = eval_event(
        fixed_index, paired_fixed_ids, "combined", fixed_allowed
    )
    paired_event_fixed_split = eval_event(
        fixed_index, paired_fixed_ids, "split", fixed_allowed
    )
    paired_grid_segmented = _evaluate_grid_axes(
        segmented_index,
        seg_axes,
        query_ids=paired_seg_ids,
        bpm_log_tol=bpm_log_tol,
        min_events=min_events,
        allowed_candidate_mask=seg_allowed,
    )
    paired_event_segmented_24 = eval_event(
        segmented_index, paired_seg_ids, "combined", seg_allowed
    )
    paired_event_segmented_split = eval_event(
        segmented_index, paired_seg_ids, "split", seg_allowed
    )

    systems = {
        "grid_fixed": grid_fixed,
        "event_fixed_24": event_fixed_24,
        "event_fixed_split": event_fixed_split,
        "event_segmented_24": event_segmented_24,
        "event_segmented_split": event_segmented_split,
        "grid_segmented": grid_segmented,
    }
    paired_systems = {
        "grid_fixed": paired_grid_fixed,
        "event_fixed_24": paired_event_fixed_24,
        "event_fixed_split": paired_event_fixed_split,
        "event_segmented_24": paired_event_segmented_24,
        "event_segmented_split": paired_event_segmented_split,
        "grid_segmented": paired_grid_segmented,
    }
    paired_report: dict[str, Any] = {
        "stats": dict(pair_stats),
        **dict(pair_stats),
        "fixed_query_ids": [int(q) for q in paired_fixed_ids.tolist()],
        "segmented_query_ids": [int(q) for q in paired_seg_ids.tolist()],
        "fixed": {
            "query_ids": [int(q) for q in paired_fixed_ids.tolist()],
            "systems": {
                "grid_fixed": paired_grid_fixed,
                "event_fixed_24": paired_event_fixed_24,
                "event_fixed_split": paired_event_fixed_split,
            },
        },
        "segmented": {
            "query_ids": [int(q) for q in paired_seg_ids.tolist()],
            "systems": {
                "event_segmented_24": paired_event_segmented_24,
                "event_segmented_split": paired_event_segmented_split,
                "grid_segmented": paired_grid_segmented,
            },
        },
        "systems": paired_systems,
    }
    for name, system_report in paired_systems.items():
        paired_report[name] = system_report
    config = {
        "corpus_fingerprint": corpus.fingerprint,
        "grid_checkpoint": str(grid_checkpoint),
        "seed": int(seed),
        "device": str(device),
        "split": split,
        "level": level,
        "bpm_log_tol": float(bpm_log_tol),
        "min_events": int(min_events),
        "grid_axis_weights": {k: float(v) for k, v in GRID_AXIS_WEIGHTS.items()},
    }
    report: dict[str, Any] = {
        "config": config,
        "cohorts": {
            "fixed": {
                "query_ids": [int(q) for q in fixed_qids.tolist()],
                "systems": {
                    "grid_fixed": grid_fixed,
                    "event_fixed_24": event_fixed_24,
                    "event_fixed_split": event_fixed_split,
                },
            },
            "segmented": {
                "query_ids": [int(q) for q in seg_qids.tolist()],
                "systems": {
                    "event_segmented_24": event_segmented_24,
                    "event_segmented_split": event_segmented_split,
                    "grid_segmented": grid_segmented,
                },
            },
        },
        "paired": paired_report,
        "pair_stats": dict(pair_stats),
        "systems": systems,
    }
    # Flat system aliases mirror `systems` for concise report consumers.
    for name, system_report in systems.items():
        report[name] = system_report
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--fixed-index", type=Path, required=True)
    parser.add_argument("--segmented-index", type=Path, required=True)
    parser.add_argument("--grid-checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--split", type=str, default="val", choices=("train", "val"))
    parser.add_argument("--level", type=int, default=12)
    parser.add_argument("--bpm-log-tol", type=float, default=0.10)
    parser.add_argument("--min-events", type=int, default=16)
    args = parser.parse_args(argv)
    if args.min_events < 0:
        parser.error("--min-events must be >= 0")

    corpus = Corpus.open(args.corpus, allow_test=False)
    fixed_index = SearchIndex(
        "fixed", "Fixed 4-bar", args.fixed_index, corpus.fingerprint
    )
    segmented_index = SearchIndex(
        "segmented", "Segmented", args.segmented_index, corpus.fingerprint
    )
    report = evaluate_matched_search(
        fixed_index,
        segmented_index,
        corpus=corpus,
        grid_checkpoint=args.grid_checkpoint,
        seed=args.seed,
        device=args.device,
        split=args.split,
        level=args.level,
        bpm_log_tol=args.bpm_log_tol,
        min_events=args.min_events,
    )
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
