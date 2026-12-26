"""Build a variable-length or fixed-passage DP search index over non-test charts.

Matches the schema-v2 search index (`hand_pattern`, `dp_coord`, `dp_explicit`,
`dp_hold`, `dp_sync`) plus rich per-passage metadata, while keeping `test`
strictly sealed (`allow_test=False`) and fitting calibration on `train` only.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from iidx_dp.corpus import (
    HAND_COLUMNS,
    HOLD_END,
    HOLD_START,
    TAP,
    ChartEvents,
    Corpus,
)
from iidx_dp.dp_masking import extract_dp_window
from iidx_dp.dp_model import DPFusionModel
from iidx_dp.dp_readout import (
    DP_COORD_LAYERS,
    DPReadoutCalibrator,
    dp_explicit_features,
)
from iidx_dp.dp_segmentation import (
    ChartSegment,
    SegmentationConfig,
    _safe_unmasked_dp,
    encode_segments,
    segment_chart,
)
from iidx_dp.eval_dp_retrieval import load_dp_model
from iidx_dp.hand_readout import _l2_normalize
from iidx_dp.preview_segmentation import summarize_segmentation_stats
from iidx_dp.readout_cache import (
    BOUNDARY_POLICY_VERSION,
    default_calibrator_path,
    dp_calibrator_key,
    load_or_fit_dp_calibrator,
    sha256_file,
)
from iidx_dp.search_index import INDEX_SCHEMA_VERSION
from iidx_dp.time_grid import extract_bar_passages

INDEX_AXES: tuple[str, ...] = (
    "hand_pattern",
    "dp_coord",
    "dp_hold",
    "dp_sync",
    "dp_explicit",
)
PASSAGE_MODES: tuple[str, ...] = ("fixed", "segmented")
CALIBRATOR_SEED: int = 20261226


def compute_async_stats(
    ev: ChartEvents, start_event_idx: int, end_event_idx: int
) -> tuple[float, int, int]:
    """Return `(async_fraction, n1, n2)` over `[start_event_idx, end_event_idx)`.

    A pair of opposite-hand events is synchronous when their nearest physical
    timestamps are within 18.0 ms (inclusive); strictly greater than 18.0 ms is
    asynchronous. The denominator counts both sides' active event rows.
    """
    lo = max(0, int(start_event_idx))
    hi = min(len(ev.times_ms), int(end_event_idx))
    if hi <= lo:
        return 0.0, 0, 0

    active_bits = int(TAP | HOLD_START | HOLD_END)
    lanes = ev.lanes[lo:hi]
    m1 = ((lanes[:, HAND_COLUMNS[0]] & active_bits) != 0).any(axis=1)
    m2 = ((lanes[:, HAND_COLUMNS[1]] & active_bits) != 0).any(axis=1)
    times = ev.times_ms[lo:hi].astype(np.float64)
    t1 = times[m1]
    t2 = times[m2]
    n1 = int(len(t1))
    n2 = int(len(t2))
    if n1 == 0 or n2 == 0:
        return 0.0, n1, n2

    dist = np.abs(t1[:, None] - t2[None, :])
    min_dist_1 = dist.min(axis=1)
    min_dist_2 = dist.min(axis=0)
    n_async = int((min_dist_1 > 18.0).sum() + (min_dist_2 > 18.0).sum())
    return float(n_async / (n1 + n2)), n1, n2


def _empty_axes() -> dict[str, np.ndarray]:
    return {
        "hand_pattern": np.zeros((0, 0), dtype=np.float32),
        "dp_coord": np.zeros((0, 0), dtype=np.float32),
        "dp_hold": np.zeros((0, 16), dtype=np.float32),
        "dp_sync": np.zeros((0, 8), dtype=np.float32),
        "dp_explicit": np.zeros((0, 24), dtype=np.float32),
    }


def _five_axes(enc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Derive independently L2-normalized 16-dim hold and 8-dim sync axes."""
    exp_24 = enc["dp_explicit"].astype(np.float64)
    return {
        "hand_pattern": enc["hand_pattern"].astype(np.float32, copy=False),
        "dp_coord": enc["dp_coord"].astype(np.float32, copy=False),
        "dp_explicit": enc["dp_explicit"].astype(np.float32, copy=False),
        "dp_hold": _l2_normalize(exp_24[:, :16]).astype(np.float32),
        "dp_sync": _l2_normalize(exp_24[:, 16:]).astype(np.float32),
    }


def _fixed_passages_as_segments(
    ev: ChartEvents,
    cfg: SegmentationConfig,
    stride_bars: int,
    *,
    min_events: int = 8,
) -> list[ChartSegment]:
    specs = extract_bar_passages(
        ev, bars=4, stride_bars=int(stride_bars), min_events=int(min_events)
    )
    segments: list[ChartSegment] = []
    for k, spec in enumerate(specs):
        c1, c2 = extract_dp_window(ev, spec.start_ms, spec.end_ms)
        has_hold = bool(
            c1.holds.any()
            or c2.holds.any()
            or c1.active_hold_at_start.any()
            or c2.active_hold_at_start.any()
        )
        dur_ms = float(spec.end_ms - spec.start_ms)
        dur_s = max(dur_ms / 1000.0, 1e-3)
        eff_bpm = 60_000.0 * (spec.end_beat - spec.start_beat) / max(dur_ms, 1e-6)
        segments.append(
            ChartSegment(
                segment_index=k,
                unit_start=k,
                unit_end=k + 1,
                start_beat=float(spec.start_beat),
                end_beat=float(spec.end_beat),
                start_ms=float(spec.start_ms),
                end_ms=float(spec.end_ms),
                n_events=int(spec.n_active_events),
                events_per_sec=float(spec.n_active_events / dur_s),
                eff_bpm=float(eff_bpm),
                has_hold=has_hold,
                is_rest=False,
                split_reason="fixed",
                boundary_score=0.0,
                axis_deltas={},
                start_event_idx=int(spec.start_event_idx),
                end_event_idx=int(spec.end_event_idx),
            )
        )
    return segments


def index_chart_segments(
    ev: ChartEvents,
    *,
    split: str,
    chart_idx: int,
    meta_row: dict,
    model: DPFusionModel,
    calibrator: DPReadoutCalibrator,
    cfg: SegmentationConfig,
    min_events: int = 1,
    include_hold_only: bool = True,
    passage_mode: str = "segmented",
    stride_bars: int = 2,
) -> tuple[list[ChartSegment], list[dict], dict[str, np.ndarray]]:
    """Segment/slice one chart and encode passages into five L2-normalized axes."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val' (test is sealed), got {split!r}")
    if passage_mode not in PASSAGE_MODES:
        raise ValueError(f"passage_mode must be one of {PASSAGE_MODES}, got {passage_mode!r}")
    if stride_bars < 1:
        raise ValueError("stride_bars must be positive")

    if passage_mode == "fixed":
        all_segs = _fixed_passages_as_segments(
            ev, cfg, stride_bars, min_events=min_events
        )
        keep_segs = all_segs
    else:
        all_segs, _, _ = segment_chart(ev, model, calibrator, cfg)
        keep_segs = [
            s
            for s in all_segs
            if (not s.is_rest)
            and (s.n_events >= min_events or (include_hold_only and s.has_hold))
        ]
    if not keep_segs:
        return all_segs, [], _empty_axes()

    enc = encode_segments(
        ev,
        keep_segs,
        model,
        calibrator,
        window_ms=cfg.window_ms,
        stride_ms=cfg.stride_ms,
    )
    axes = _five_axes(enc)

    records: list[dict] = []
    title = str(meta_row.get("title", ev.chart_id))
    diftype = str(meta_row.get("diftype", ""))
    level = int(meta_row.get("level", 0))
    song_group_id = str(meta_row.get("song_group_id", ""))

    for seg in keep_segs:
        c1, c2 = extract_dp_window(ev, seg.start_ms, seg.end_ms)
        dp_in = _safe_unmasked_dp(c1, c2)
        raw_exp = dp_explicit_features(dp_in)
        async_fraction, n1, n2 = compute_async_stats(
            ev, seg.start_event_idx, seg.end_event_idx
        )
        records.append(
            {
                "passage_mode": passage_mode,
                "split": split,
                "chart_idx": int(chart_idx),
                "chart_id": ev.chart_id,
                "song_group_id": song_group_id,
                "title": title,
                "diftype": diftype,
                "level": level,
                "segment_index": int(seg.segment_index),
                "start_beat": float(seg.start_beat),
                "end_beat": float(seg.end_beat),
                "start_bar": round(float(seg.start_beat / cfg.beats_per_bar), 4),
                "end_bar": round(float(seg.end_beat / cfg.beats_per_bar), 4),
                "n_bars": round(float(seg.n_bars), 4),
                # Preserve exact float ms bounds so render/extraction matches encoded half-open slices.
                "start_ms": float(seg.start_ms),
                "end_ms": float(seg.end_ms),
                "duration_ms": float(seg.duration_ms),
                "start_event_idx": int(seg.start_event_idx),
                "end_event_idx": int(seg.end_event_idx),
                "bpm": round(float(seg.eff_bpm), 2),
                "eff_bpm": float(seg.eff_bpm),
                "log_bpm": float(math.log(max(seg.eff_bpm, 1.0))),
                "n1": int(n1),
                "n2": int(n2),
                "async_fraction": float(async_fraction),
                "n_events": int(seg.n_events),
                "events_per_sec": round(float(seg.events_per_sec), 3),
                "has_hold": bool(seg.has_hold),
                "sync": round(float(raw_exp[18]), 4),
                "alt": round(float(raw_exp[20]), 4),
                "balance": round(float(raw_exp[21]), 4),
                "scratch": round(float(raw_exp[23]), 4),
                "split_reason": seg.split_reason,
                "boundary_score": round(float(seg.boundary_score), 4),
            }
        )
    return all_segs, records, axes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--dp-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=("train", "val"))
    parser.add_argument("--levels", nargs="+", type=int, default=[12])
    parser.add_argument("--coord-layer", choices=DP_COORD_LAYERS, default="final")
    parser.add_argument("--split-penalty", type=float, default=0.70)
    parser.add_argument("--short-penalty", type=float, default=0.35)
    parser.add_argument("--min-events", type=int, default=1)
    parser.add_argument("--center-crops", type=int, default=512)
    parser.add_argument("--calibrator-cache", type=Path)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--passage-mode", choices=PASSAGE_MODES, default="segmented"
    )
    parser.add_argument("--stride-bars", type=int, default=2)
    args = parser.parse_args(argv)
    if (
        args.min_events < 0
        or args.center_crops < 1
        or args.log_every < 1
        or args.stride_bars < 1
    ):
        parser.error(
            "min-events must be >= 0; center-crops, log-every, and stride-bars must be >= 1"
        )
    return args


def build_segmented_search_index(
    corpus_dir: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    splits: Sequence[str] = ("train", "val"),
    levels: Sequence[int] = (12,),
    coord_layer: str = "final",
    split_penalty: float = 0.70,
    short_penalty: float = 0.35,
    min_events: int = 1,
    center_crops: int = 512,
    calibrator_cache: str | Path | None = None,
    log_every: int = 50,
    passage_mode: str = "segmented",
    stride_bars: int = 2,
    device: str | None = None,
) -> dict[str, Any]:
    """Build and persist a schema-v2 DP search index from a checkpoint."""
    if passage_mode not in PASSAGE_MODES:
        raise ValueError(f"passage_mode must be one of {PASSAGE_MODES}")
    if any(sp not in ("train", "val") for sp in splits):
        raise ValueError(f"splits may only contain 'train'/'val' (test sealed), got {splits!r}")
    if stride_bars < 1 or center_crops < 1 or log_every < 1:
        raise ValueError("stride_bars, center_crops, and log_every must be positive")
    if min_events < 0:
        raise ValueError("min_events must be non-negative")

    t0 = time.monotonic()
    corpus = Corpus.open(Path(corpus_dir), allow_test=False)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(checkpoint_path)
    model, config = load_dp_model(ckpt_path, None, seed=42, device=device)
    if config.get("fingerprint") != corpus.fingerprint:
        raise ValueError("checkpoint corpus fingerprint does not match --corpus")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_sha = sha256_file(ckpt_path)
    cal_key = dp_calibrator_key(
        checkpoint_sha256=checkpoint_sha,
        corpus_fingerprint=corpus.fingerprint,
        coord_layer=coord_layer,
        center_crops=int(center_crops),
        seed=CALIBRATOR_SEED,
    )
    cal_path = (
        Path(calibrator_cache)
        if calibrator_cache is not None
        else default_calibrator_path(
            out_dir, coord_layer=coord_layer, calibrator_key=cal_key
        )
    )
    calibrator = load_or_fit_dp_calibrator(
        model,
        corpus,
        checkpoint_path=ckpt_path,
        cache_path=cal_path,
        coord_layer=coord_layer,
        center_crops=int(center_crops),
        seed=CALIBRATOR_SEED,
        device=device,
    )
    if calibrator.coord_layer != coord_layer:
        raise ValueError("cached calibrator coord_layer mismatch")
    calibrator_sha = sha256_file(cal_path)

    cfg = SegmentationConfig(
        coord_layer=coord_layer,
        split_penalty=split_penalty,
        short_segment_penalty=short_penalty,
    )

    jobs: list[tuple[str, int, dict]] = []
    for sp in splits:
        table = corpus.table(sp)
        keep = (table.source == "iidx_dp") & table.level.isin(list(levels))
        mask = keep.to_numpy(dtype=bool, na_value=False)
        indices = corpus.chart_indices(sp)[mask]
        rows = table[mask].reset_index(drop=True)
        for pos, c_idx in enumerate(indices):
            jobs.append((sp, int(c_idx), rows.iloc[pos].to_dict()))

    all_records: list[dict] = []
    all_segments: list[list[ChartSegment]] = []
    axis_chunks: dict[str, list[np.ndarray]] = {k: [] for k in INDEX_AXES}

    for i, (sp, c_idx, meta_row) in enumerate(jobs, start=1):
        ev = corpus.events(c_idx)
        segs, recs, axes = index_chart_segments(
            ev,
            split=sp,
            chart_idx=c_idx,
            meta_row=meta_row,
            model=model,
            calibrator=calibrator,
            cfg=cfg,
            min_events=min_events,
            passage_mode=passage_mode,
            stride_bars=stride_bars,
        )
        all_segments.append(segs)
        if recs:
            for rec in recs:
                rec["id"] = len(all_records)
                all_records.append(rec)
            for k in INDEX_AXES:
                axis_chunks[k].append(axes[k])
        if i % log_every == 0 or i == len(jobs):
            elapsed = time.monotonic() - t0
            print(
                f"[{i}/{len(jobs)}] charts indexed, {len(all_records)} passages ({elapsed:.1f}s)",
                flush=True,
            )

    if not all_records:
        raise RuntimeError("No eligible segments indexed")

    stacked = {
        k: np.concatenate(axis_chunks[k], axis=0).astype(np.float32)
        for k in INDEX_AXES
    }
    npz_path = out_dir / "index.npz"
    np.savez(npz_path, **stacked)
    index_sha = sha256_file(npz_path)

    stats = summarize_segmentation_stats(all_segments)
    meta = {
        "index_schema_version": INDEX_SCHEMA_VERSION,
        "corpus_fingerprint": corpus.fingerprint,
        "splits": list(splits),
        "levels": [int(level) for level in levels],
        "test_sealed": True,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": checkpoint_sha,
        "coord_layer": coord_layer,
        "calibrator_path": str(cal_path),
        "calibrator_sha256": calibrator_sha,
        "calibrator_key": cal_key,
        "index_sha256": index_sha,
        "passage_mode": passage_mode,
        "stride_bars": int(stride_bars),
        "boundary_policy_version": BOUNDARY_POLICY_VERSION,
        "segmentation_config": asdict(cfg),
        "n_charts": len(jobs),
        "n_passages": len(all_records),
        "axis_shapes": {k: list(v.shape) for k, v in stacked.items()},
        "stats": stats,
        "records": all_records,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "index_npz": str(npz_path),
        "meta_json": str(meta_path),
        "passage_mode": passage_mode,
        "stride_bars": int(stride_bars),
        "n_charts": len(jobs),
        "n_passages": len(all_records),
        "axis_shapes": meta["axis_shapes"],
        "stats": stats,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = build_segmented_search_index(
        args.corpus,
        args.dp_checkpoint,
        args.out_dir,
        splits=tuple(args.splits),
        levels=tuple(args.levels),
        coord_layer=args.coord_layer,
        split_penalty=args.split_penalty,
        short_penalty=args.short_penalty,
        min_events=args.min_events,
        center_crops=args.center_crops,
        calibrator_cache=args.calibrator_cache,
        log_every=args.log_every,
        passage_mode=args.passage_mode,
        stride_bars=args.stride_bars,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
