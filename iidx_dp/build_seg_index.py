"""Build a segmented variable-length search index over non-test IIDX DP charts.

Matches the 4-axis search schema (`hand_pattern`, `dp_coord`, `dp_hold`, `dp_sync`)
plus combined `dp_explicit` and rich per-segment metadata, while keeping `test`
strictly sealed (`allow_test=False`) and fitting calibration on `train` only.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from iidx_dp.corpus import ChartEvents, Corpus
from iidx_dp.dp_masking import extract_dp_window
from iidx_dp.dp_model import DPFusionModel
from iidx_dp.dp_readout import (
    DP_COORD_LAYERS,
    DPReadoutCalibrator,
    dp_explicit_features,
    fit_dp_readout_from_corpus,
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

INDEX_AXES: tuple[str, ...] = (
    "hand_pattern",
    "dp_coord",
    "dp_hold",
    "dp_sync",
    "dp_explicit",
)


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
) -> tuple[list[ChartSegment], list[dict], dict[str, np.ndarray]]:
    """Segment one chart and encode all eligible active segments into L2-normalized axes."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val' (test is sealed), got {split!r}")
    all_segs, _, _ = segment_chart(ev, model, calibrator, cfg)
    keep_segs = [
        s
        for s in all_segs
        if (not s.is_rest)
        and (s.n_events >= min_events or (include_hold_only and s.has_hold))
    ]
    if not keep_segs:
        empty = {
            "hand_pattern": np.zeros((0, 0), dtype=np.float32),
            "dp_coord": np.zeros((0, 0), dtype=np.float32),
            "dp_hold": np.zeros((0, 16), dtype=np.float32),
            "dp_sync": np.zeros((0, 8), dtype=np.float32),
            "dp_explicit": np.zeros((0, 24), dtype=np.float32),
        }
        return all_segs, [], empty

    enc = encode_segments(
        ev,
        keep_segs,
        model,
        calibrator,
        window_ms=cfg.window_ms,
        stride_ms=cfg.stride_ms,
    )
    # Derive independently L2-normalized 16-dim hold and 8-dim sync axes matching dp12_search_index.
    exp_24 = enc["dp_explicit"].astype(np.float64)
    dp_hold = _l2_normalize(exp_24[:, :16]).astype(np.float32)
    dp_sync = _l2_normalize(exp_24[:, 16:]).astype(np.float32)
    axes = {
        "hand_pattern": enc["hand_pattern"],
        "dp_coord": enc["dp_coord"],
        "dp_hold": dp_hold,
        "dp_sync": dp_sync,
        "dp_explicit": enc["dp_explicit"],
    }

    records: list[dict] = []
    title = str(meta_row.get("title", ev.chart_id))
    diftype = str(meta_row.get("diftype", ""))
    level = int(meta_row.get("level", 0))
    song_group_id = str(meta_row.get("song_group_id", ""))

    for seg in keep_segs:
        c1, c2 = extract_dp_window(ev, seg.start_ms, seg.end_ms)
        dp_in = _safe_unmasked_dp(c1, c2)
        raw_exp = dp_explicit_features(dp_in)
        n1 = len(c1.taps)
        n2 = len(c2.taps)
        records.append(
            {
                "split": split,
                "chart_idx": int(chart_idx),
                "chart_id": ev.chart_id,
                "song_group_id": song_group_id,
                "title": title,
                "diftype": diftype,
                "level": level,
                "segment_index": int(seg.segment_index),
                "start_beat": round(float(seg.start_beat), 4),
                "end_beat": round(float(seg.end_beat), 4),
                "start_bar": round(float(seg.start_beat / cfg.beats_per_bar), 4),
                "end_bar": round(float(seg.end_beat / cfg.beats_per_bar), 4),
                "n_bars": round(float(seg.n_bars), 4),
                # Preserve exact float ms bounds so render/extraction matches encoded half-open slices.
                "start_ms": float(seg.start_ms),
                "end_ms": float(seg.end_ms),
                "duration_ms": float(seg.duration_ms),
                "bpm": round(float(seg.eff_bpm), 2),
                "log_bpm": float(math.log(max(seg.eff_bpm, 1.0))),
                "n1": int(n1),
                "n2": int(n2),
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
    args = parser.parse_args(argv)
    if args.min_events < 0 or args.center_crops < 1 or args.log_every < 1:
        parser.error("min-events must be >= 0; center-crops and log-every must be >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.monotonic()

    # Keep test strictly sealed.
    corpus = Corpus.open(args.corpus, allow_test=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = load_dp_model(args.dp_checkpoint, None, seed=42, device=device)
    if config.get("fingerprint") != corpus.fingerprint:
        raise ValueError("checkpoint corpus fingerprint does not match --corpus")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prov = hashlib.sha256(
        f"{args.dp_checkpoint.resolve()}:{corpus.fingerprint}:{args.coord_layer}:{args.center_crops}".encode("utf-8")
    ).hexdigest()[:12]
    cal_path = args.calibrator_cache or (args.out_dir / f"calibrator_{args.coord_layer}_{prov}.npz")
    if cal_path.is_file():
        calibrator = DPReadoutCalibrator.load(cal_path)
        if calibrator.coord_layer != args.coord_layer:
            raise ValueError("cached calibrator coord_layer mismatch")
    else:
        calibrator = fit_dp_readout_from_corpus(
            model, corpus, coord_layer=args.coord_layer, n_crops=args.center_crops
        )
        calibrator.save(cal_path)

    cfg = SegmentationConfig(
        coord_layer=args.coord_layer,
        split_penalty=args.split_penalty,
        short_segment_penalty=args.short_penalty,
    )

    jobs: list[tuple[str, int, dict]] = []
    for sp in args.splits:
        table = corpus.table(sp)
        keep = (table.source == "iidx_dp") & table.level.isin(args.levels)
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
            min_events=args.min_events,
        )
        all_segments.append(segs)
        if recs:
            for r in recs:
                r["id"] = len(all_records)
                all_records.append(r)
            for k in INDEX_AXES:
                axis_chunks[k].append(axes[k])
        if i % args.log_every == 0 or i == len(jobs):
            elapsed = time.monotonic() - t0
            print(
                f"[{i}/{len(jobs)}] charts segmented, {len(all_records)} passages indexed ({elapsed:.1f}s)",
                flush=True,
            )

    if not all_records:
        raise RuntimeError("No eligible segments indexed")

    stacked = {k: np.concatenate(axis_chunks[k], axis=0).astype(np.float32) for k in INDEX_AXES}
    npz_path = args.out_dir / "index.npz"
    np.savez(npz_path, **stacked)

    stats = summarize_segmentation_stats(all_segments)
    meta = {
        "corpus_fingerprint": corpus.fingerprint,
        "splits": list(args.splits),
        "levels": list(args.levels),
        "test_sealed": True,
        "checkpoint": str(args.dp_checkpoint),
        "coord_layer": args.coord_layer,
        "calibrator_path": str(cal_path),
        "segmentation_config": asdict(cfg),
        "n_charts": len(jobs),
        "n_passages": len(all_records),
        "axis_shapes": {k: list(v.shape) for k, v in stacked.items()},
        "stats": stats,
        "records": all_records,
    }
    meta_path = args.out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    summary = {
        "out_dir": str(args.out_dir),
        "index_npz": str(npz_path),
        "meta_json": str(meta_path),
        "n_charts": len(jobs),
        "n_passages": len(all_records),
        "axis_shapes": meta["axis_shapes"],
        "stats": stats,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
