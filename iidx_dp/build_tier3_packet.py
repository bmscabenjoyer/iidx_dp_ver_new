"""Build a Gate 3 blind 2H Tier 3 A/B packet from two `SearchIndex` snapshots.

Supports the Gate 3 two-hand comparisons:
  - `event_fixed_split` vs. `grid_fixed`
  - `event_segmented_split` vs. `event_fixed_split`

Both systems are queried on identical common query passages with
`exclude_same_song=True`, `|Δlog BPM| <= bpm_log_tol`, and `min_events`; only
cross-song top-1 disagreements that do not overlap on the same chart are kept,
at most one item per query `song_group_id`, deterministically round-robin
balanced across hold × high-async strata. Every SVG is rendered blind on the
physical-time axis (`render_passage_ms_svg(..., px_per_sec=72.0, blind=True)`).

Example:
  python -m iidx_dp.build_tier3_packet \
    --corpus data/v1_dp10_dp12_bms_ereter_20261223 \
    --index-a runs/event_fixed_split --index-b runs/grid_fixed \
    --out-dir runs/tier3_event_fixed_vs_grid_fixed \
    --system-a-name event_fixed_split --system-b-name grid_fixed \
    --n-items 40 --seed 42
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from iidx_dp.corpus import Corpus
from iidx_dp.search_index import SearchIndex
from iidx_dp.tier3_ab import (
    BLIND_PACKET_FILENAME,
    ANSWER_KEY_FILENAME,
    DisagreementPair,
    write_tier3_packet,
)
from iidx_dp.time_grid import PassageSpec

GATE3_INDEX_PAIRS: tuple[tuple[str, str], ...] = (
    ("event_fixed_split", "grid_fixed"),
    ("event_segmented_split", "event_fixed_split"),
)
HIGH_ASYNC_THRESHOLD: float = 0.5
SVG_PX_PER_SEC: float = 72.0


@dataclass(frozen=True)
class Gate3Disagreement:
    query_a_idx: int
    query_b_idx: int
    cand_a: dict[str, Any]
    cand_b: dict[str, Any]
    query_rec: dict[str, Any]
    sim_a_on_a: float | None
    sim_a_on_b: float | None
    sim_b_on_a: float | None
    sim_b_on_b: float | None


def _validate_bpm_log_tol(bpm_log_tol: float | None) -> float | None:
    if bpm_log_tol is None:
        return None
    try:
        value = float(bpm_log_tol)
    except (TypeError, ValueError) as exc:
        raise ValueError("bpm_log_tol must be finite and >= 0") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("bpm_log_tol must be finite and >= 0")
    return value


def _resolve_corpus(corpus: Any) -> Any:
    if isinstance(corpus, (str, Path)):
        return Corpus.open(corpus, allow_test=False)
    return corpus


def _resolve_index(index: Any, corpus: Any, fallback_name: str) -> Any:
    if hasattr(index, "records") and hasattr(index, "score_query"):
        return index
    root = Path(index)
    name = fallback_name or root.name
    fingerprint = str(getattr(corpus, "fingerprint", ""))
    return SearchIndex(name=name, label=name, root=root, corpus_fingerprint=fingerprint)


def _passage_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    chart = rec.get("chart_id", rec.get("chart_idx"))
    if rec.get("start_ms") is not None and rec.get("end_ms") is not None:
        return (str(chart), round(float(rec["start_ms"]), 3), round(float(rec["end_ms"]), 3))
    return (
        str(chart),
        round(float(rec.get("start_beat", 0.0)), 6),
        round(float(rec.get("end_beat", 0.0)), 6),
    )


def _records_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    chart_a = a.get("chart_id", a.get("chart_idx"))
    chart_b = b.get("chart_id", b.get("chart_idx"))
    if chart_a != chart_b:
        return False
    if (
        a.get("start_ms") is not None
        and a.get("end_ms") is not None
        and b.get("start_ms") is not None
        and b.get("end_ms") is not None
    ):
        return not (
            float(a["end_ms"]) <= float(b["start_ms"])
            or float(b["end_ms"]) <= float(a["start_ms"])
        )
    return not (
        float(a.get("end_beat", 0.0)) <= float(b.get("start_beat", 0.0))
        or float(b.get("end_beat", 0.0)) <= float(a.get("start_beat", 0.0))
    )


def _candidate_mask(
    index: Any,
    query_id: int,
    *,
    bpm_log_tol: float | None,
    min_events: int,
) -> np.ndarray:
    recs = index.records
    mask = np.asarray(index.n_events >= int(min_events), dtype=bool).copy()
    mask[int(query_id)] = False
    query_rec = recs[int(query_id)]
    query_song = str(query_rec.get("song_group_id") or "")
    if query_song:
        mask &= np.asarray(index.song_groups) != query_song
    else:
        mask &= np.asarray(index.chart_idx_arr) != int(query_rec.get("chart_idx", -1))
    if bpm_log_tol is not None:
        mask &= np.abs(index.log_bpm - float(index.log_bpm[int(query_id)])) <= float(bpm_log_tol)
    return mask


def _top1_candidate(
    index: Any,
    query_id: int,
    *,
    bpm_log_tol: float | None,
    min_events: int,
) -> tuple[int | None, np.ndarray | None]:
    mask = _candidate_mask(index, query_id, bpm_log_tol=bpm_log_tol, min_events=min_events)
    valid = np.flatnonzero(mask)
    if len(valid) == 0:
        return None, None
    scores, _ = index.score_query(int(query_id), axis_mode="split")
    ordered = valid[np.lexsort((valid, -scores[valid]))]
    return int(ordered[0]), scores


def _score_for_key(
    key_map: dict[tuple[Any, ...], int],
    scores: np.ndarray | None,
    rec: dict[str, Any],
) -> float | None:
    if scores is None:
        return None
    pos = key_map.get(_passage_key(rec))
    if pos is None or pos < 0 or pos >= len(scores):
        return None
    return float(scores[pos])


def _record_to_spec(rec: dict[str, Any]) -> PassageSpec:
    chart_idx = int(rec.get("chart_idx", 0))
    return PassageSpec(
        chart_id=str(rec.get("chart_id", chart_idx)),
        chart_idx=chart_idx,
        source=str(rec.get("source", "iidx_dp")),
        start_beat=float(rec.get("start_beat", 0.0)),
        end_beat=float(rec.get("end_beat", 0.0)),
        start_ms=float(rec.get("start_ms", 0.0)),
        end_ms=float(rec.get("end_ms", 0.0)),
        start_event_idx=int(rec.get("start_event_idx", 0)),
        end_event_idx=int(rec.get("end_event_idx", 0)),
        n_active_events=int(rec.get("n_events", rec.get("n_active_events", 0))),
        song_group_id=str(rec.get("song_group_id", "")),
    )


def _stratum_of(rec: dict[str, Any]) -> tuple[int, int]:
    has_hold = int(bool(rec.get("has_hold", False)))
    async_fraction = rec.get("async_fraction")
    try:
        high_async = int(float(async_fraction) >= HIGH_ASYNC_THRESHOLD)
    except (TypeError, ValueError):
        high_async = 0
    return (has_hold, high_async)


def _round_robin_strata(
    items: list[Gate3Disagreement],
    *,
    n_items: int,
    rng: np.random.Generator,
) -> list[Gate3Disagreement]:
    strata: dict[tuple[int, int], list[Gate3Disagreement]] = {}
    for item in items:
        strata.setdefault(_stratum_of(item.query_rec), []).append(item)
    keys = sorted(strata.keys())
    queues: dict[tuple[int, int], list[Gate3Disagreement]] = {}
    for key in keys:
        group = strata[key]
        perm = rng.permutation(len(group)).tolist()
        queues[key] = [group[i] for i in perm]
    key_order = [keys[i] for i in rng.permutation(len(keys)).tolist()]
    picked: list[Gate3Disagreement] = []
    while len(picked) < n_items:
        progressed = False
        for key in key_order:
            if len(picked) >= n_items:
                break
            queue = queues[key]
            if queue:
                picked.append(queue.pop())
                progressed = True
        if not progressed:
            break
    return picked


def select_gate3_disagreements(
    index_a: Any,
    index_b: Any,
    *,
    n_items: int = 40,
    seed: int = 42,
    bpm_log_tol: float | None = 0.10,
    min_events: int = 16,
    query_split: str = "val",
) -> tuple[list[Gate3Disagreement], dict[str, Any]]:
    """Select unique-song non-overlapping top-1 disagreements common to both indices."""
    bpm_log_tol = _validate_bpm_log_tol(bpm_log_tol)
    recs_a = index_a.records
    recs_b = index_b.records
    if getattr(index_a, "meta", {}).get("corpus_fingerprint") != getattr(index_b, "meta", {}).get("corpus_fingerprint"):
        raise ValueError("SearchIndex corpus fingerprints do not match")

    b_by_key: dict[tuple[Any, ...], int] = {}
    for pos, rec in enumerate(recs_b):
        b_by_key.setdefault(_passage_key(rec), pos)
    a_by_key: dict[tuple[Any, ...], int] = {}
    for pos, rec in enumerate(recs_a):
        a_by_key.setdefault(_passage_key(rec), pos)

    common_queries: list[tuple[int, int]] = []
    for pos_a, rec_a in enumerate(recs_a):
        if query_split not in ("all", "train+val") and rec_a.get("split") != query_split:
            continue
        pos_b = b_by_key.get(_passage_key(rec_a))
        if pos_b is None:
            continue
        if int(rec_a.get("n_events", index_a.n_events[pos_a])) < int(min_events):
            continue
        common_queries.append((pos_a, pos_b))

    disagreements: list[Gate3Disagreement] = []
    n_eligible = 0
    n_agreed = 0
    for pos_a, pos_b in common_queries:
        top_a, scores_a = _top1_candidate(
            index_a,
            pos_a,
            bpm_log_tol=bpm_log_tol,
            min_events=min_events,
        )
        top_b, scores_b = _top1_candidate(
            index_b,
            pos_b,
            bpm_log_tol=bpm_log_tol,
            min_events=min_events,
        )
        if top_a is None or top_b is None:
            continue
        n_eligible += 1
        rec_a = recs_a[top_a]
        rec_b = recs_b[top_b]
        if _passage_key(rec_a) == _passage_key(rec_b) or _records_overlap(rec_a, rec_b):
            n_agreed += 1
            continue
        query_rec = recs_a[pos_a]
        disagreements.append(
            Gate3Disagreement(
                query_a_idx=pos_a,
                query_b_idx=pos_b,
                cand_a=rec_a,
                cand_b=rec_b,
                query_rec=query_rec,
                sim_a_on_a=float(scores_a[top_a]) if scores_a is not None else None,
                sim_a_on_b=_score_for_key(a_by_key, scores_a, rec_b),
                sim_b_on_a=_score_for_key(b_by_key, scores_b, rec_a),
                sim_b_on_b=float(scores_b[top_b]) if scores_b is not None else None,
            )
        )

    rng = np.random.default_rng(seed)
    by_song: dict[str, list[Gate3Disagreement]] = {}
    for item in disagreements:
        song_key = str(item.query_rec.get("song_group_id") or item.query_rec.get("chart_id") or "")
        by_song.setdefault(song_key, []).append(item)

    # At most one item per query song_group_id; never duplicate to fill a shortage.
    unique_song_reps: list[Gate3Disagreement] = []
    for song_key in sorted(by_song.keys()):
        group = by_song[song_key]
        perm = rng.permutation(len(group)).tolist()
        unique_song_reps.append(group[perm[0]])

    selected = _round_robin_strata(unique_song_reps, n_items=max(0, int(n_items)), rng=rng)
    if len(selected) > 1:
        order = rng.permutation(len(selected)).tolist()
        selected = [selected[i] for i in order]

    stratum_counts: dict[str, int] = {}
    for item in selected:
        has_hold, high_async = _stratum_of(item.query_rec)
        label = (
            f"{'hold' if has_hold else 'no_hold'}_"
            f"{'high_async' if high_async else 'low_async'}"
        )
        stratum_counts[label] = stratum_counts.get(label, 0) + 1

    shortfall_reason: str | None = None
    if len(selected) < int(n_items):
        shortfall_reason = (
            f"Requested n_items={int(n_items)} but only {len(selected)} unique-song "
            f"disagreement queries were available across {len(common_queries)} common queries "
            f"({n_agreed} overlapping/same-top-1 agreements)."
        )

    stats: dict[str, Any] = {
        "n_total_queries_a": len(recs_a),
        "n_total_queries_b": len(recs_b),
        "n_common_queries": len(common_queries),
        "n_eligible_queries": n_eligible,
        "n_agreed": n_agreed,
        "n_disagreed": len(disagreements),
        "agreement_rate": round(n_agreed / n_eligible, 4) if n_eligible > 0 else 0.0,
        "n_unique_query_songs": len(by_song),
        "n_selected": len(selected),
        "n_items_requested": int(n_items),
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "high_async_threshold": HIGH_ASYNC_THRESHOLD,
        "shortfall_reason": shortfall_reason,
    }
    return selected, stats


def build_packet_from_indices(
    corpus: Any,
    index_a: Any,
    index_b: Any,
    *,
    out_dir: str | Path,
    system_a_name: str | None = None,
    system_b_name: str | None = None,
    n_items: int = 40,
    seed: int = 42,
    bpm_log_tol: float | None = 0.10,
    min_events: int = 16,
    query_split: str = "val",
    mode: str = "two_hand",
    packet_id: str | None = None,
    px_per_sec: float = SVG_PX_PER_SEC,
    extra_key_meta: dict[str, Any] | None = None,
    grid_checkpoint: Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Build a blind Gate 3 2H packet comparing two `SearchIndex` objects on common queries."""
    if query_split == "test" or str(query_split).startswith("test"):
        raise PermissionError("Tier 3 packets must never use the sealed test split")
    if mode != "two_hand":
        raise ValueError("Gate 3 packets are 2H only; mode must be 'two_hand'")
    bpm_log_tol = _validate_bpm_log_tol(bpm_log_tol)
    resolved_corpus = _resolve_corpus(corpus)
    resolved_a = None
    resolved_b = None
    name_a = system_a_name
    name_b = system_b_name
    if name_a != "grid_fixed":
        resolved_a = _resolve_index(index_a, resolved_corpus, "system_a")
        name_a = name_a or getattr(resolved_a, "name", "system_a")
    if name_b != "grid_fixed":
        resolved_b = _resolve_index(index_b, resolved_corpus, "system_b")
        name_b = name_b or getattr(resolved_b, "name", "system_b")
    if not name_a or not name_b or name_a == name_b:
        raise ValueError("system_a_name and system_b_name must be non-empty and distinct")
    if name_a == "grid_fixed" or name_b == "grid_fixed":
        if grid_checkpoint is None:
            raise ValueError("grid_fixed comparison requires --grid-checkpoint")
        from iidx_dp.eval_search import build_grid_passage_scorer

        if name_b == "grid_fixed":
            if resolved_a is None:
                raise ValueError("grid_fixed requires an event SearchIndex for the other system")
            resolved_b = build_grid_passage_scorer(
                resolved_a,
                corpus=resolved_corpus,
                grid_checkpoint=Path(grid_checkpoint),
                device=device,
            )
        else:
            if resolved_b is None:
                raise ValueError("grid_fixed requires an event SearchIndex for the other system")
            resolved_a = build_grid_passage_scorer(
                resolved_b,
                corpus=resolved_corpus,
                grid_checkpoint=Path(grid_checkpoint),
                device=device,
            )

    selected, stats = select_gate3_disagreements(
        resolved_a,
        resolved_b,
        n_items=n_items,
        seed=seed,
        bpm_log_tol=bpm_log_tol,
        min_events=min_events,
        query_split=query_split,
    )
    if not selected:
        raise ValueError("No cross-song top-1 disagreements found between the two SearchIndex systems")

    specs: list[PassageSpec] = []
    pairs: list[DisagreementPair] = []
    chart_meta_by_id: dict[str, dict[str, Any]] = {}
    for item in selected:
        query_spec = _record_to_spec(item.query_rec)
        cand_a_spec = _record_to_spec(item.cand_a)
        cand_b_spec = _record_to_spec(item.cand_b)
        q_idx = len(specs)
        specs.append(query_spec)
        a_idx = len(specs)
        specs.append(cand_a_spec)
        b_idx = len(specs)
        specs.append(cand_b_spec)
        pairs.append(
            DisagreementPair(
                query_idx=q_idx,
                cand_a_idx=a_idx,
                cand_b_idx=b_idx,
                sim_a_on_a=item.sim_a_on_a,
                sim_a_on_b=item.sim_a_on_b,
                sim_b_on_a=item.sim_b_on_a,
                sim_b_on_b=item.sim_b_on_b,
            )
        )
        for spec in (query_spec, cand_a_spec, cand_b_spec):
            if spec.chart_id in chart_meta_by_id:
                continue
            for rec in (item.query_rec, item.cand_a, item.cand_b):
                if str(rec.get("chart_id", rec.get("chart_idx"))) == spec.chart_id:
                    chart_meta_by_id[spec.chart_id] = {
                        "title": rec.get("title", ""),
                        "diftype": rec.get("diftype", ""),
                        "level": rec.get("level"),
                    }
                    break

    key_meta = {
        "corpus_fingerprint": getattr(resolved_corpus, "fingerprint", None),
        "bpm_log_tol": bpm_log_tol,
        "min_events": min_events,
        "query_split": query_split,
        "high_async_threshold": HIGH_ASYNC_THRESHOLD,
        "sampling_stats": stats,
        "shortfall_reason": stats["shortfall_reason"],
        "index_a_name": name_a,
        "index_b_name": name_b,
        "index_a_root": str(getattr(resolved_a, "root", "")),
        "index_b_root": str(getattr(resolved_b, "root", "")),
    }
    if grid_checkpoint is not None:
        key_meta["grid_checkpoint"] = str(grid_checkpoint)
        key_meta["device"] = str(device)
    if extra_key_meta:
        key_meta.update(extra_key_meta)

    blind_path, key_path = write_tier3_packet(
        resolved_corpus,
        specs,
        pairs,
        system_a_name=name_a,
        system_b_name=name_b,
        out_dir=out_dir,
        mode=mode,
        source="iidx_dp",
        split="val" if query_split == "val" else "train+val",
        seed=seed,
        packet_id=packet_id,
        extra_key_meta=key_meta,
        chart_meta_by_id=chart_meta_by_id,
        px_per_sec=px_per_sec,
    )
    return {
        "blind_packet": str(blind_path),
        "answer_key": str(key_path),
        "n_items": len(selected),
        "n_requested": int(n_items),
        "shortfall_reason": stats["shortfall_reason"],
        "sampling_stats": stats,
    }


build_gate3_packet = build_packet_from_indices
build_tier3_packet = build_packet_from_indices


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Gate 3 blind 2H A/B packet from two SearchIndex snapshots.")
    parser.add_argument("--corpus", required=True, help="Path to schema_version=1 corpus directory (test sealed).")
    parser.add_argument("--index-a", required=True, help="Path to System A SearchIndex directory.")
    parser.add_argument("--index-b", required=True, help="Path to System B SearchIndex directory.")
    parser.add_argument("--out-dir", required=True, help="Output directory for the blind A/B packet.")
    parser.add_argument("--system-a-name", default=None, help="Optional system A name in the answer key.")
    parser.add_argument("--system-b-name", default=None, help="Optional system B name in the answer key.")
    parser.add_argument("--packet-id", default=None, help="Optional opaque packet ID (unsafe IDs are hashed).")
    parser.add_argument("--n-items", type=int, default=40, help="Number of blind A/B pairs to sample (default: 40).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed (default: 42).")
    parser.add_argument("--bpm-log-tol", type=float, default=0.10, help="Max |Δlog BPM| for candidates (default: 0.10).")
    parser.add_argument("--min-events", type=int, default=16, help="Min active events per passage (default: 16).")
    parser.add_argument("--query-split", choices=("val", "all", "train", "train+val"), default="val")
    parser.add_argument(
        "--grid-checkpoint",
        type=Path,
        default=None,
        help="Grid DPChartEncoder checkpoint required when a system name is 'grid_fixed'.",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for grid scoring (default: cpu).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    corpus = Corpus.open(args.corpus, allow_test=False)
    report = build_packet_from_indices(
        corpus,
        args.index_a,
        args.index_b,
        out_dir=args.out_dir,
        system_a_name=args.system_a_name,
        system_b_name=args.system_b_name,
        n_items=args.n_items,
        seed=args.seed,
        bpm_log_tol=args.bpm_log_tol,
        min_events=args.min_events,
        query_split=args.query_split,
        packet_id=args.packet_id,
        grid_checkpoint=args.grid_checkpoint,
        device=args.device,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
