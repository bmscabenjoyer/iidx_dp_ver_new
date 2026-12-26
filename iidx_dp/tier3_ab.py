"""Tier 3 blind A/B packet schema (v2), disagreement sampling, vote persistence, and scoring.

Strictly separates blind UI inputs from answer keys:
  - `packet_blind.json`: opaque `public_item_id` labels + pre-rendered normal and
    1P<->2P mirrored blind physical-time SVGs (no system names, chart IDs, titles,
    ratings, paths, or model scores), plus a canonical `packet_fingerprint` and
    `assignment_commitment`.
  - `blind_ab_answer_key.json`: system assignments and full chart/score metadata,
    never served to the judging UI and read only during post-judging scoring.
  - `votes.jsonl`: atomic line-delimited JSON vote store keyed by
    `(packet_fingerprint, public_item_id)`; stale or foreign records are rejected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from iidx_dp.corpus import ChartEvents
from iidx_dp.render_chart import render_passage_ms_svg
from iidx_dp.time_grid import PassageSpec

PACKET_SCHEMA_VERSION: int = 2
BLIND_PACKET_FILENAME = "packet_blind.json"
ANSWER_KEY_FILENAME = "blind_ab_answer_key.json"
VOTES_FILENAME = "votes.jsonl"

VALID_CHOICES: tuple[str, ...] = ("left", "right", "tie", "neither")
DEFAULT_REASON_TAGS: tuple[dict[str, str], ...] = (
    {"id": "tempo", "label": "Tempo / BPM"},
    {"id": "shape", "label": "Pattern shape"},
    {"id": "holds", "label": "Holds (CN/HCN)"},
    {"id": "scratch", "label": "Scratch"},
    {"id": "2h_sync", "label": "2H sync / spread"},
    {"id": "density", "label": "Density / bursts"},
)
_VALID_TAG_IDS: frozenset[str] = frozenset(tag["id"] for tag in DEFAULT_REASON_TAGS)
_VOTES_LOCK = threading.RLock()


@dataclass(frozen=True)
class DisagreementPair:
    """One query passage where System A and System B retrieve distinct top-1 candidates."""

    query_idx: int
    cand_a_idx: int
    cand_b_idx: int
    sim_a_on_a: float | None
    sim_a_on_b: float | None
    sim_b_on_a: float | None
    sim_b_on_b: float | None


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def packet_fingerprint(blind_doc: dict) -> str:
    """Return the canonical SHA-256 digest of a blind packet excluding volatile fields."""
    if not isinstance(blind_doc, dict):
        raise ValueError("blind_doc must be a JSON object")
    payload = {
        key: value
        for key, value in blind_doc.items()
        if key not in ("packet_fingerprint", "created_at")
    }
    return _sha256_json(payload)


def _assignment_side(item: dict[str, Any], side: str) -> Any:
    direct = item.get(side)
    if direct is not None:
        sys_key = f"{side}_system"
        if sys_key in item and isinstance(direct, dict) and "system" not in direct:
            return {"system": item.get(sys_key), "candidate": direct}
        return direct
    return {
        "system": item.get(f"{side}_system"),
        "candidate": item.get(f"{side}_meta"),
    }


def assignment_commitment(answer_key: dict) -> str:
    """Return the SHA-256 commitment over seed, systems, and per-item left/right candidates."""
    if not isinstance(answer_key, dict):
        raise ValueError("answer_key must be a JSON object")
    systems = answer_key.get("systems")
    if systems is None:
        systems = [answer_key.get("system_a"), answer_key.get("system_b")]
    items = answer_key.get("items") or []
    canonical_items = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("answer_key items must be JSON objects")
        canonical_items.append(
            {
                "public_item_id": item.get("public_item_id", item.get("item_id")),
                "left": _assignment_side(item, "left"),
                "right": _assignment_side(item, "right"),
            }
        )
    payload = {
        "seed": answer_key.get("seed"),
        "systems": systems,
        "items": canonical_items,
    }
    return _sha256_json(payload)


def _passages_overlap(a: PassageSpec, b: PassageSpec) -> bool:
    """Return True when two passages lie on the same chart with overlapping beat intervals."""
    if a.chart_id != b.chart_id:
        return False
    return not (a.end_beat <= b.start_beat or b.end_beat <= a.start_beat)


def select_disagreement_pairs(
    specs: list[PassageSpec],
    mean_log_bpm: np.ndarray,
    sim_a_block_fn: Callable[[int, int], np.ndarray],
    sim_b_block_fn: Callable[[int, int], np.ndarray],
    *,
    n_items: int = 40,
    bpm_log_tol: float = 0.10,
    min_events: int = 16,
    levels: list[int | None] | None = None,
    seed: int = 42,
    chunk_size: int = 256,
) -> tuple[list[DisagreementPair], dict[str, Any]]:
    """Sample cross-song top-1 disagreement pairs stratified across songs and levels."""
    n = len(specs)
    if n < 2 or n_items <= 0:
        return [], {
            "n_total_passages": n,
            "n_eligible_queries": 0,
            "n_agreed": 0,
            "n_disagreed": 0,
            "agreement_rate": 0.0,
            "n_selected": 0,
        }
    if levels is not None and len(levels) != n:
        raise ValueError(f"levels length ({len(levels)}) must match specs length ({n})")

    log_bpm = np.asarray(mean_log_bpm, dtype=np.float64)
    if log_bpm.shape != (n,):
        raise ValueError(f"mean_log_bpm must have shape ({n},), got {log_bpm.shape}")

    chart_ids = np.array([p.chart_id for p in specs])
    song_groups = np.array([p.song_group_id for p in specs])
    active_ok = np.array([p.n_active_events >= min_events for p in specs], dtype=bool)

    disagreements: list[DisagreementPair] = []
    n_eligible = 0
    n_agreed = 0

    for lo in range(0, n, chunk_size):
        hi = min(n, lo + chunk_size)
        block_a = np.asarray(sim_a_block_fn(lo, hi), dtype=np.float32)
        block_b = np.asarray(sim_b_block_fn(lo, hi), dtype=np.float32)

        for offset in range(hi - lo):
            i = lo + offset
            if not active_ok[i]:
                continue
            same_chart = chart_ids == chart_ids[i]
            same_song = (same_chart | (song_groups == song_groups[i])) if song_groups[i] else same_chart
            cand_mask = active_ok & (~same_song)
            if bpm_log_tol > 0.0:
                cand_mask = cand_mask & (np.abs(log_bpm - log_bpm[i]) <= bpm_log_tol)
            if int(cand_mask.sum()) < 2:
                continue

            row_a = np.where(cand_mask, block_a[offset], -np.inf)
            row_b = np.where(cand_mask, block_b[offset], -np.inf)
            top_a = int(np.argmax(row_a))
            top_b = int(np.argmax(row_b))
            n_eligible += 1

            if _passages_overlap(specs[top_a], specs[top_b]):
                n_agreed += 1
                continue

            disagreements.append(
                DisagreementPair(
                    query_idx=i,
                    cand_a_idx=top_a,
                    cand_b_idx=top_b,
                    sim_a_on_a=float(block_a[offset, top_a]),
                    sim_a_on_b=float(block_a[offset, top_b]),
                    sim_b_on_a=float(block_b[offset, top_a]),
                    sim_b_on_b=float(block_b[offset, top_b]),
                )
            )

    selected = _stratified_select_pairs(disagreements, specs, levels=levels, n_items=n_items, seed=seed)
    stats = {
        "n_total_passages": n,
        "n_eligible_queries": n_eligible,
        "n_agreed": n_agreed,
        "n_disagreed": len(disagreements),
        "agreement_rate": round(n_agreed / n_eligible, 4) if n_eligible > 0 else 0.0,
        "n_selected": len(selected),
    }
    return selected, stats


def _stratified_select_pairs(
    pairs: list[DisagreementPair],
    specs: list[PassageSpec],
    *,
    levels: list[int | None] | None,
    n_items: int,
    seed: int,
) -> list[DisagreementPair]:
    """Select up to `n_items` pairs prioritizing distinct songs and balanced `(source, level)`."""
    if not pairs or n_items <= 0:
        return []
    rng = np.random.default_rng(seed)

    by_song: dict[str, list[DisagreementPair]] = {}
    for pair in pairs:
        spec = specs[pair.query_idx]
        song_key = spec.song_group_id or spec.chart_id
        by_song.setdefault(song_key, []).append(pair)

    primary_pool: list[DisagreementPair] = []
    overflow_pool: list[DisagreementPair] = []
    for song_key in sorted(by_song.keys()):
        group = by_song[song_key]
        perm = rng.permutation(len(group)).tolist()
        primary_pool.append(group[perm[0]])
        overflow_pool.extend(group[idx] for idx in perm[1:])

    def stratum_of(pair: DisagreementPair) -> tuple[str, int]:
        src = specs[pair.query_idx].source
        lvl = levels[pair.query_idx] if levels is not None else None
        return (src, -1 if lvl is None else int(lvl))

    chosen = _round_robin_by_stratum(primary_pool, stratum_of, n_items, rng)
    if len(chosen) < n_items and overflow_pool:
        extra = _round_robin_by_stratum(overflow_pool, stratum_of, n_items - len(chosen), rng)
        chosen.extend(extra)

    order = rng.permutation(len(chosen)).tolist()
    return [chosen[i] for i in order]


def _round_robin_by_stratum(
    pool: list[Any],
    stratum_fn: Callable[[Any], tuple[Any, ...]],
    limit: int,
    rng: np.random.Generator,
) -> list[Any]:
    """Draw up to `limit` items evenly across strata in deterministic seeded order."""
    if limit <= 0 or not pool:
        return []
    strata: dict[tuple[Any, ...], list[Any]] = {}
    for item in pool:
        strata.setdefault(stratum_fn(item), []).append(item)

    keys = sorted(strata.keys())
    queues: dict[tuple[Any, ...], list[Any]] = {}
    for key in keys:
        group = strata[key]
        perm = rng.permutation(len(group)).tolist()
        queues[key] = [group[i] for i in perm]

    picked: list[Any] = []
    key_order = [keys[i] for i in rng.permutation(len(keys)).tolist()]
    while len(picked) < limit:
        progressed = False
        for key in key_order:
            if len(picked) >= limit:
                break
            q = queues[key]
            if q:
                picked.append(q.pop())
                progressed = True
        if not progressed:
            break
    return picked


def _contains_sensitive_token(value: str, tokens: set[str]) -> bool:
    low = value.lower()
    return any(token in low for token in tokens if len(token) >= 2)


def _opaque_packet_id(
    explicit: str | None,
    basis: Any,
    sensitive_tokens: set[str],
) -> str:
    if isinstance(explicit, str) and explicit.strip():
        candidate = explicit.strip()
        if not _contains_sensitive_token(candidate, sensitive_tokens):
            return candidate
        return "pkt_" + hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:16]
    return "pkt_" + _sha256_json(basis)[:16]


def write_tier3_packet(
    corpus: Any,
    specs: list[PassageSpec],
    pairs: list[DisagreementPair],
    *,
    system_a_name: str,
    system_b_name: str,
    out_dir: str | Path,
    mode: str = "two_hand",
    source: str = "iidx_dp",
    split: str = "val",
    seed: int = 42,
    packet_id: str | None = None,
    extra_key_meta: dict[str, Any] | None = None,
    chart_meta_by_id: dict[str, dict[str, Any]] | None = None,
    px_per_sec: float = 72.0,
) -> tuple[Path, Path]:
    """Render blind physical-time SVGs and write schema-v2 blind packet + answer key."""
    if split == "test":
        raise PermissionError("Tier 3 A/B packets must never be generated from the sealed test split")
    if mode not in ("one_hand", "two_hand"):
        raise ValueError(f"mode must be 'one_hand' or 'two_hand', got {mode!r}")
    if not system_a_name or not system_b_name or system_a_name == system_b_name:
        raise ValueError("system_a_name and system_b_name must be non-empty and distinct")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    event_cache: dict[int, ChartEvents] = {}

    def get_events(chart_idx: int) -> ChartEvents:
        if chart_idx not in event_cache:
            event_cache[chart_idx] = corpus.events(chart_idx)
        return event_cache[chart_idx]

    def render_pair_svgs(spec: PassageSpec) -> tuple[str, str]:
        ev = get_events(int(spec.chart_idx))
        normal = render_passage_ms_svg(
            ev,
            float(spec.start_ms),
            float(spec.end_ms),
            start_beat=float(spec.start_beat),
            end_beat=float(spec.end_beat),
            mirror=False,
            px_per_sec=px_per_sec,
            title="",
            blind=True,
        )
        mirrored = render_passage_ms_svg(
            ev,
            float(spec.start_ms),
            float(spec.end_ms),
            start_beat=float(spec.start_beat),
            end_beat=float(spec.end_beat),
            mirror=True,
            px_per_sec=px_per_sec,
            title="",
            blind=True,
        )
        return normal, mirrored

    def spec_meta(spec: PassageSpec) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "chart_id": spec.chart_id,
            "song_group_id": spec.song_group_id,
            "chart_idx": int(spec.chart_idx),
            "source": spec.source,
            "start_beat": float(spec.start_beat),
            "end_beat": float(spec.end_beat),
            "start_ms": round(float(spec.start_ms), 1),
            "end_ms": round(float(spec.end_ms), 1),
            "n_active_events": int(spec.n_active_events),
        }
        if chart_meta_by_id and spec.chart_id in chart_meta_by_id:
            meta.update(chart_meta_by_id[spec.chart_id])
        return meta

    blind_items: list[dict[str, Any]] = []
    key_items: list[dict[str, Any]] = []

    for idx, pair in enumerate(pairs):
        q_spec = specs[pair.query_idx]
        a_spec = specs[pair.cand_a_idx]
        b_spec = specs[pair.cand_b_idx]

        q_svg, q_mirror_svg = render_pair_svgs(q_spec)
        a_svg, a_mirror_svg = render_pair_svgs(a_spec)
        b_svg, b_mirror_svg = render_pair_svgs(b_spec)

        swap = bool(rng.integers(0, 2))
        public_id = f"item_{idx + 1:03d}"

        left_svg, left_mirror_svg = (b_svg, b_mirror_svg) if swap else (a_svg, a_mirror_svg)
        right_svg, right_mirror_svg = (a_svg, a_mirror_svg) if swap else (b_svg, b_mirror_svg)
        left_sys = system_b_name if swap else system_a_name
        right_sys = system_a_name if swap else system_b_name
        left_spec = b_spec if swap else a_spec
        right_spec = a_spec if swap else b_spec

        blind_items.append(
            {
                "public_item_id": public_id,
                "index": idx + 1,
                "query_svg": q_svg,
                "query_mirror_svg": q_mirror_svg,
                "left_svg": left_svg,
                "left_mirror_svg": left_mirror_svg,
                "right_svg": right_svg,
                "right_mirror_svg": right_mirror_svg,
            }
        )
        key_items.append(
            {
                "item_id": f"{q_spec.chart_id}:{q_spec.start_beat:g}-{q_spec.end_beat:g}:{idx}",
                "public_item_id": public_id,
                "left_system": left_sys,
                "right_system": right_sys,
                "query_meta": spec_meta(q_spec),
                "left_meta": spec_meta(left_spec),
                "right_meta": spec_meta(right_spec),
                "scores": {
                    "sim_a_on_a": (
                        None if pair.sim_a_on_a is None else round(pair.sim_a_on_a, 5)
                    ),
                    "sim_a_on_b": (
                        None if pair.sim_a_on_b is None else round(pair.sim_a_on_b, 5)
                    ),
                    "sim_b_on_a": (
                        None if pair.sim_b_on_a is None else round(pair.sim_b_on_a, 5)
                    ),
                    "sim_b_on_b": (
                        None if pair.sim_b_on_b is None else round(pair.sim_b_on_b, 5)
                    ),
                },
            }
        )

    created_at = utc_now_iso()
    sensitive_tokens: set[str] = {
        str(system_a_name).strip().lower(),
        str(system_b_name).strip().lower(),
    }
    for spec in specs:
        for token in (spec.chart_id, spec.song_group_id):
            if token:
                sensitive_tokens.add(str(token).strip().lower())
        if chart_meta_by_id and spec.chart_id in chart_meta_by_id:
            for field in ("title", "diftype"):
                value = chart_meta_by_id[spec.chart_id].get(field)
                if value:
                    sensitive_tokens.add(str(value).strip().lower())
    resolved_packet_id = _opaque_packet_id(
        packet_id,
        {
            "seed": int(seed),
            "system_a": system_a_name,
            "system_b": system_b_name,
            "items": [
                {"public_item_id": item["public_item_id"], "item_id": item["item_id"]}
                for item in key_items
            ],
        },
        sensitive_tokens,
    )

    blind_doc: dict[str, Any] = {
        "schema_version": PACKET_SCHEMA_VERSION,
        "packet_id": resolved_packet_id,
        "mode": mode,
        "source": source,
        "split": split,
        "created_at": created_at,
        "reason_tags": list(DEFAULT_REASON_TAGS),
        "items": blind_items,
    }
    key_doc: dict[str, Any] = {
        "schema_version": PACKET_SCHEMA_VERSION,
        "packet_id": resolved_packet_id,
        "mode": mode,
        "source": source,
        "split": split,
        "created_at": created_at,
        "seed": int(seed),
        "system_a": system_a_name,
        "system_b": system_b_name,
        "items": key_items,
    }
    if extra_key_meta:
        key_doc["metadata"] = extra_key_meta

    commitment = assignment_commitment(key_doc)
    blind_doc["assignment_commitment"] = commitment
    key_doc["assignment_commitment"] = commitment
    fingerprint = packet_fingerprint(blind_doc)
    blind_doc["packet_fingerprint"] = fingerprint
    key_doc["packet_fingerprint"] = fingerprint

    blind_path = out_path / BLIND_PACKET_FILENAME
    key_path = out_path / ANSWER_KEY_FILENAME
    blind_path.write_text(json.dumps(blind_doc, indent=2), encoding="utf-8")
    key_path.write_text(json.dumps(key_doc, indent=2), encoding="utf-8")
    return blind_path, key_path


def validate_vote_payload(
    payload: dict[str, Any],
    *,
    packet_id: str,
    packet_fingerprint: str,
    valid_item_ids: set[str] | frozenset[str],
    allowed_tag_ids: set[str] | frozenset[str] = _VALID_TAG_IDS,
) -> dict[str, Any]:
    """Validate and normalize one incoming UI vote payload for schema v2."""
    if not isinstance(payload, dict):
        raise ValueError("Vote payload must be a JSON object")

    raw_id = payload.get("public_item_id")
    if not isinstance(raw_id, str) or raw_id not in valid_item_ids:
        raise ValueError(f"Unknown or missing public_item_id: {raw_id!r}")

    choice = payload.get("choice")
    if choice is not None and choice not in VALID_CHOICES:
        raise ValueError(f"choice must be one of {VALID_CHOICES} or null, got {choice!r}")

    raw_tags = payload.get("tags", [])
    if raw_tags is None:
        raw_tags = []
    if not isinstance(raw_tags, list) or not all(isinstance(t, str) for t in raw_tags):
        raise ValueError("tags must be a list of strings")
    allowed = frozenset(str(t) for t in allowed_tag_ids)
    for tag in raw_tags:
        if tag not in allowed:
            raise ValueError(f"Invalid tag: {tag!r}")
    tags = sorted(set(raw_tags))

    raw_note = payload.get("note", "")
    if raw_note is None:
        raw_note = ""
    if not isinstance(raw_note, str):
        raise ValueError("note must be a string")
    note = raw_note[:2000]

    vote_fp = payload.get("packet_fingerprint")
    if not isinstance(vote_fp, str) or vote_fp != packet_fingerprint:
        raise ValueError("Vote packet fingerprint mismatch")

    schema_version = payload.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != PACKET_SCHEMA_VERSION:
        raise ValueError(f"Unsupported vote schema_version: {schema_version!r}")
    if payload.get("packet_id") != packet_id:
        raise ValueError("Vote packet_id mismatch")

    return {
        "schema_version": PACKET_SCHEMA_VERSION,
        "packet_id": packet_id,
        "packet_fingerprint": packet_fingerprint,
        "public_item_id": raw_id,
        "choice": choice,
        "tags": tags,
        "note": note,
        "mirrored_left": bool(payload.get("mirrored_left", False)),
        "mirrored_right": bool(payload.get("mirrored_right", False)),
        "updated_at": utc_now_iso(),
    }


def load_votes(
    votes_path: str | Path,
    packet_fingerprint: str | None = None,
    *,
    expected_packet_fingerprint: str | None = None,
    expected_fingerprint: str | None = None,
    packet_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load `votes.jsonl` keyed by `public_item_id`, rejecting stale/foreign packets."""
    expected = packet_fingerprint
    if expected is None:
        expected = expected_packet_fingerprint
    if expected is None:
        expected = expected_fingerprint

    path = Path(votes_path)
    votes: dict[str, dict[str, Any]] = {}
    with _VOTES_LOCK:
        if not path.is_file():
            return votes
        text = path.read_text(encoding="utf-8")
    file_fp: str | None = None
    for line in text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("Vote packet fingerprint mismatch")
        row_fp = row.get("packet_fingerprint")
        if not isinstance(row_fp, str) or not row_fp:
            raise ValueError("Vote packet fingerprint mismatch")
        if file_fp is not None and row_fp != file_fp:
            raise ValueError("Vote packet fingerprint mismatch")
        if expected is not None and row_fp != expected:
            raise ValueError("Vote packet fingerprint mismatch")
        if packet_id is not None and row.get("packet_id") != packet_id:
            raise ValueError("Vote packet fingerprint mismatch")
        raw_id = row.get("public_item_id", row.get("item_id"))
        if not isinstance(raw_id, str) or not raw_id:
            raise ValueError("Vote record missing public_item_id")
        file_fp = row_fp
        record = dict(row)
        record["public_item_id"] = raw_id
        record["choice"] = row.get("choice")
        record["tags"] = list(row.get("tags", []))
        record["note"] = str(row.get("note", ""))
        record["mirrored_left"] = bool(row.get("mirrored_left", False))
        record["mirrored_right"] = bool(row.get("mirrored_right", False))
        record["updated_at"] = str(row.get("updated_at", ""))
        votes[raw_id] = record
    return votes


def save_vote(
    votes_path: str | Path,
    record: dict[str, Any],
    *,
    packet_fingerprint: str | None = None,
    packet_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Upsert or clear one vote record in `votes.jsonl` via atomic file replacement."""
    path = Path(votes_path)
    item_key = record.get("public_item_id")
    if not isinstance(item_key, str) or not item_key:
        raise ValueError("Vote record missing public_item_id")
    rec_fp = packet_fingerprint or record.get("packet_fingerprint")
    if not isinstance(rec_fp, str) or not rec_fp:
        raise ValueError("Vote packet fingerprint mismatch")
    rec_pid = packet_id if packet_id is not None else record.get("packet_id")

    with _VOTES_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        votes = load_votes(path, packet_fingerprint=rec_fp, packet_id=rec_pid)
        if record.get("choice") is None and not record.get("tags") and not str(record.get("note", "")).strip():
            votes.pop(item_key, None)
        else:
            votes[item_key] = dict(record)

        ordered_lines = [json.dumps(votes[k], ensure_ascii=False) for k in sorted(votes.keys())]
        body = ("\n".join(ordered_lines) + "\n") if ordered_lines else ""

        fd, tmp_name = tempfile.mkstemp(prefix=".votes_", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    return votes


def exact_binomial_p_value(wins_a: int, wins_b: int) -> float | None:
    """Return exact two-sided sign-test p-value for H0: p = 0.5 on decisive A/B outcomes."""
    n = wins_a + wins_b
    if n <= 0:
        return None
    k = min(wins_a, wins_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, 2.0 * tail)


def score_tier3_packet(
    packet_dir: str | Path,
    *,
    votes_path: str | Path | None = None,
    answer_key_path: str | Path | None = None,
) -> dict[str, Any]:
    """Unblind and summarize Tier 3 A/B votes after verifying v2 packet integrity."""
    root = Path(packet_dir)
    blind_file = root / BLIND_PACKET_FILENAME
    key_file = Path(answer_key_path) if answer_key_path is not None else (root / ANSWER_KEY_FILENAME)
    votes_file = Path(votes_path) if votes_path is not None else (root / VOTES_FILENAME)

    blind_doc = json.loads(blind_file.read_text(encoding="utf-8"))
    key_data = json.loads(key_file.read_text(encoding="utf-8"))

    blind_fp = blind_doc.get("packet_fingerprint")
    if not isinstance(blind_fp, str) or packet_fingerprint(blind_doc) != blind_fp:
        raise ValueError("Packet fingerprint mismatch")
    if key_data.get("packet_fingerprint") != blind_fp:
        raise ValueError("Packet fingerprint mismatch")
    if key_data.get("packet_id") != blind_doc.get("packet_id"):
        raise ValueError("Packet ID mismatch")

    recomputed_commitment = assignment_commitment(key_data)
    if (
        recomputed_commitment != key_data.get("assignment_commitment")
        or recomputed_commitment != blind_doc.get("assignment_commitment")
    ):
        raise ValueError("Answer key commitment mismatch")

    votes = load_votes(
        votes_file,
        packet_fingerprint=blind_fp,
        packet_id=blind_doc.get("packet_id"),
    )

    sys_a = str(key_data["system_a"])
    sys_b = str(key_data["system_b"])
    items = key_data.get("items", [])

    wins_a = 0
    wins_b = 0
    ties = 0
    neither = 0
    unanswered = 0
    pos_counts = {"left": 0, "right": 0, "tie": 0, "neither": 0}
    mirror_counts = {"mirrored_left": 0, "mirrored_right": 0, "any_mirrored": 0}
    by_tag: dict[str, dict[str, int]] = {}
    notes_count = 0

    for record in items:
        item_key = str(record.get("public_item_id", record.get("item_id")))
        vote = votes.get(item_key)
        choice = vote.get("choice") if vote else None
        if choice not in VALID_CHOICES:
            unanswered += 1
            continue

        pos_counts[choice] += 1
        assert vote is not None
        if vote.get("mirrored_left"):
            mirror_counts["mirrored_left"] += 1
        if vote.get("mirrored_right"):
            mirror_counts["mirrored_right"] += 1
        if vote.get("mirrored_left") or vote.get("mirrored_right"):
            mirror_counts["any_mirrored"] += 1
        if str(vote.get("note", "")).strip():
            notes_count += 1

        if choice == "left":
            outcome = "wins_a" if record.get("left_system") == sys_a else "wins_b"
        elif choice == "right":
            outcome = "wins_a" if record.get("right_system") == sys_a else "wins_b"
        elif choice == "tie":
            outcome = "ties"
        else:
            outcome = "neither"

        if outcome == "wins_a":
            wins_a += 1
        elif outcome == "wins_b":
            wins_b += 1
        elif outcome == "ties":
            ties += 1
        else:
            neither += 1

        for tag in vote.get("tags", []):
            bucket = by_tag.setdefault(
                str(tag),
                {"total": 0, "wins_a": 0, "wins_b": 0, "ties": 0, "neither": 0},
            )
            bucket["total"] += 1
            bucket[outcome] += 1

    decisive = wins_a + wins_b
    answered = decisive + ties + neither
    decisive_rate_a = wins_a / decisive if decisive > 0 else None
    p_val = exact_binomial_p_value(wins_a, wins_b)

    return {
        "packet_id": key_data.get("packet_id", root.name),
        "mode": key_data.get("mode"),
        "source": key_data.get("source"),
        "split": key_data.get("split"),
        "system_a": sys_a,
        "system_b": sys_b,
        "n_items": len(items),
        "total_items": len(items),
        "answered": answered,
        "unanswered": unanswered,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "neither": neither,
        "decisive": decisive,
        "decisive_rate_a": decisive_rate_a,
        "two_sided_sign_test_p": p_val,
        "win_rate_a": decisive_rate_a,
        "sign_test_p_two_sided": p_val,
        "position_bias": pos_counts,
        "mirror_usage": mirror_counts,
        "notes_count": notes_count,
        "by_tag": dict(sorted(by_tag.items())),
    }


def format_score_markdown(summary: dict[str, Any]) -> str:
    """Format a `score_tier3_packet` report as concise Markdown for `docs/EXPERIMENTS.md`."""
    win_rate_value = summary.get("decisive_rate_a", summary.get("win_rate_a"))
    p_value = summary.get("two_sided_sign_test_p", summary.get("sign_test_p_two_sided"))
    win_rate = f"{win_rate_value * 100:.1f}%" if win_rate_value is not None else "n/a"
    p_str = f"{p_value:.4f}" if p_value is not None else "n/a"
    total = summary.get("n_items", summary.get("total_items", 0))
    lines = [
        f"### Tier 3 Blind A/B Summary: `{summary['packet_id']}`",
        "",
        f"- **Comparison:** `{summary['system_a']}` (A) vs. `{summary['system_b']}` (B) "
        f"| mode: `{summary.get('mode')}` | source: `{summary.get('source')}` | split: `{summary.get('split')}`",
        f"- **Completion:** `{summary['answered']}/{total}` answered "
        f"(`{summary['unanswered']}` unanswered)",
        f"- **Outcome:** A wins `{summary['wins_a']}`, B wins `{summary['wins_b']}`, "
        f"ties `{summary['ties']}`, neither `{summary['neither']}` "
        f"(A decisive win rate `{win_rate}`, two-sided sign test `p = {p_str}`)",
        f"- **Position check:** left `{summary['position_bias']['left']}`, "
        f"right `{summary['position_bias']['right']}` | mirror used on "
        f"`{summary['mirror_usage']['any_mirrored']}` items | notes `{summary['notes_count']}`",
    ]
    if summary["by_tag"]:
        lines.extend(
            [
                "",
                "| Reason Tag | Total | A Wins | B Wins | Ties | Neither |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for tag, counts in summary["by_tag"].items():
            lines.append(
                f"| `{tag}` | {counts['total']} | {counts['wins_a']} | "
                f"{counts['wins_b']} | {counts['ties']} | {counts['neither']} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score a completed Tier 3 blind A/B judging packet.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Unblind votes.jsonl against blind_ab_answer_key.json.")
    p_score.add_argument("packet_dir", type=str, help="Path to Tier 3 packet directory.")
    p_score.add_argument("--votes", type=str, default=None, help="Optional explicit path to votes.jsonl.")
    p_score.add_argument("--key", type=str, default=None, help="Optional explicit path to blind_ab_answer_key.json.")
    p_score.add_argument("--markdown", action="store_true", help="Print a Markdown summary instead of JSON.")
    p_score.add_argument("--out", type=str, default=None, help="Optional file path to save the summary.")

    args = parser.parse_args(argv)
    if args.command == "score":
        summary = score_tier3_packet(args.packet_dir, votes_path=args.votes, answer_key_path=args.key)
        output = format_score_markdown(summary) if args.markdown else json.dumps(summary, indent=2)
        if args.out:
            Path(args.out).write_text(output + "\n", encoding="utf-8")
        print(output)


if __name__ == "__main__":
    main()
