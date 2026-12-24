"""Tier 3 blind A/B packet schema, disagreement sampling, vote persistence, and scoring.

Strictly separates blind UI inputs from answer keys:
  - `packet_blind.json`: opaque `public_item_id` labels + pre-rendered normal and
    1P<->2P mirrored blind SVGs (no system names, chart IDs, or song titles).
  - `blind_ab_answer_key.json`: system assignments and full chart/score metadata,
    never served to the judging UI and read only during post-judging scoring.
  - `votes.jsonl`: atomic line-delimited JSON vote store compatible with both
    `render_chart.score_blind_ab_votes` and rich tag/note analysis here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from iidx_dp.corpus import ChartEvents
from iidx_dp.render_chart import render_passage_svg
from iidx_dp.time_grid import PassageSpec

PACKET_SCHEMA_VERSION = 1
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


@dataclass(frozen=True)
class DisagreementPair:
    """One query passage where System A and System B retrieve distinct top-1 candidates."""

    query_idx: int
    cand_a_idx: int
    cand_b_idx: int
    sim_a_on_a: float
    sim_a_on_b: float
    sim_b_on_a: float
    sim_b_on_b: float


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    """Sample cross-song top-1 disagreement pairs stratified across songs and levels.

    For each eligible query passage `i`, finds each system's top-1 candidate from a
    different song (`~same_song`) within `|Δlog BPM| <= bpm_log_tol` (disabled when
    `bpm_log_tol <= 0`). Queries where the two systems return overlapping passages on
    the same chart are counted as agreements and excluded from blind A/B judging.
    """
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

    # First pick at most one random disagreeing passage per song so one song cannot dominate.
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

    # Shuffle final presentation order so difficulty strata do not cluster visibly.
    order = rng.permutation(len(chosen)).tolist()
    return [chosen[i] for i in order]


def _round_robin_by_stratum(
    pool: list[DisagreementPair],
    stratum_fn: Callable[[DisagreementPair], tuple[str, int]],
    limit: int,
    rng: np.random.Generator,
) -> list[DisagreementPair]:
    """Draw up to `limit` items evenly across strata in deterministic seeded order."""
    if limit <= 0 or not pool:
        return []
    strata: dict[tuple[str, int], list[DisagreementPair]] = {}
    for item in pool:
        strata.setdefault(stratum_fn(item), []).append(item)

    keys = sorted(strata.keys())
    queues: dict[tuple[str, int], list[DisagreementPair]] = {}
    for key in keys:
        group = strata[key]
        perm = rng.permutation(len(group)).tolist()
        queues[key] = [group[i] for i in perm]

    picked: list[DisagreementPair] = []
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
) -> tuple[Path, Path]:
    """Render blind SVGs and write `packet_blind.json` + `blind_ab_answer_key.json`."""
    if split == "test":
        raise PermissionError("Tier 3 A/B packets must never be generated from the sealed test split")
    if mode not in ("one_hand", "two_hand"):
        raise ValueError(f"mode must be 'one_hand' or 'two_hand', got {mode!r}")
    if not system_a_name or not system_b_name or system_a_name == system_b_name:
        raise ValueError("system_a_name and system_b_name must be non-empty and distinct")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    highlight_side = 0 if mode == "one_hand" else None
    event_cache: dict[int, ChartEvents] = {}

    def get_events(chart_idx: int) -> ChartEvents:
        if chart_idx not in event_cache:
            event_cache[chart_idx] = corpus.events(chart_idx)
        return event_cache[chart_idx]

    def render_pair_svgs(spec: PassageSpec) -> tuple[str, str]:
        ev = get_events(int(spec.chart_idx))
        normal = render_passage_svg(
            ev,
            spec.start_beat,
            spec.end_beat,
            title="",
            blind=True,
            mirror=False,
            highlight_side=highlight_side,
        )
        mirrored = render_passage_svg(
            ev,
            spec.start_beat,
            spec.end_beat,
            title="",
            blind=True,
            mirror=True,
            highlight_side=highlight_side,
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
                    "sim_a_on_a": round(pair.sim_a_on_a, 5),
                    "sim_a_on_b": round(pair.sim_a_on_b, 5),
                    "sim_b_on_a": round(pair.sim_b_on_a, 5),
                    "sim_b_on_b": round(pair.sim_b_on_b, 5),
                },
            }
        )

    created_at = utc_now_iso()
    resolved_packet_id = packet_id or out_path.name
    blind_doc = {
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

    blind_path = out_path / BLIND_PACKET_FILENAME
    key_path = out_path / ANSWER_KEY_FILENAME
    blind_path.write_text(json.dumps(blind_doc, indent=2), encoding="utf-8")
    key_path.write_text(json.dumps(key_doc, indent=2), encoding="utf-8")
    return blind_path, key_path


def validate_vote_payload(
    payload: dict[str, Any],
    *,
    valid_item_ids: set[str] | frozenset[str],
    allowed_tag_ids: set[str] | frozenset[str] = _VALID_TAG_IDS,
) -> dict[str, Any]:
    """Validate and normalize one incoming UI vote payload."""
    if not isinstance(payload, dict):
        raise ValueError("Vote payload must be a JSON object")

    raw_id = payload.get("public_item_id")
    if not isinstance(raw_id, str) or raw_id not in valid_item_ids:
        raise ValueError(f"Unknown or missing public_item_id: {raw_id!r}")

    choice = payload.get("choice")
    if choice is not None and choice not in VALID_CHOICES:
        raise ValueError(f"choice must be one of {VALID_CHOICES} or null, got {choice!r}")

    raw_tags = payload.get("tags", [])
    if not isinstance(raw_tags, list) or not all(isinstance(t, str) for t in raw_tags):
        raise ValueError("tags must be a list of strings")
    tags = sorted({t for t in raw_tags if t in allowed_tag_ids})

    raw_note = payload.get("note", "")
    if raw_note is None:
        raw_note = ""
    if not isinstance(raw_note, str):
        raise ValueError("note must be a string")
    note = raw_note[:2000]

    return {
        "public_item_id": raw_id,
        "choice": choice,
        "tags": tags,
        "note": note,
        "mirrored_left": bool(payload.get("mirrored_left", False)),
        "mirrored_right": bool(payload.get("mirrored_right", False)),
        "updated_at": utc_now_iso(),
    }


def load_votes(votes_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load `votes.jsonl` keyed by `public_item_id` (last record wins if duplicates exist)."""
    path = Path(votes_path)
    votes: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return votes
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        item_key = row.get("public_item_id", row.get("item_id"))
        if item_key is None:
            continue
        key = str(item_key)
        votes[key] = {
            "public_item_id": key,
            "choice": row.get("choice"),
            "tags": list(row.get("tags", [])),
            "note": str(row.get("note", "")),
            "mirrored_left": bool(row.get("mirrored_left", False)),
            "mirrored_right": bool(row.get("mirrored_right", False)),
            "updated_at": str(row.get("updated_at", "")),
        }
    return votes


def save_vote(votes_path: str | Path, record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Upsert or clear one vote record in `votes.jsonl` via atomic file replacement."""
    path = Path(votes_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    votes = load_votes(path)
    key = str(record["public_item_id"])

    if record.get("choice") is None and not record.get("tags") and not str(record.get("note", "")).strip():
        votes.pop(key, None)
    else:
        votes[key] = record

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
    """Unblind and summarize Tier 3 A/B votes against the packet's answer key."""
    root = Path(packet_dir)
    key_file = Path(answer_key_path) if answer_key_path is not None else (root / ANSWER_KEY_FILENAME)
    votes_file = Path(votes_path) if votes_path is not None else (root / VOTES_FILENAME)

    key_data = json.loads(key_file.read_text(encoding="utf-8"))
    votes = load_votes(votes_file)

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
    p_val = exact_binomial_p_value(wins_a, wins_b)

    return {
        "packet_id": key_data.get("packet_id", root.name),
        "mode": key_data.get("mode"),
        "source": key_data.get("source"),
        "split": key_data.get("split"),
        "system_a": sys_a,
        "system_b": sys_b,
        "total_items": len(items),
        "answered": answered,
        "unanswered": unanswered,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "neither": neither,
        "decisive": decisive,
        "win_rate_a": round(wins_a / decisive, 4) if decisive > 0 else None,
        "sign_test_p_two_sided": round(p_val, 5) if p_val is not None else None,
        "position_bias": pos_counts,
        "mirror_usage": mirror_counts,
        "notes_count": notes_count,
        "by_tag": dict(sorted(by_tag.items())),
    }


def format_score_markdown(summary: dict[str, Any]) -> str:
    """Format a `score_tier3_packet` report as concise Markdown for `docs/EXPERIMENTS.md`."""
    win_rate = f"{summary['win_rate_a'] * 100:.1f}%" if summary["win_rate_a"] is not None else "n/a"
    p_str = f"{summary['sign_test_p_two_sided']:.4f}" if summary["sign_test_p_two_sided"] is not None else "n/a"
    lines = [
        f"### Tier 3 Blind A/B Summary: `{summary['packet_id']}`",
        "",
        f"- **Comparison:** `{summary['system_a']}` (A) vs. `{summary['system_b']}` (B) "
        f"| mode: `{summary['mode']}` | source: `{summary['source']}` | split: `{summary['split']}`",
        f"- **Completion:** `{summary['answered']}/{summary['total_items']}` answered "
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
