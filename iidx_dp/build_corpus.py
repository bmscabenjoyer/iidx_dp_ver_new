"""Offline builder producing a schema_version=1 corpus from read-only snapshots.

Reads existing local snapshots without making any network requests:
  - IIDX DP10/11/12 dense arrays, labeled manifest, Zasa ratings, and saved
    Ereter HTML snapshots (recovering full-precision sort-value, analytics
    counts, and MAXCL lamp label/code).
  - Strict BMS delta charts (excluding STOPs, mines, and random branches) with
    full-precision Ereter DPBMS EC/HC ratings and #TOTAL.
  - Optional v14 charts.parquet to preserve existing song-to-split assignments.

Usage:
    python3 -m iidx_dp.build_corpus \\
        --iidx-data ../iidx_data \\
        --bms-data ../bms_delta_data \\
        --v14-splits ../dp_encoder/corpora/v14_dp11_dp12_bms/charts.parquet \\
        --out data/v1_dp10_dp12_bms
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import unicodedata
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from .corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    REQUIRED_TABLE_COLUMNS,
    SCHEMA_VERSION,
    STRING_COLUMNS,
    TAP,
    Corpus,
    sha256_file,
    validate_hold_state,
)
from .parse_ereter import (
    _auto_discover,
    _read_html,
    parse_ereter_dpbms_html,
    parse_ereter_ratings_html,
    parse_ereter_stats_html,
)

ROWS_PER_BEAT = 48
ROWS_PER_UNIT = 4 * ROWS_PER_BEAT
SP_OR_DP_COLUMNS = 17
ENDPOINT_KIND = {2: 0, 4: 1, 6: 2, 8: 3}  # CN, HCN, BSS, MSS
BODY_KIND = {3: 0, 5: 1, 7: 2, 9: 3}

DIFTYPE_RE = re.compile(r"\[(?:SP|DP)\s+([^\]]+)\]")
SPLIT_PRIORITY = ("test", "val", "train")

INT16_COLUMNS = ("level", "delta_level")
INT64_COLUMNS = (
    "iidx_count_fc",
    "iidx_count_exh",
    "iidx_count_hc",
    "iidx_count_ec",
    "iidx_count_aaa",
    "iidx_count_aa",
    "iidx_count_a",
    "iidx_analytics_count_ec",
    "iidx_analytics_count_hc",
    "iidx_analytics_count_exh",
    "bms_count_ec",
    "bms_count_hc",
)
FLOAT32_COLUMNS = ("dbr_level", "bpm_min", "bpm_max", "gauge_total", "label_match_score")
FLOAT64_COLUMNS = (
    "total_ms",
    "duration_ms",
    "iidx_rating_ec",
    "iidx_rating_hc",
    "iidx_rating_exh",
    "iidx_rating_stat",
    "iidx_max_score_pct",
    "zasa_rating",
    "bms_rating_ec",
    "bms_rating_hc",
    "bms_rate_ec_pct",
    "bms_rate_hc_pct",
)


# ---------------------------------------------------------------------------
# Event conversion helpers
# ---------------------------------------------------------------------------


def _lane_notes(column: np.ndarray, lane: int) -> tuple[list[int], list[tuple[int, int, int]]]:
    """Extract (taps, holds) from one dense schema-4 lane column."""
    taps: list[int] = []
    holds: list[tuple[int, int, int]] = []
    holding = False
    kind = -1
    start = -1
    last = -1
    for row in np.flatnonzero(column).tolist():
        value = int(column[row])
        if holding and row != last + 1:
            raise ValueError(f"lane {lane}: hold from row {start} has gap at row {last + 1}")
        if value == 1:
            if holding:
                # Source draws a tap on top of a hold's release cell.
                holds.append((start, row, kind))
                holding = False
            taps.append(row)
        elif value in ENDPOINT_KIND:
            new_kind = ENDPOINT_KIND[value]
            if holding:
                holds.append((start, row, kind))
                holding = False
                if new_kind != kind or (
                    row + 1 < len(column) and BODY_KIND.get(int(column[row + 1])) == new_kind
                ):
                    holding, kind, start = True, new_kind, row
            else:
                holding, kind, start = True, new_kind, row
        elif value in BODY_KIND:
            if not holding or BODY_KIND[value] != kind:
                raise ValueError(f"lane {lane}: hold body without matching head at row {row}")
        else:
            raise ValueError(f"lane {lane}: unknown schema-4 code {value} at row {row}")
        last = row
    if holding:
        raise ValueError(f"lane {lane}: unclosed hold from row {start}")
    return taps, holds


def decode_iidx_dense(
    arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Convert dense (bars*192, 17) uint32 schema-4 array to v1 event + BPM arrays."""
    if arr.ndim != 2 or arr.shape[1] != SP_OR_DP_COLUMNS or len(arr) == 0 or len(arr) % ROWS_PER_UNIT:
        raise ValueError(f"Expected (k*{ROWS_PER_UNIT}, {SP_OR_DP_COLUMNS}) array, got {arr.shape}")
    bpm_x100 = arr[:, RAW_DP_LANES]
    if (bpm_x100 == 0).any():
        raise ValueError("Dense BPM column contains zero")

    lane_data = [_lane_notes(arr[:, col], col) for col in range(RAW_DP_LANES)]
    active_rows = sorted(
        {
            r
            for taps, holds in lane_data
            for r in taps + [endpoint for s, e, _ in holds for endpoint in (s, e)]
        }
    )
    row_times = np.concatenate([[0.0], np.cumsum(125_000.0 / bpm_x100.astype(np.float64))])
    total_ms = float(row_times[-1])

    bpm_change_rows = np.concatenate([[0], np.flatnonzero(np.diff(bpm_x100)) + 1])
    bpm_beats = (bpm_change_rows / ROWS_PER_BEAT).astype(np.float64)
    bpm_values = (bpm_x100[bpm_change_rows].astype(np.float64)) / 100.0

    if not active_rows:
        return (
            np.zeros((0, RAW_DP_LANES), dtype=np.uint8),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            bpm_beats,
            bpm_values,
            total_ms,
        )

    rows_arr = np.array(active_rows, dtype=np.int64)
    lanes = np.zeros((len(rows_arr), RAW_DP_LANES), dtype=np.uint8)
    for col, (taps, holds) in enumerate(lane_data):
        if taps:
            lanes[np.searchsorted(rows_arr, taps), col] |= TAP
        for start, end, kind in holds:
            kind_bits = np.uint8(kind << HOLD_KIND_SHIFT)
            i, j = int(np.searchsorted(rows_arr, start)), int(np.searchsorted(rows_arr, end))
            # Head owns kind bits when a release shares a cell with a new start.
            lanes[i, col] = (lanes[i, col] & ~np.uint8(0x30)) | HOLD_START | kind_bits
            lanes[j, col] |= HOLD_END
            if not (lanes[j, col] & HOLD_START):
                lanes[j, col] = (lanes[j, col] & ~np.uint8(0x30)) | kind_bits
            if j > i + 1:
                lanes[i + 1 : j, col] |= HOLD_ACTIVE | kind_bits

    times_ms = row_times[rows_arr].astype(np.float64)
    beats = (rows_arr / ROWS_PER_BEAT).astype(np.float64)
    return lanes, times_ms, beats, bpm_beats, bpm_values, total_ms


def _integrate_bpm_ms(bpm_beats: np.ndarray, bpm_values: np.ndarray, target_beat: float) -> float:
    if target_beat <= 0.0:
        return 0.0
    total = 0.0
    prev = 0.0
    cur_bpm = float(bpm_values[0])
    for seg_beat, seg_bpm in zip(bpm_beats.tolist(), bpm_values.tolist()):
        if seg_beat >= target_beat:
            break
        if seg_beat > prev:
            total += (seg_beat - prev) * 60_000.0 / cur_bpm
            prev = seg_beat
        cur_bpm = float(seg_bpm)
    total += (target_beat - prev) * 60_000.0 / cur_bpm
    return total


def decode_bms_events_json(
    doc: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Convert a strict BMS .events.json document to v1 event + BPM arrays."""
    meta = doc["metadata"]
    if doc.get("stops") or doc.get("mines") or meta.get("has_random"):
        raise ValueError("Unsupported stops/mines/random in strict BMS corpus")

    grouped: dict[tuple[float, float], np.ndarray] = {}
    for note in doc["notes"]:
        beat = float(Fraction(note["beat_fraction"])) if "beat_fraction" in note else float(note["beat"])
        time_ms = float(note["time_ms"])
        key = (time_ms, beat)
        row = grouped.setdefault(key, np.zeros(RAW_DP_LANES, dtype=np.uint8))
        note_type = note["note_type"]
        if note_type == "tap":
            flag = TAP
        elif note_type == "charge_start":
            flag = HOLD_START
        elif note_type == "charge_end":
            flag = HOLD_END
        else:
            raise ValueError(f"Unsupported BMS note_type: {note_type!r}")
        row[int(note["lane"])] |= flag

    if grouped:
        ordered = sorted(grouped)
        times_ms = np.array([k[0] for k in ordered], dtype=np.float64)
        beats = np.array([k[1] for k in ordered], dtype=np.float64)
        lanes = np.stack([grouped[k] for k in ordered])
        active = np.zeros(RAW_DP_LANES, dtype=bool)
        for row in lanes:
            row[active & ((row & (HOLD_START | HOLD_END)) == 0)] |= HOLD_ACTIVE
            active[(row & HOLD_END) != 0] = False
            active[(row & HOLD_START) != 0] = True
        if active.any():
            raise ValueError("Unclosed BMS hold")
        if (np.diff(times_ms) < 0).any() or (np.diff(beats) < 0).any():
            raise ValueError("Nonmonotonic BMS events")
    else:
        lanes = np.zeros((0, RAW_DP_LANES), dtype=np.uint8)
        times_ms = np.zeros((0,), dtype=np.float64)
        beats = np.zeros((0,), dtype=np.float64)

    bpm_map: dict[float, float] = {}
    for entry in doc.get("bpm_changes", []):
        b = float(Fraction(entry["beat_fraction"])) if "beat_fraction" in entry else float(entry["beat"])
        bpm_val = float(entry["bpm"])
        if bpm_val <= 0 or not np.isfinite(bpm_val):
            raise ValueError(f"Invalid BMS BPM: {bpm_val!r}")
        bpm_map[b] = bpm_val
    if not bpm_map:
        base_bpm = float(meta.get("bpm") or 120.0)
        bpm_map[0.0] = base_bpm
    bpm_pairs = sorted(bpm_map.items())
    bpm_beats = np.array([p[0] for p in bpm_pairs], dtype=np.float64)
    bpm_values = np.array([p[1] for p in bpm_pairs], dtype=np.float64)

    total_beats = float(meta.get("total_beats") or 0.0)
    total_ms = _integrate_bpm_ms(bpm_beats, bpm_values, total_beats)
    if len(times_ms):
        total_ms = max(total_ms, float(times_ms[-1]))
    return lanes, times_ms, beats, bpm_beats, bpm_values, total_ms


# ---------------------------------------------------------------------------
# Metadata normalization & song-grouped split preservation
# ---------------------------------------------------------------------------


def normalize_diftype(raw: str) -> str:
    match = DIFTYPE_RE.search(str(raw))
    return match.group(1).strip().upper() if match else str(raw).strip().upper()


def title_key(title: str) -> str:
    """Same conservative song-grouping key used by v14_data.py."""
    s = unicodedata.normalize("NFKC", str(title)).casefold()
    s = re.sub(r"\[[^\]]*\]|【[^】]*】", "", s)
    s = re.sub(r"\([^)]*(?:dp|14|another|hyper|normal|insane|easy|hard)[^)]*\)", "", s)
    return re.sub(r"[^\w]", "", s)


def _normalize_match_method(raw: str, title: str, matched_title: str) -> str:
    method = str(raw).strip()
    if method in ("", "unmatched"):
        return "unmatched"
    if method == "fuzzy":
        return "fuzzy"
    if method == "exact_normalized":
        return "exact"
    if method in ("exact_or_alias", "exact_title_level_mismatch"):
        if method == "exact_or_alias" and title_key(title) == title_key(matched_title):
            return "exact"
        return "alias"
    return method


def assign_song_groups_and_splits(
    rows: list[dict],
    v14_split_map: dict[str, str],
) -> None:
    """Assign song_group_id and split in place via conservative union-find.

    Any group containing charts present in v14 inherits the most held-out v14
    split (test > val > train). New groups get a deterministic hash split.
    """
    n = len(rows)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    aliases: dict[str, int] = {}
    for i, row in enumerate(rows):
        keys = [f"id:{row['_song_id']}"]
        tk = title_key(row["title"])
        if tk:
            keys.append(f"title:{tk}")
        bms_url = row.get("_bms_song_url", "")
        if isinstance(bms_url, str) and bms_url.startswith(("http://", "https://")):
            keys.append(f"bms_url:{bms_url.strip()}")
        for key in keys:
            if key in aliases:
                parent[find(i)] = find(aliases[key])
            else:
                aliases[key] = i

    members: dict[int, list[int]] = {}
    for i in range(n):
        members.setdefault(find(i), []).append(i)

    for idxs in members.values():
        group_keys = sorted(rows[i]["_v14_key"] for i in idxs)
        group_id = hashlib.sha256("|".join(group_keys).encode("utf-8")).hexdigest()[:20]
        inherited = {
            v14_split_map[rows[i]["_v14_key"]]
            for i in idxs
            if rows[i]["_v14_key"] in v14_split_map
        }
        split = next((s for s in SPLIT_PRIORITY if s in inherited), None)
        if split is None:
            fraction = int(group_id[:8], 16) / 2**32
            split = "test" if fraction < 0.1 else "val" if fraction < 0.2 else "train"
        for i in idxs:
            rows[i]["song_group_id"] = group_id
            rows[i]["split"] = split


def _opt_float(value: object) -> float:
    text = str(value).strip()
    return float("nan") if text == "" else float(text)


def _opt_int(value: object) -> int | None:
    text = str(value).strip()
    if text in ("", "-", "—", "?", "？"):
        return None
    return int(float(text))


def _bool_flag(value: object) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def _blank_row() -> dict:
    row: dict = {col: float("nan") for col in REQUIRED_TABLE_COLUMNS}
    for col in STRING_COLUMNS:
        row[col] = ""
    for col in INT16_COLUMNS + INT64_COLUMNS + ("iidx_max_clear_code",):
        row[col] = None
    for col in ("has_holds", "has_stops", "has_mines", "has_random"):
        row[col] = False
    row["n_events"] = 0
    row["label_match_method"] = "unmatched"
    return row


def _build_iidx_charts(
    iidx_root: Path,
    *,
    ereter_dir: Path | None = None,
) -> tuple[list[dict], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], dict]:
    lm = pd.read_csv(iidx_root / "labeled_manifest.csv", keep_default_na=False)
    zasa = pd.read_csv(iidx_root / "zasa_ratings.csv", keep_default_na=False)
    if not zasa["file_path"].is_unique:
        raise ValueError("zasa_ratings.csv has duplicate file_path entries")
    zasa_by_key = {
        (int(r["level"]), str(r["file_path"])): _opt_float(r["zasa_rating"])
        for r in zasa.to_dict("records")
    }

    resolved_ereter_dir = (ereter_dir if ereter_dir is not None else iidx_root / "ereter_sources").resolve()
    ratings_html_path, stats_paths, _ = _auto_discover(resolved_ereter_dir)
    if ratings_html_path is None:
        raise FileNotFoundError(f"Missing ratings.html/.htm in {resolved_ereter_dir}")
    missing_levels = [lvl for lvl in (10, 11, 12) if lvl not in stats_paths]
    if missing_levels:
        raise FileNotFoundError(
            f"Missing stats HTML/HTM for levels {missing_levels} in {resolved_ereter_dir}"
        )

    ratings_html, ratings_digest = _read_html(ratings_html_path)
    ratings_map = parse_ereter_ratings_html(ratings_html)
    stats_map: dict[str, dict] = {}
    ereter_hashes = {ratings_html_path.name: ratings_digest}
    for level in (10, 11, 12):
        stats_path = stats_paths[level]
        stats_html, stats_digest = _read_html(stats_path)
        ereter_hashes[stats_path.name] = stats_digest
        for url, rec in parse_ereter_stats_html(stats_html, level).items():
            if url in stats_map:
                raise ValueError(f"Duplicate Ereter URL across stats HTML pages: {url}")
            stats_map[url] = rec

    rows: list[dict] = []
    arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for rec in lm.to_dict("records"):
        if rec["status"] != "ok":
            continue
        level = int(rec["level"])
        rel_file = str(rec["file_path"])
        npy_path = iidx_root / f"dp{level}_active" / rel_file
        arr = np.load(npy_path, allow_pickle=False)
        lanes, times_ms, beats, bpm_beats, bpm_values, total_ms = decode_iidx_dense(arr)
        validate_hold_state(lanes, context=rel_file)

        v14_key = Path(rel_file).stem
        textage_url = str(rec["url"])
        song_id = textage_url.split("?", 1)[0]
        ereter_url = str(rec["ereter_url"]).strip()

        row = _blank_row()
        row.update(
            {
                "chart_id": f"iidx:{v14_key}",
                "source": "iidx_dp",
                "source_uri": textage_url,
                "title": str(rec["title"]),
                "diftype": normalize_diftype(str(rec["diftype"])),
                "level": level,
                "bpm_min": float(bpm_values.min()),
                "bpm_max": float(bpm_values.max()),
                "total_ms": total_ms,
                "duration_ms": float(times_ms[-1]) if len(times_ms) else 0.0,
                "n_events": len(times_ms),
                "has_holds": bool((lanes & HOLD_START).any()),
                "label_match_method": _normalize_match_method(
                    str(rec["match_method"]), str(rec["title"]), str(rec["matched_ereter_title"])
                ),
                "label_match_score": _opt_float(rec["match_score"]),
                "ereter_url": ereter_url,
                "zasa_rating": zasa_by_key.get((level, rel_file), float("nan")),
                "_song_id": song_id,
                "_v14_key": v14_key,
                "_bms_song_url": "",
            }
        )
        if ereter_url:
            # Keep Textage chart identity (title, diftype, level) authoritative.
            identity_keys = {"ereter_url", "ereter_id", "title", "diftype", "level"}
            if ereter_url in stats_map:
                row.update({k: v for k, v in stats_map[ereter_url].items() if k not in identity_keys})
            if ereter_url in ratings_map:
                row.update({k: v for k, v in ratings_map[ereter_url].items() if k not in identity_keys})
        rows.append(row)
        arrays.append((lanes, times_ms, beats, bpm_beats, bpm_values))

    meta = {
        "iidx_charts": len(rows),
        "ereter_html_sha256": ereter_hashes,
        "labeled_manifest_sha256": sha256_file(iidx_root / "labeled_manifest.csv"),
        "zasa_ratings_sha256": sha256_file(iidx_root / "zasa_ratings.csv"),
    }
    return rows, arrays, meta


def _build_bms_charts(
    bms_root: Path,
    *,
    dpbms_path: Path | None = None,
) -> tuple[list[dict], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], dict]:
    dpbms_map: dict[str, dict] = {}
    dpbms_hashes: dict[str, str] = {}
    if dpbms_path is not None:
        dpbms_html, dpbms_digest = _read_html(dpbms_path)
        dpbms_hashes[dpbms_path.name] = dpbms_digest
        for rec in parse_ereter_dpbms_html(dpbms_html):
            url = rec["ereter_url"]
            if url in dpbms_map:
                raise ValueError(f"Duplicate DPBMS URL in {dpbms_path.name}: {url}")
            dpbms_map[url] = rec

    manifest_path = bms_root / "ereter_labeled_manifest.csv"
    bm = pd.read_csv(manifest_path, keep_default_na=False)
    rows: list[dict] = []
    arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    excluded = 0
    for rec in bm.to_dict("records"):
        if rec["status"] != "ok":
            continue
        has_stops = _bool_flag(rec["has_stops"])
        num_mines = int(rec["num_mines"] or 0)
        has_random = _bool_flag(rec["has_random"])
        if has_stops or num_mines > 0 or has_random:
            excluded += 1
            continue
        events_path = bms_root / str(rec["events_path"])
        doc = json.loads(events_path.read_text(encoding="utf-8"))
        lanes, times_ms, beats, bpm_beats, bpm_values, total_ms = decode_bms_events_json(doc)
        chart_id = str(rec["chart_id"])
        validate_hold_state(lanes, context=chart_id)

        ereter_url = str(rec["ereter_url"]).strip()
        row = _blank_row()
        row.update(
            {
                "chart_id": f"bms:{chart_id}",
                "source": "bms_delta",
                "source_uri": str(rec["url"]),
                "title": str(rec["title"]),
                "diftype": "",
                "delta_level": _opt_int(rec["delta_level"]),
                "bpm_min": float(bpm_values.min()),
                "bpm_max": float(bpm_values.max()),
                "total_ms": total_ms,
                "duration_ms": float(times_ms[-1]) if len(times_ms) else 0.0,
                "n_events": len(times_ms),
                "has_holds": bool((lanes & HOLD_START).any()),
                "has_stops": False,
                "has_mines": False,
                "has_random": False,
                "gauge_total": _opt_float(rec["gauge_total"]),
                "bms_rating_ec": _opt_float(rec["ereter_rating_ec"]),
                "bms_rating_hc": _opt_float(rec["ereter_rating_hc"]),
                "bms_count_ec": _opt_int(rec["ereter_count_ec"]),
                "bms_count_hc": _opt_int(rec["ereter_count_hc"]),
                "bms_rate_ec_pct": _opt_float(rec["ereter_rate_ec_pct"]),
                "bms_rate_hc_pct": _opt_float(rec["ereter_rate_hc_pct"]),
                "label_match_method": _normalize_match_method(
                    str(rec["ereter_match_method"]),
                    str(rec["title"]),
                    str(rec["matched_ereter_title"]),
                ),
                "label_match_score": _opt_float(rec["ereter_match_score"]),
                "ereter_url": ereter_url,
                "_song_id": chart_id,
                "_v14_key": f"bms:{chart_id}",
                "_bms_song_url": str(rec["table_song_url"]),
            }
        )
        if ereter_url in dpbms_map:
            override = dpbms_map[ereter_url]
            for col in (
                "bms_rating_ec",
                "bms_rating_hc",
                "bms_count_ec",
                "bms_count_hc",
                "bms_rate_ec_pct",
                "bms_rate_hc_pct",
            ):
                val = override[col]
                if val is not None and not (isinstance(val, float) and math.isnan(val)):
                    row[col] = val
        rows.append(row)
        arrays.append((lanes, times_ms, beats, bpm_beats, bpm_values))

    meta: dict = {
        "bms_charts": len(rows),
        "bms_excluded_non_strict": excluded,
        "bms_manifest_sha256": sha256_file(manifest_path),
    }
    if dpbms_hashes:
        meta["dpbms_html_sha256"] = dpbms_hashes
    return rows, arrays, meta


def _build_dataframe(rows: list[dict]) -> pd.DataFrame:
    cleaned = [{col: r[col] for col in REQUIRED_TABLE_COLUMNS} for r in rows]
    df = pd.DataFrame(cleaned, columns=list(REQUIRED_TABLE_COLUMNS))
    for col in STRING_COLUMNS:
        df[col] = df[col].astype("string").fillna("")
    for col in INT16_COLUMNS:
        df[col] = pd.array(df[col], dtype="Int16")
    for col in INT64_COLUMNS:
        df[col] = pd.array(df[col], dtype="Int64")
    df["iidx_max_clear_code"] = pd.array(df["iidx_max_clear_code"], dtype="Int8")
    for col in FLOAT32_COLUMNS:
        df[col] = df[col].astype(np.float32)
    for col in FLOAT64_COLUMNS:
        df[col] = df[col].astype(np.float64)
    df["n_events"] = df["n_events"].astype(np.int32)
    for col in ("has_holds", "has_stops", "has_mines", "has_random"):
        df[col] = df[col].astype(bool)
    return df


def build_corpus(
    iidx_root: Path,
    bms_root: Path,
    out_dir: Path,
    *,
    v14_splits_path: Path | None = None,
    ereter_dir: Path | None = None,
) -> dict:
    """Build and verify a schema_version=1 corpus atomically at out_dir."""
    out_dir = out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    resolved_iidx_root = iidx_root.resolve()
    resolved_ereter_dir = (
        ereter_dir.resolve() if ereter_dir is not None else (resolved_iidx_root / "ereter_sources")
    )
    dpbms_path = _auto_discover(resolved_ereter_dir)[2]

    iidx_rows, iidx_arrays, iidx_meta = _build_iidx_charts(
        resolved_iidx_root, ereter_dir=resolved_ereter_dir
    )
    bms_rows, bms_arrays, bms_meta = _build_bms_charts(
        bms_root.resolve(), dpbms_path=dpbms_path
    )
    rows = iidx_rows + bms_rows
    arrays = iidx_arrays + bms_arrays

    v14_split_map: dict[str, str] = {}
    if v14_splits_path is not None:
        v14_df = pd.read_parquet(v14_splits_path, columns=["key", "v14_split"])
        v14_split_map = dict(zip(v14_df["key"].astype(str), v14_df["v14_split"].astype(str)))

    assign_song_groups_and_splits(rows, v14_split_map)

    if v14_split_map:
        mismatches = [
            r["chart_id"]
            for r in rows
            if r["_v14_key"] in v14_split_map and r["split"] != v14_split_map[r["_v14_key"]]
        ]
        if mismatches:
            raise ValueError(f"Split drift against v14 for {len(mismatches)} charts")

    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    bpm_offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(a[0]) for a in arrays])
    bpm_offsets[1:] = np.cumsum([len(a[3]) for a in arrays])

    df = _build_dataframe(rows)
    counts_by_source_split = {
        f"{src}:{spl}": int(((df["source"] == src) & (df["split"] == spl)).sum())
        for src in ("iidx_dp", "bms_delta")
        for spl in ("train", "val", "test")
    }
    info = {
        "schema_version": SCHEMA_VERSION,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "charts": len(df),
        "counts": counts_by_source_split,
        "split_policy": {
            "grouping": "union of song_id, normalized title (v14 rule), and BMS table_song_url",
            "v14_splits_preserved": bool(v14_split_map),
            "v14_splits_sha256": sha256_file(v14_splits_path) if v14_splits_path else None,
            "new_group_rule": "sha256(song_group_id)[:8] / 2**32: <0.1 test, <0.2 val, else train",
        },
        "sources": {**iidx_meta, **bms_meta},
        "known_limits": [
            "Textage timestamps are quantized to 1/48 beat.",
            "Hell BSS is conflated into regular BSS in Textage captures.",
            "Non-MSS hold tails use the +2 nbar visual-offset approximation.",
            "Stops, scroll gimmicks, mines, and random branches are excluded/absent.",
            "Zasa DP12 duplicates Ereter rating_stat (not independent evidence).",
        ],
    }

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir.with_name(f".{out_dir.name}.tmp-{os.getpid()}")
    tmp_dir.mkdir(parents=True)
    try:
        df.to_parquet(tmp_dir / "charts.parquet", index=False)
        np.savez_compressed(
            tmp_dir / "events.npz",
            offsets=offsets,
            lanes=np.concatenate([a[0] for a in arrays], axis=0)
            if arrays
            else np.zeros((0, RAW_DP_LANES), dtype=np.uint8),
            times_ms=np.concatenate([a[1] for a in arrays])
            if arrays
            else np.zeros((0,), dtype=np.float64),
            beats=np.concatenate([a[2] for a in arrays])
            if arrays
            else np.zeros((0,), dtype=np.float64),
            bpm_offsets=bpm_offsets,
            bpm_beats=np.concatenate([a[3] for a in arrays]),
            bpm_values=np.concatenate([a[4] for a in arrays]),
        )
        (tmp_dir / "dataset_info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        manifest_lines = [
            f"{sha256_file(tmp_dir / name)}  {name}\n"
            for name in sorted(p.name for p in tmp_dir.iterdir() if p.is_file())
        ]
        (tmp_dir / "MANIFEST.sha256").write_text("".join(manifest_lines), encoding="utf-8")

        # Validate the built corpus via the public loader before publishing.
        corpus = Corpus.open(tmp_dir, allow_test=False)
        info["fingerprint"] = corpus.fingerprint
        tmp_dir.rename(out_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iidx-data", type=Path, required=True)
    parser.add_argument("--bms-data", type=Path, required=True)
    parser.add_argument("--v14-splits", type=Path, default=None)
    parser.add_argument(
        "--ereter-dir",
        type=Path,
        default=None,
        help="Optional directory with saved Ereter HTML/HTM pages overriding <iidx-data>/ereter_sources.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    info = build_corpus(
        args.iidx_data,
        args.bms_data,
        args.out,
        v14_splits_path=args.v14_splits,
        ereter_dir=args.ereter_dir,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
