"""Local interactive 4-axis DP12 search server & physical-ms SVG gallery viewer.

Supports switching between the variable-length segmented index
(`runs/dp12_seg_search_index_run9/`) and the fixed 4-bar index
(`runs/dp12_search_index_run9/`) while keeping `test` strictly sealed.
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import json
import math
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from iidx_dp.corpus import (
    HOLD_END,
    HOLD_KIND_MASK,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
    Corpus,
    time_at_beat,
)
from iidx_dp.render_chart import (
    _HOLD_BODY_FILL,
    _NOTE_FILL,
    _active_holds_at_start,
    _format_bpm,
    _lane_kind,
    _lane_x_and_width,
)

AXES_4: tuple[str, ...] = ("hand_pattern", "dp_coord", "dp_hold", "dp_sync")
DEFAULT_4AXIS_WEIGHTS: dict[str, float] = {
    "hand_pattern": 0.40,
    "dp_coord": 0.35,
    "dp_hold": 0.125,
    "dp_sync": 0.125,
}


def render_passage_ms_svg(
    ev: ChartEvents,
    start_ms: float,
    end_ms: float,
    *,
    start_beat: float | None = None,
    end_beat: float | None = None,
    mirror: bool = False,
    px_per_sec: float = 72.0,
) -> str:
    """Render `[start_ms, end_ms)` on a physical-time (ms) vertical axis (`px_per_sec`)."""
    if end_ms <= start_ms:
        raise ValueError("end_ms must be > start_ms")

    dur_ms = end_ms - start_ms
    dur_sec = dur_ms / 1000.0
    pad_top = 30.0
    pad_bottom = 22.0
    pad_x = 28.0
    body_h = max(96.0, dur_sec * px_per_sec)
    total_h = pad_top + body_h + pad_bottom
    last_x, last_w = _lane_x_and_width(15, pad_x=pad_x)
    right_edge = last_x + last_w
    total_w = right_edge + 24.0

    def ms_to_y(t_ms: float) -> float:
        frac = (t_ms - start_ms) / dur_ms
        return pad_top + body_h * (1.0 - frac)

    # Determine active BPM(s) and bar grid lines inside [start_ms, end_ms).
    if start_beat is None or end_beat is None:
        if len(ev):
            lo_b = int(np.searchsorted(ev.times_ms, start_ms, side="left"))
            hi_b = int(np.searchsorted(ev.times_ms, end_ms, side="right")) - 1
            start_beat = float(ev.beats[min(lo_b, len(ev) - 1)]) if lo_b < len(ev) else float(ev.beats[-1])
            end_idx = min(max(lo_b, hi_b), len(ev) - 1) if hi_b >= 0 else -1
            end_beat = float(ev.beats[end_idx]) if end_idx >= 0 else start_beat + 4.0
        else:
            start_beat = 0.0
            end_beat = 4.0
        if end_beat <= start_beat:
            end_beat = start_beat + 4.0

    bpm_in_win: list[tuple[float, float]] = []
    cur_bpm = float(ev.bpm_values[0])
    for sb, sv in zip(ev.bpm_beats.tolist(), ev.bpm_values.tolist()):
        t_b = time_at_beat(ev, float(sb))
        if t_b <= start_ms + 1e-6:
            cur_bpm = float(sv)
        elif t_b < end_ms - 1e-6:
            bpm_in_win.append((t_b, float(sv)))
    bpm_seq = [cur_bpm]
    for _, sv in bpm_in_win:
        if sv != bpm_seq[-1]:
            bpm_seq.append(sv)
    bpm_lbl = "BPM " + "→".join(_format_bpm(v) for v in bpm_seq)
    header = f"{bpm_lbl} | {dur_sec:.2f}s" + (" | MIRROR" if mirror else "")

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w:.0f}" height="{total_h:.0f}" '
        f'viewBox="0 0 {total_w:.0f} {total_h:.0f}" style="background:#0f172a;border-radius:6px;'
        f'font-family:monospace">',
        f'<text x="8" y="18" fill="#e2e8f0" font-size="10.5" font-weight="bold">{html.escape(header)}</text>',
    ]

    for col in range(RAW_DP_LANES):
        lx, lw = _lane_x_and_width(col, pad_x=pad_x)
        bg = "#1e1b2e" if col in (0, 15) else ("#1e293b" if _lane_kind(col) == "white" else "#162032")
        parts.append(
            f'<rect x="{lx:.1f}" y="{pad_top:.1f}" width="{lw:.1f}" height="{body_h:.1f}" '
            f'fill="{bg}" stroke="#334155" stroke-width="0.5"/>'
        )
        lbl = "S" if col in (0, 15) else str(col if col <= 7 else col - 7)
        parts.append(
            f'<text x="{lx + lw / 2:.1f}" y="{total_h - 6:.1f}" fill="#94a3b8" '
            f'font-size="8.5" text-anchor="middle">{lbl}</text>'
        )

    p1_left, _ = _lane_x_and_width(0, pad_x=pad_x)
    first_b = int(np.floor(start_beat))
    last_b = int(np.ceil(end_beat))
    for b in range(first_b, last_b + 1):
        t_b = time_at_beat(ev, float(b))
        if t_b < start_ms - 1.0 or t_b > end_ms + 1.0:
            continue
        y = ms_to_y(min(max(t_b, start_ms), end_ms))
        is_bar = (b % 4) == 0
        stroke = "#94a3b8" if is_bar else "#334155"
        sw = "1.3" if is_bar else "0.6"
        parts.append(f'<line x1="{p1_left:.1f}" y1="{y:.1f}" x2="{right_edge:.1f}" y2="{y:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        if is_bar:
            parts.append(f'<text x="4" y="{y + 3:.1f}" fill="#94a3b8" font-size="8.5">{b // 4}</text>')

    # 1-second physical time ticks on the right.
    for sec in range(0, int(dur_sec) + 1):
        y = ms_to_y(start_ms + sec * 1000.0)
        parts.append(f'<line x1="{right_edge:.1f}" y1="{y:.1f}" x2="{right_edge + 3.5:.1f}" y2="{y:.1f}" stroke="#64748b" stroke-width="0.9"/>')
        parts.append(f'<text x="{right_edge + 5:.1f}" y="{y + 3:.1f}" fill="#64748b" font-size="8">{sec}s</text>')

    for t_b, sv in bpm_in_win:
        y = ms_to_y(t_b)
        parts.append(
            f'<line x1="{p1_left:.1f}" y1="{y:.1f}" x2="{right_edge:.1f}" y2="{y:.1f}" '
            f'stroke="#22c55e" stroke-width="1.2" stroke-dasharray="3,2"/>'
        )
        parts.append(
            f'<text x="{right_edge - 2:.1f}" y="{y - 2:.1f}" fill="#4ade80" font-size="8" '
            f'text-anchor="end">{_format_bpm(sv)}</text>'
        )

    lo = int(np.searchsorted(ev.times_ms, start_ms, side="left")) if len(ev) else 0
    hi = int(np.searchsorted(ev.times_ms, end_ms, side="left")) if len(ev) else 0
    init_holds = _active_holds_at_start(ev, start_ms)
    note_h = 4.0

    for raw_col in range(RAW_DP_LANES):
        draw_col = (15 - raw_col) if mirror else raw_col
        lx, lw = _lane_x_and_width(draw_col, pad_x=pad_x)
        holding, open_kind = init_holds[raw_col]
        open_ms = start_ms

        rows = (
            np.flatnonzero(ev.lanes[lo:hi, raw_col] & (TAP | HOLD_START | HOLD_END)) + lo
            if hi > lo
            else np.empty(0, dtype=np.int64)
        )
        for r in rows.tolist():
            val = int(ev.lanes[r, raw_col])
            t = float(ev.times_ms[r])
            y = ms_to_y(t)

            if (val & int(HOLD_END)) and holding:
                y0 = ms_to_y(open_ms)
                top_y = min(y, y0)
                h = max(2.0, abs(y0 - y))
                fill = _HOLD_BODY_FILL[open_kind]
                parts.append(
                    f'<rect x="{lx + 2.5:.1f}" y="{top_y:.1f}" width="{lw - 5.0:.1f}" height="{h:.1f}" '
                    f'fill="{fill}" fill-opacity="0.65"/>'
                )
                parts.append(
                    f'<rect x="{lx + 1.0:.1f}" y="{y - note_h / 2:.1f}" width="{lw - 2.0:.1f}" '
                    f'height="{note_h:.1f}" fill="{fill}" stroke="#0f172a" stroke-width="0.5"/>'
                )
                holding = False

            if val & int(HOLD_START):
                open_kind = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT
                open_ms = t
                holding = True
                fill = _HOLD_BODY_FILL[open_kind]
                parts.append(
                    f'<rect x="{lx + 1.0:.1f}" y="{y - note_h / 2:.1f}" width="{lw - 2.0:.1f}" '
                    f'height="{note_h:.1f}" fill="{fill}" stroke="#ffffff" stroke-width="0.5"/>'
                )

            if val & int(TAP):
                fill = _NOTE_FILL[_lane_kind(draw_col)]
                parts.append(
                    f'<rect x="{lx + 1.0:.1f}" y="{y - note_h / 2:.1f}" width="{lw - 2.0:.1f}" '
                    f'height="{note_h:.1f}" fill="{fill}" stroke="#0f172a" stroke-width="0.5"/>'
                )

            if (val & int(HOLD_END)) and (val & int(HOLD_START)):
                parts.append(
                    f'<line x1="{lx:.1f}" y1="{y:.1f}" x2="{lx + lw:.1f}" y2="{y:.1f}" '
                    f'stroke="#22d3ee" stroke-width="2.0"/>'
                )

        if holding:
            y0 = ms_to_y(open_ms)
            y1 = ms_to_y(end_ms)
            top_y = min(y0, y1)
            h = max(2.0, abs(y0 - y1))
            fill = _HOLD_BODY_FILL[open_kind]
            parts.append(
                f'<rect x="{lx + 2.5:.1f}" y="{top_y:.1f}" width="{lw - 5.0:.1f}" height="{h:.1f}" '
                f'fill="{fill}" fill-opacity="0.65"/>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


class SearchIndex:
    """In-memory 4-axis search index loaded from `(index.npz, meta.json)`."""

    def __init__(self, name: str, label: str, root: Path, corpus_fingerprint: str | None = None) -> None:
        self.name = name
        self.label = label
        self.root = root
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        if meta.get("test_sealed") is not True:
            raise ValueError(f"Index {root} is not marked test_sealed=True")
        if corpus_fingerprint is not None and meta.get("corpus_fingerprint") != corpus_fingerprint:
            raise ValueError(f"Index {root} fingerprint does not match corpus")
        self.meta = meta
        self.records: list[dict[str, Any]] = meta["records"]
        if any(r.get("split") not in ("train", "val") for r in self.records):
            raise ValueError(f"Index {root} contains non-train/val or sealed test records")

        with np.load(root / "index.npz", allow_pickle=False) as z:
            self.axes: dict[str, np.ndarray] = {
                k: np.asarray(z[k], dtype=np.float32) for k in AXES_4
            }
        n = len(self.records)
        for k, arr in self.axes.items():
            if arr.shape[0] != n:
                raise ValueError(f"Axis {k} row count {arr.shape[0]} != {n}")

        self.splits = np.array([r["split"] for r in self.records])
        self.song_groups = np.array([r["song_group_id"] for r in self.records])
        self.log_bpm = np.array([float(r["log_bpm"]) for r in self.records], dtype=np.float64)
        self.n_events = np.array([int(r["n_events"]) for r in self.records], dtype=np.int32)
        self.has_hold = np.array([bool(r["has_hold"]) for r in self.records], dtype=bool)
        self.chart_idx_arr = np.array([int(r["chart_idx"]) for r in self.records], dtype=np.int64)

        # Build chart directory for fast chart picker & segment timelines.
        charts: dict[int, dict[str, Any]] = {}
        self.by_chart: dict[int, list[int]] = {}
        for pos, r in enumerate(self.records):
            cid = int(r["chart_idx"])
            self.by_chart.setdefault(cid, []).append(pos)
            if cid not in charts:
                charts[cid] = {
                    "chart_idx": cid,
                    "chart_id": r["chart_id"],
                    "title": r["title"],
                    "diftype": r["diftype"],
                    "level": r["level"],
                    "split": r["split"],
                    "bpm": r["bpm"],
                    "n_passages": 0,
                    "has_hold": False,
                }
            charts[cid]["n_passages"] += 1
            if r["has_hold"]:
                charts[cid]["has_hold"] = True
        self.charts = sorted(charts.values(), key=lambda c: (c["title"].lower(), c["diftype"]))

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
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if not (0 <= query_id < len(self.records)):
            raise IndexError(f"query_id {query_id} out of range")
        w = DEFAULT_4AXIS_WEIGHTS if weights is None else weights
        # Renormalize weights over axes where the query vector is non-zero (handles hold-only queries).
        active_w: dict[str, float] = {}
        for a in AXES_4:
            wa = max(0.0, float(w.get(a, 0.0)))
            if wa > 0 and float(np.linalg.norm(self.axes[a][query_id])) > 1e-6:
                active_w[a] = wa
        total_w = sum(active_w.values())
        if total_w <= 0:
            active_w = {a: float(DEFAULT_4AXIS_WEIGHTS[a]) for a in AXES_4}
            total_w = sum(active_w.values())

        per_axis = {a: (self.axes[a] @ self.axes[a][query_id]) for a in AXES_4}
        scores = np.zeros(len(self.records), dtype=np.float32)
        for a, wa in active_w.items():
            scores += (wa / total_w) * per_axis[a]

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

        top_n = min(max(1, int(k)), len(valid_ids))
        sub_scores = scores[valid_ids]
        part = np.argpartition(-sub_scores, top_n - 1)[:top_n]
        ordered = valid_ids[part[np.argsort(-sub_scores[part])]]

        hits: list[dict[str, Any]] = []
        for rank, idx in enumerate(ordered.tolist(), start=1):
            rec = dict(self.records[idx])
            rec["rank"] = rank
            rec["score"] = round(float(scores[idx]), 4)
            rec["score_1h"] = round(float(per_axis["hand_pattern"][idx]), 3)
            rec["score_2h"] = round(float(per_axis["dp_coord"][idx]), 3)
            rec["score_hold"] = round(float(per_axis["dp_hold"][idx]), 3)
            rec["score_sync"] = round(float(per_axis["dp_sync"][idx]), 3)
            hits.append(rec)
        return self.records[query_id], hits


_UI_HTML = """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>IIDX DP12 Segmented 4-Axis Search Viewer</title>
  <style>
    :root { --bg:#020617; --panel:#0f172a; --card:#0b1324; --border:#25344f; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,sans-serif; }
    .wrap { max-width:1840px; margin:0 auto; padding:14px 18px 36px; display:flex; flex-direction:column; gap:12px; }
    .bar { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:11px 14px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }
    .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
    .btn { background:#1e293b; color:var(--text); border:1px solid var(--border); border-radius:7px; padding:6px 10px; font-size:12px; font-weight:600; cursor:pointer; }
    .btn:hover { background:#27364f; }
    .btn.active { background:#1d4ed8; border-color:#60a5fa; color:#fff; }
    .btn.mirror-on { background:#78350f; border-color:#f59e0b; color:#fef3c7; }
    .badge { padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; background:#1e293b; color:var(--muted); border:1px solid var(--border); }
    .badge.accent { color:var(--accent); border-color:#1d4ed8; background:#0c1f3f; }
    input[type=text], select { background:#020617; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 9px; font-size:12.5px; }
    .sliders { display:flex; flex-wrap:wrap; gap:12px; align-items:center; font-size:12px; }
    .sliders label { display:flex; align-items:center; gap:5px; color:#cbd5e1; }
    .sliders input[type=range] { width:78px; }
    .timeline { display:flex; gap:4px; overflow-x:auto; padding:6px 0 2px; width:100%; }
    .seg-pill { flex:0 0 auto; border:1px solid var(--border); background:#1e293b; color:#e2e8f0; border-radius:6px; padding:4px 8px; font-size:11px; cursor:pointer; text-align:left; min-width:54px; }
    .seg-pill:hover { border-color:var(--accent); }
    .seg-pill.selected { background:#1d4ed8; border-color:#93c5fd; color:#fff; }
    .strip-grid { display:flex; gap:12px; overflow-x:auto; align-items:flex-end; padding-bottom:10px; }
    .card { flex:0 0 auto; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px; display:flex; flex-direction:column; gap:6px; }
    .card.query { border-color:var(--accent); background:#0c192f; }
    .title { font-size:12.5px; font-weight:700; max-width:305px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .meta { font-size:11.5px; color:var(--muted); max-width:305px; }
    .scores { font-size:11px; color:#cbd5e1; background:#111c33; border:1px solid #1e293b; border-radius:6px; padding:4px 7px; font-family:ui-monospace,monospace; }
    .svg-wrap { display:flex; justify-content:center; }
    .legend { display:flex; flex-wrap:wrap; gap:12px; font-size:12px; color:var(--muted); }
    .sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:4px; vertical-align:middle; }
  </style>
</head>
<body>
<div class="wrap">
  <div class="bar">
    <div class="row">
      <strong>Stage 2 Event DP12 — Interactive 4-Axis Search</strong>
      <span class="badge accent">ms axis · 72 px/s (bottom-aligned)</span>
      <span class="badge" id="idx-stats">loading...</span>
    </div>
    <div class="row" id="index-tabs"></div>
  </div>

  <div class="bar">
    <div class="row" style="width:100%">
      <input type="text" id="chart-filter" placeholder="곡 검색 (예: Almagest, AIR RAID, Bad Maniacs...)" style="width:270px">
      <select id="chart-select" style="min-width:320px;max-width:460px"></select>
      <button class="btn" id="btn-rand-val">Random val Query</button>
      <span class="meta" id="chart-info" style="max-width:none"></span>
    </div>
    <div class="timeline" id="seg-timeline"></div>
  </div>

  <div class="bar">
    <div class="sliders">
      <label>1H <input type="range" id="w-pat" min="0" max="1" step="0.05" value="0.40"><span id="v-pat">0.40</span></label>
      <label>2H <input type="range" id="w-coord" min="0" max="1" step="0.05" value="0.35"><span id="v-coord">0.35</span></label>
      <label>Hold <input type="range" id="w-hold" min="0" max="1" step="0.05" value="0.125"><span id="v-hold">0.13</span></label>
      <label>Sync <input type="range" id="w-sync" min="0" max="1" step="0.05" value="0.125"><span id="v-sync">0.13</span></label>
    </div>
    <div class="row">
      <select id="f-bpm">
        <option value="0">BPM: All</option>
        <option value="0.10" selected>BPM: ±10%</option>
        <option value="0.20">BPM: ±20%</option>
        <option value="0.30">BPM: ±30%</option>
      </select>
      <select id="f-split">
        <option value="all" selected>Split: train+val</option>
        <option value="val">Split: val only</option>
        <option value="train">Split: train only</option>
      </select>
      <select id="f-hold">
        <option value="all" selected>Hold: All</option>
        <option value="hold">Hold only</option>
        <option value="no_hold">No hold</option>
      </select>
      <select id="f-minev">
        <option value="0">Min ev: 0 (hold-only)</option>
        <option value="1">Min ev: 1</option>
        <option value="12" selected>Min ev: 12</option>
        <option value="24">Min ev: 24</option>
      </select>
      <select id="f-k">
        <option value="5">Top 5</option>
        <option value="8" selected>Top 8</option>
        <option value="15">Top 15</option>
      </select>
      <label style="font-size:12px;color:#cbd5e1"><input type="checkbox" id="f-diffsong" checked> Exclude same song</label>
    </div>
  </div>

  <div class="strip-grid" id="grid"></div>

  <div class="legend">
    <span><span class="sw" style="background:#f8fafc"></span>White</span>
    <span><span class="sw" style="background:#38bdf8"></span>Blue</span>
    <span><span class="sw" style="background:#ef4444"></span>Scratch</span>
    <span><span class="sw" style="background:#f59e0b"></span>CN</span>
    <span><span class="sw" style="background:#ec4899"></span>HCN</span>
    <span><span class="sw" style="background:#dc2626"></span>BSS</span>
    <span><span class="sw" style="background:#fb7185"></span>MSS</span>
    <span><span class="sw" style="background:#22d3ee"></span>Junction</span>
    <span><span class="sw" style="background:#22c55e"></span>BPM</span>
    <span>카드의 <b>Mirror</b>로 1P↔2P 반전 비교, <b>Query</b>로 연쇄 탐색 가능</span>
  </div>
</div>
<script>
let INFO = null;
let CUR_INDEX = null;
let CUR_CHARTS = [];
let CUR_PASSAGES = [];
let CUR_QUERY_ID = null;

async function api(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

function renderIndexTabs() {
  const el = document.getElementById('index-tabs');
  el.innerHTML = '';
  for (const idx of INFO.indices) {
    const b = document.createElement('button');
    b.className = 'btn' + (idx.name === CUR_INDEX ? ' active' : '');
    b.textContent = `${idx.label} (${idx.n_passages.toLocaleString()})`;
    b.onclick = () => selectIndex(idx.name);
    el.appendChild(b);
  }
}

function renderChartSelect(filterText = '') {
  const sel = document.getElementById('chart-select');
  const q = filterText.trim().toLowerCase();
  const list = q ? CUR_CHARTS.filter(c => c.title.toLowerCase().includes(q) || c.diftype.toLowerCase().includes(q)) : CUR_CHARTS;
  sel.innerHTML = '';
  for (const c of list) {
    const opt = document.createElement('option');
    opt.value = c.chart_idx;
    opt.textContent = `[${c.split}] ${c.title} ${c.diftype} (${c.bpm} BPM · ${c.n_passages} segs)`;
    sel.appendChild(opt);
  }
  return list;
}

async function selectChart(chartIdx, pickPassageId = null) {
  const data = await api(`/api/chart?index=${encodeURIComponent(CUR_INDEX)}&chart_idx=${chartIdx}`);
  CUR_PASSAGES = data.passages;
  const chart = CUR_CHARTS.find(c => c.chart_idx === Number(chartIdx));
  document.getElementById('chart-info').textContent = chart
    ? `${chart.title} ${chart.diftype} · ${CUR_PASSAGES.length} passages` : '';
  const tl = document.getElementById('seg-timeline');
  tl.innerHTML = '';
  for (const p of CUR_PASSAGES) {
    const b = document.createElement('button');
    b.className = 'seg-pill';
    b.dataset.id = p.id;
    const bars = p.n_bars != null ? `${p.n_bars}b` : `${(p.end_bar - p.start_bar).toFixed(0)}b`;
    const reason = p.split_reason ? ` · ${p.split_reason}` : '';
    const hold = p.has_hold ? ' H' : '';
    const top = document.createElement('b');
    top.textContent = `${p.start_bar}–${p.end_bar} (${bars}${hold})`;
    const sub = document.createElement('div');
    sub.style.color = '#94a3b8';
    sub.textContent = `${p.n_events}ev${reason}`;
    b.appendChild(top);
    b.appendChild(sub);
    b.onclick = () => runSearch(p.id);
    tl.appendChild(b);
  }
  const target = pickPassageId != null ? pickPassageId : (CUR_PASSAGES.find(p => p.n_events >= 24) || CUR_PASSAGES[0])?.id;
  if (target != null) await runSearch(target);
}

function makeCard(item, isQuery) {
  const card = document.createElement('div');
  card.className = 'card' + (isQuery ? ' query' : '');
  const bars = item.n_bars != null ? `${item.n_bars}b` : `${(item.end_bar - item.start_bar).toFixed(0)}b`;
  const reason = item.split_reason ? ` · ${item.split_reason}` : '';
  const headerTag = isQuery ? 'QUERY' : `#${item.rank}`;
  const scoreTxt = isQuery
    ? `bars ${item.start_bar}→${item.end_bar} (${bars}) | 1P:${item.n1} 2P:${item.n2}${reason}`
    : `tot=${item.score.toFixed(3)} | 1H=${item.score_1h.toFixed(2)} 2H=${item.score_2h.toFixed(2)} H=${item.score_hold.toFixed(2)} S=${item.score_sync.toFixed(2)}`;

  const hdr = document.createElement('div');
  hdr.className = 'row';
  hdr.style.justifyContent = 'space-between';
  const titleEl = document.createElement('div');
  titleEl.className = 'title';
  titleEl.title = String(item.title);
  titleEl.textContent = `${headerTag} · ${item.title}`;
  const btnRow = document.createElement('div');
  btnRow.className = 'row';
  btnRow.style.gap = '4px';

  const mirBtn = document.createElement('button');
  mirBtn.className = 'btn';
  mirBtn.style.cssText = 'padding:2px 7px;font-size:11px';
  mirBtn.textContent = 'Mirror';
  btnRow.appendChild(mirBtn);

  if (!isQuery) {
    const qBtn = document.createElement('button');
    qBtn.className = 'btn';
    qBtn.style.cssText = 'padding:2px 7px;font-size:11px';
    qBtn.textContent = 'Query';
    qBtn.onclick = async () => {
      document.getElementById('chart-filter').value = '';
      renderChartSelect('');
      document.getElementById('chart-select').value = item.chart_idx;
      await selectChart(item.chart_idx, item.id);
    };
    btnRow.appendChild(qBtn);
  }
  hdr.appendChild(titleEl);
  hdr.appendChild(btnRow);

  const metaEl = document.createElement('div');
  metaEl.className = 'meta';
  metaEl.textContent = `[${item.split}] ${item.diftype} · bars ${item.start_bar}→${item.end_bar} (${bars}) · ${item.bpm} BPM · ${item.n_events}ev${item.has_hold ? ' · HOLD' : ''}`;
  const scoreEl = document.createElement('div');
  scoreEl.className = 'scores';
  scoreEl.textContent = scoreTxt;
  const svgWrap = document.createElement('div');
  svgWrap.className = 'svg-wrap';
  svgWrap.innerHTML = item.svg;

  let mirrored = false;
  mirBtn.onclick = () => {
    mirrored = !mirrored;
    mirBtn.classList.toggle('mirror-on', mirrored);
    svgWrap.innerHTML = mirrored ? item.svg_mirror : item.svg;
  };
  card.appendChild(hdr);
  card.appendChild(metaEl);
  card.appendChild(scoreEl);
  card.appendChild(svgWrap);
  return card;
}

async function runSearch(passageId) {
  CUR_QUERY_ID = passageId;
  for (const el of document.querySelectorAll('.seg-pill')) {
    el.classList.toggle('selected', Number(el.dataset.id) === Number(passageId));
  }
  const params = new URLSearchParams({
    index: CUR_INDEX,
    id: passageId,
    w_pat: document.getElementById('w-pat').value,
    w_coord: document.getElementById('w-coord').value,
    w_hold: document.getElementById('w-hold').value,
    w_sync: document.getElementById('w-sync').value,
    bpm_tol: document.getElementById('f-bpm').value,
    split: document.getElementById('f-split').value,
    hold: document.getElementById('f-hold').value,
    min_events: document.getElementById('f-minev').value,
    k: document.getElementById('f-k').value,
    exclude_same_song: document.getElementById('f-diffsong').checked ? '1' : '0',
  });
  const res = await api('/api/search?' + params.toString());
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  grid.appendChild(makeCard(res.query, true));
  for (const hit of res.hits) grid.appendChild(makeCard(hit, false));
}

async function selectIndex(name) {
  CUR_INDEX = name;
  renderIndexTabs();
  const idx = INFO.indices.find(x => x.name === name);
  CUR_CHARTS = idx.charts;
  document.getElementById('idx-stats').textContent = `${idx.n_charts} DP12 charts · ${idx.n_passages.toLocaleString()} passages · test sealed`;
  document.getElementById('chart-filter').value = '';
  const list = renderChartSelect('');
  const preferred = list.find(c => c.split === 'val' && c.title.includes('AIR RAID')) || list.find(c => c.split === 'val') || list[0];
  if (preferred) {
    document.getElementById('chart-select').value = preferred.chart_idx;
    await selectChart(preferred.chart_idx);
  }
}

async function init() {
  INFO = await api('/api/info');
  document.getElementById('chart-filter').oninput = (e) => {
    const list = renderChartSelect(e.target.value);
    if (list.length) selectChart(list[0].chart_idx);
  };
  document.getElementById('chart-select').onchange = (e) => selectChart(Number(e.target.value));
  document.getElementById('btn-rand-val').onclick = async () => {
    const vals = CUR_CHARTS.filter(c => c.split === 'val');
    const c = vals[Math.floor(Math.random() * vals.length)];
    document.getElementById('chart-filter').value = '';
    renderChartSelect('');
    document.getElementById('chart-select').value = c.chart_idx;
    await selectChart(c.chart_idx);
  };
  for (const [id, vid] of [['w-pat','v-pat'],['w-coord','v-coord'],['w-hold','v-hold'],['w-sync','v-sync']]) {
    document.getElementById(id).oninput = (e) => {
      document.getElementById(vid).textContent = Number(e.target.value).toFixed(2);
      if (CUR_QUERY_ID != null) runSearch(CUR_QUERY_ID);
    };
  }
  for (const id of ['f-bpm','f-split','f-hold','f-minev','f-k','f-diffsong']) {
    document.getElementById(id).onchange = () => { if (CUR_QUERY_ID != null) runSearch(CUR_QUERY_ID); };
  }
  await selectIndex(INFO.indices[0].name);
}
init();
</script>
</body>
</html>
"""


def make_handler(corpus: Corpus, indices: dict[str, SearchIndex]):
    def _attach_svgs(rec: dict[str, Any]) -> dict[str, Any]:
        ev = corpus.events(int(rec["chart_idx"]))
        out = dict(rec)
        out["svg"] = render_passage_ms_svg(
            ev, float(rec["start_ms"]), float(rec["end_ms"]),
            start_beat=float(rec["start_beat"]), end_beat=float(rec["end_beat"]), mirror=False,
        )
        out["svg_mirror"] = render_passage_ms_svg(
            ev, float(rec["start_ms"]), float(rec["end_ms"]),
            start_beat=float(rec["start_beat"]), end_beat=float(rec["end_beat"]), mirror=True,
        )
        return out

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                raw = _UI_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/info":
                payload = {
                    "indices": [
                        {
                            "name": idx.name,
                            "label": idx.label,
                            "n_charts": len(idx.charts),
                            "n_passages": len(idx.records),
                            "charts": idx.charts,
                        }
                        for idx in indices.values()
                    ]
                }
                self._send_json(payload)
                return

            idx_name = qs.get("index", [next(iter(indices))])[0]
            if idx_name not in indices:
                self._send_json({"error": f"unknown index {idx_name!r}"}, HTTPStatus.BAD_REQUEST)
                return
            idx = indices[idx_name]

            if parsed.path == "/api/chart":
                try:
                    cid = int(qs["chart_idx"][0])
                except (KeyError, ValueError):
                    self._send_json({"error": "missing integer chart_idx"}, HTTPStatus.BAD_REQUEST)
                    return
                passages = [idx.records[p] for p in idx.by_chart.get(cid, [])]
                self._send_json({"chart_idx": cid, "passages": passages})
                return

            if parsed.path == "/api/search":
                try:
                    qid = int(qs["id"][0])
                    if not (0 <= qid < len(idx.records)):
                        raise ValueError(f"query id {qid} out of range")
                    weights = {
                        "hand_pattern": float(qs.get("w_pat", ["0.40"])[0]),
                        "dp_coord": float(qs.get("w_coord", ["0.35"])[0]),
                        "dp_hold": float(qs.get("w_hold", ["0.125"])[0]),
                        "dp_sync": float(qs.get("w_sync", ["0.125"])[0]),
                    }
                    bpm_tol = float(qs.get("bpm_tol", ["0.10"])[0])
                    if not all(math.isfinite(v) and v >= 0.0 for v in (*weights.values(), bpm_tol)):
                        raise ValueError("weights and bpm_tol must be finite and non-negative")
                    split_filter = qs.get("split", ["all"])[0]
                    if split_filter not in ("all", "train", "val"):
                        raise ValueError(f"invalid split filter {split_filter!r}")
                    hold_filter = qs.get("hold", ["all"])[0]
                    if hold_filter not in ("all", "hold", "no_hold"):
                        raise ValueError(f"invalid hold filter {hold_filter!r}")
                    min_events = max(0, int(qs.get("min_events", ["12"])[0]))
                    k = min(max(1, int(qs.get("k", ["8"])[0])), 50)
                    exclude_same = qs.get("exclude_same_song", ["1"])[0] != "0"
                except (KeyError, ValueError) as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                q_rec, hits = idx.search(
                    qid,
                    weights=weights,
                    k=k,
                    bpm_tol=bpm_tol,
                    split_filter=split_filter,
                    hold_filter=hold_filter,
                    min_events=min_events,
                    exclude_same_song=exclude_same,
                )
                self._send_json(
                    {
                        "query": _attach_svgs(q_rec),
                        "hits": [_attach_svgs(h) for h in hits],
                    }
                )
                return

            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def build_static_gallery_html(
    corpus: Corpus,
    seg_index: SearchIndex,
    out_path: Path,
    *,
    n_queries: int = 10,
    top_k: int = 5,
    bpm_tol: float = 0.15,
) -> Path:
    """Build a standalone static HTML NN gallery over diverse `val` DP12 segments."""
    recs = seg_index.records
    val_ids = [i for i, r in enumerate(recs) if r["split"] == "val" and r["n_events"] >= 20]
    chosen: list[tuple[str, int]] = []
    used_songs: set[str] = set()

    def _pick(label: str, cond, key_fn) -> None:
        cands = [i for i in val_ids if cond(recs[i]) and recs[i]["song_group_id"] not in used_songs]
        if not cands:
            return
        best = max(cands, key=lambda i: key_fn(recs[i]))
        chosen.append((label, best))
        used_songs.add(recs[best]["song_group_id"])

    _pick("고밀도 양손 난타 (4-8b)", lambda r: not r["has_hold"] and r["n_bars"] >= 4, lambda r: r["events_per_sec"])
    _pick("짧은 발광/필인 (2b)", lambda r: r["n_bars"] <= 2.0 and r["events_per_sec"] >= 10, lambda r: r["events_per_sec"])
    _pick("CN/HCN 홀드 지대", lambda r: r["has_hold"] and r["n_bars"] >= 4, lambda r: r["events_per_sec"])
    _pick("스크래치 구간", lambda r: r["scratch"] >= 0.15, lambda r: r["scratch"])
    _pick("교대/비동기 패턴", lambda r: r["alt"] >= 0.35 and r["n_events"] >= 30, lambda r: r["alt"])
    _pick("동시치기 밀집", lambda r: r["sync"] >= 0.70 and not r["has_hold"], lambda r: r["events_per_sec"])
    _pick("긴 8마디 프레이즈", lambda r: r["n_bars"] >= 7.5, lambda r: r["events_per_sec"])
    _pick("한손 편중 구간", lambda r: r["balance"] <= 0.60 and r["n_events"] >= 30, lambda r: -r["balance"])
    _pick("저속/중속 홀드", lambda r: r["has_hold"] and r["bpm"] <= 155, lambda r: r["n_events"])
    _pick("초고속 구간 (≥190 BPM)", lambda r: r["bpm"] >= 190, lambda r: r["events_per_sec"])
    chosen = chosen[:n_queries]

    examples = []
    for cat, qid in chosen:
        q_rec, hits = seg_index.search(qid, k=top_k, bpm_tol=bpm_tol, min_events=12, exclude_same_song=True)
        q_ev = corpus.events(int(q_rec["chart_idx"]))
        q_entry = dict(q_rec)
        q_entry["svg"] = render_passage_ms_svg(
            q_ev, float(q_rec["start_ms"]), float(q_rec["end_ms"]),
            start_beat=float(q_rec["start_beat"]), end_beat=float(q_rec["end_beat"]), mirror=False,
        )
        q_entry["svg_mirror"] = render_passage_ms_svg(
            q_ev, float(q_rec["start_ms"]), float(q_rec["end_ms"]),
            start_beat=float(q_rec["start_beat"]), end_beat=float(q_rec["end_beat"]), mirror=True,
        )
        nn_entries = []
        for h in hits:
            h_ev = corpus.events(int(h["chart_idx"]))
            h_entry = dict(h)
            h_entry["svg"] = render_passage_ms_svg(
                h_ev, float(h["start_ms"]), float(h["end_ms"]),
                start_beat=float(h["start_beat"]), end_beat=float(h["end_beat"]), mirror=False,
            )
            h_entry["svg_mirror"] = render_passage_ms_svg(
                h_ev, float(h["start_ms"]), float(h["end_ms"]),
                start_beat=float(h["start_beat"]), end_beat=float(h["end_beat"]), mirror=True,
            )
            nn_entries.append(h_entry)
        examples.append({"category": cat, "query": q_entry, "hits": nn_entries})

    data_json = json.dumps({"examples": examples}, ensure_ascii=False).replace("</", "<\\/")
    page = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <title>Stage 2 Segmented DP12 — Variable-Length NN Gallery (val queries)</title>
  <style>
    :root {{ --bg:#020617; --panel:#0f172a; --card:#0b1324; --border:#25344f; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--bg); color:var(--text); font-family:system-ui,sans-serif; }}
    .wrap {{ max-width:1760px; margin:0 auto; padding:16px 20px 40px; display:flex; flex-direction:column; gap:14px; }}
    .bar {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px 16px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }}
    .tabs {{ display:flex; flex-wrap:wrap; gap:6px; }}
    .btn {{ background:#1e293b; color:var(--text); border:1px solid var(--border); border-radius:7px; padding:6px 11px; font-size:12px; font-weight:600; cursor:pointer; }}
    .btn.active {{ background:#1d4ed8; border-color:#60a5fa; color:#fff; }}
    .btn.mirror-on {{ background:#78350f; border-color:#f59e0b; color:#fef3c7; }}
    .grid {{ display:flex; gap:12px; overflow-x:auto; align-items:flex-end; padding-bottom:8px; }}
    .card {{ flex:0 0 auto; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px; display:flex; flex-direction:column; gap:6px; }}
    .card.query {{ border-color:var(--accent); background:#0c192f; }}
    .title {{ font-size:12.5px; font-weight:700; max-width:300px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
    .meta {{ font-size:11.5px; color:var(--muted); }}
    .scores {{ font-size:11px; color:#cbd5e1; background:#111c33; border:1px solid #1e293b; border-radius:6px; padding:4px 7px; font-family:ui-monospace,monospace; }}
  </style>
</head>
<body>
<div class="wrap">
  <div class="bar">
    <strong>Stage 2 Segmented DP12 — Variable-Length Top-{top_k} NN Gallery (val queries → train+val, |Δlog BPM| ≤ {bpm_tol:.2f})</strong>
    <span class="meta">ms axis · 72 px/s (bottom-aligned) · test sealed</span>
  </div>
  <div class="bar"><div class="tabs" id="tabs"></div></div>
  <div class="grid" id="grid"></div>
</div>
<script>
const DATA = {data_json};
let cur = 0;
function makeCard(item, isQuery) {{
  const c = document.createElement('div');
  c.className = 'card' + (isQuery ? ' query' : '');
  const score = isQuery
    ? `bars ${{item.start_bar}}→${{item.end_bar}} (${{item.n_bars}}b) · ${{item.split_reason}}`
    : `tot=${{item.score.toFixed(3)}} | 1H=${{item.score_1h.toFixed(2)}} 2H=${{item.score_2h.toFixed(2)}} H=${{item.score_hold.toFixed(2)}} S=${{item.score_sync.toFixed(2)}}`;
  const hdr = document.createElement('div');
  hdr.style.cssText = 'display:flex;justify-content:space-between;gap:8px;align-items:center';
  const titleEl = document.createElement('div');
  titleEl.className = 'title';
  titleEl.textContent = `${{isQuery ? 'QUERY' : '#' + item.rank}} · ${{item.title}}`;
  const b = document.createElement('button');
  b.className = 'btn';
  b.style.cssText = 'padding:2px 7px;font-size:11px';
  b.textContent = 'Mirror';
  hdr.appendChild(titleEl);
  hdr.appendChild(b);

  const metaEl = document.createElement('div');
  metaEl.className = 'meta';
  metaEl.textContent = `[${{item.split}}] ${{item.diftype}} · ${{item.n_bars}}b · ${{item.bpm}} BPM · ${{item.n_events}}ev${{item.has_hold ? ' · HOLD' : ''}}`;
  const scoreEl = document.createElement('div');
  scoreEl.className = 'scores';
  scoreEl.textContent = score;
  const s = document.createElement('div');
  s.innerHTML = item.svg;

  let m = false;
  b.onclick = () => {{ m = !m; b.classList.toggle('mirror-on', m); s.innerHTML = m ? item.svg_mirror : item.svg; }};
  c.appendChild(hdr);
  c.appendChild(metaEl);
  c.appendChild(scoreEl);
  c.appendChild(s);
  return c;
}}
function render() {{
  const tabs = document.getElementById('tabs');
  tabs.innerHTML = '';
  DATA.examples.forEach((ex, i) => {{
    const b = document.createElement('button');
    b.className = 'btn' + (i === cur ? ' active' : '');
    b.textContent = ex.category;
    b.onclick = () => {{ cur = i; render(); }};
    tabs.appendChild(b);
  }});
  const g = document.getElementById('grid');
  g.innerHTML = '';
  const ex = DATA.examples[cur];
  g.appendChild(makeCard(ex.query, true));
  ex.hits.forEach(h => g.appendChild(makeCard(h, false)));
}}
render();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--seg-index", type=Path, required=True)
    parser.add_argument("--fixed-index", type=Path, help="Optional fixed 4-bar index for comparison")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--build-static-html", type=Path, help="Write standalone NN gallery HTML and optionally exit")
    parser.add_argument("--no-serve", action="store_true", help="Exit after --build-static-html")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    corpus = Corpus.open(args.corpus, allow_test=False)
    indices: dict[str, SearchIndex] = {
        "segmented": SearchIndex("segmented", "Segmented DP12 (Variable-Length)", args.seg_index, corpus.fingerprint)
    }
    if args.fixed_index and args.fixed_index.is_dir():
        indices["fixed4bar"] = SearchIndex("fixed4bar", "Fixed 4-Bar DP12 (Overlap)", args.fixed_index, corpus.fingerprint)

    if args.build_static_html:
        out = build_static_gallery_html(corpus, indices["segmented"], args.build_static_html)
        print(f"Wrote static gallery: {out}", flush=True)
        if args.no_serve:
            return

    server = ThreadingHTTPServer((args.host, args.port), make_handler(corpus, indices))
    print(f"Serving DP12 search viewer at http://{args.host}:{args.port}/ (indices: {list(indices)})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
