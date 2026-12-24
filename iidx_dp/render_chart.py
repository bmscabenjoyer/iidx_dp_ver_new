"""Pure-stdlib SVG visual chart strip renderer and blind A/B HTML judge generator.

Renders 4-bar DP passages in familiar bottom-to-top IIDX scrolling layout:
  Left:  1P [S | 1 2 3 4 5 6 7]
  Right: 2P [1 2 3 4 5 6 7 | S]

Colors distinguish white/blue keys, scratches, and CN/HCN/BSS/MSS holds while
showing bar/beat gridlines, active-at-start holds, and BPM markers.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from iidx_dp.corpus import (
    HOLD_ACTIVE,
    HOLD_END,
    HOLD_KIND_MASK,
    HOLD_KIND_SHIFT,
    HOLD_START,
    RAW_DP_LANES,
    TAP,
    ChartEvents,
    time_at_beat,
)

# Lane colors in raw DP coordinates (0=1P S, 1..7=1P K1..7, 8..14=2P K1..7, 15=2P S).
_NOTE_FILL = {
    "scratch": "#ef4444",
    "white": "#f8fafc",
    "blue": "#38bdf8",
}
_HOLD_BODY_FILL = {
    0: "#f59e0b",  # CN: amber
    1: "#ec4899",  # HCN: magenta
    2: "#dc2626",  # BSS: crimson
    3: "#fb7185",  # MSS: rose
}
_HOLD_KIND_LABEL = ("CN", "HCN", "BSS", "MSS")


def _lane_kind(raw_col: int) -> str:
    if raw_col in (0, 15):
        return "scratch"
    key = raw_col if raw_col <= 7 else (raw_col - 7)
    return "white" if key in (1, 3, 5, 7) else "blue"


def _lane_x_and_width(raw_col: int, *, pad_x: float = 34.0) -> tuple[float, float]:
    """Return `(x, width)` in SVG pixels for raw DP column 0..15."""
    s_w = 24.0
    k_w = 14.0
    gap = 18.0
    if raw_col == 0:
        return pad_x, s_w
    if 1 <= raw_col <= 7:
        return pad_x + s_w + (raw_col - 1) * k_w, k_w
    p2_start = pad_x + s_w + 7 * k_w + gap
    if 8 <= raw_col <= 14:
        return p2_start + (raw_col - 8) * k_w, k_w
    return p2_start + 7 * k_w, s_w


def _active_holds_at_start(ev: ChartEvents, start_ms: float) -> list[tuple[bool, int]]:
    """Return `(is_holding, kind_code)` for each raw lane entering `start_ms`."""
    state: list[tuple[bool, int]] = []
    for col in range(RAW_DP_LANES):
        val = int(ev.active_at_start[col])
        holding = bool(val & int(HOLD_ACTIVE))
        kind = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT if holding else 0
        state.append((holding, kind))

    if len(ev) == 0:
        return state
    prefix_end = int(np.searchsorted(ev.times_ms, start_ms, side="left"))
    for col in range(RAW_DP_LANES):
        holding, kind = state[col]
        for r in np.flatnonzero(ev.lanes[:prefix_end, col] & (HOLD_START | HOLD_END)).tolist():
            val = int(ev.lanes[r, col])
            if val & int(HOLD_END):
                holding = False
            if val & int(HOLD_START):
                holding = True
                kind = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT
        state[col] = (holding, kind)
    return state


def _format_bpm(value: float) -> str:
    """Format BPM without trailing noise, keeping fractional precision when needed."""
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:g}"


def render_passage_svg(
    ev: ChartEvents,
    start_beat: float,
    end_beat: float,
    *,
    title: str = "",
    blind: bool = True,
    px_per_beat: float = 28.0,
    mirror: bool = False,
    highlight_side: int | None = None,
) -> str:
    """Render `[start_beat, end_beat)` of `ev` as a self-contained SVG string.

    When `mirror=True`, swaps 1P<->2P in raw DP coordinates (`col -> 15 - col`),
    matching canonical hand mirroring as a visual aid without altering chart data.
    When `highlight_side` is `0` (1P) or `1` (2P), the opposite side is dimmed.
    """
    if end_beat <= start_beat:
        raise ValueError("end_beat must be > start_beat")
    if highlight_side not in (None, 0, 1):
        raise ValueError(f"highlight_side must be None, 0, or 1, got {highlight_side!r}")

    start_ms = time_at_beat(ev, start_beat)
    end_ms = time_at_beat(ev, end_beat)
    dur_sec = (end_ms - start_ms) / 1000.0
    n_beats = end_beat - start_beat

    pad_top = 34.0
    pad_bottom = 24.0
    pad_x = 34.0
    body_h = max(120.0, n_beats * px_per_beat)
    total_h = pad_top + body_h + pad_bottom
    last_x, last_w = _lane_x_and_width(15, pad_x=pad_x)
    total_w = last_x + last_w + 14.0

    def beat_to_y(b: float) -> float:
        frac = (b - start_beat) / n_beats
        return pad_top + body_h * (1.0 - frac)

    # Determine active BPM(s) in [start_beat, end_beat).
    bpm_in_win: list[tuple[float, float]] = []
    cur_bpm = float(ev.bpm_values[0])
    for sb, sv in zip(ev.bpm_beats.tolist(), ev.bpm_values.tolist()):
        if sb <= start_beat:
            cur_bpm = float(sv)
        elif sb < end_beat:
            bpm_in_win.append((float(sb), float(sv)))
    bpm_sequence: list[float] = [cur_bpm]
    for _, sv in bpm_in_win:
        if sv != bpm_sequence[-1]:
            bpm_sequence.append(sv)
    bpm_label = "BPM " + "→".join(_format_bpm(v) for v in bpm_sequence)
    header = f"{bpm_label} | {dur_sec:.2f}s"
    if mirror:
        header = f"{header} | MIRROR"
    if title and not blind:
        header = f"{title} ({header})"

    mirror_attr = ' data-mirrored="true"' if mirror else ' data-mirrored="false"'
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w:.0f}" height="{total_h:.0f}" '
        f'viewBox="0 0 {total_w:.0f} {total_h:.0f}"{mirror_attr} '
        f'style="background:#0f172a;border-radius:6px;font-family:monospace">',
        f'<text x="10" y="20" fill="#e2e8f0" font-size="11" font-weight="bold">{html.escape(header)}</text>',
    ]

    # Lane backgrounds.
    for draw_col in range(RAW_DP_LANES):
        lx, lw = _lane_x_and_width(draw_col, pad_x=pad_x)
        src_col = (RAW_DP_LANES - 1 - draw_col) if mirror else draw_col
        src_side = 0 if src_col < 8 else 1
        dimmed = highlight_side is not None and src_side != highlight_side
        bg = "#1e1b2e" if draw_col in (0, 15) else ("#1e293b" if _lane_kind(draw_col) == "white" else "#162032")
        bg_opacity = ' fill-opacity="0.45"' if dimmed else ""
        parts.append(
            f'<rect x="{lx:.1f}" y="{pad_top:.1f}" width="{lw:.1f}" height="{body_h:.1f}" '
            f'fill="{bg}"{bg_opacity} stroke="#334155" stroke-width="0.6"/>'
        )
        lbl = "S" if draw_col in (0, 15) else str(draw_col if draw_col <= 7 else draw_col - 7)
        parts.append(
            f'<text x="{lx + lw / 2:.1f}" y="{total_h - 8:.1f}" fill="#94a3b8" '
            f'font-size="9" text-anchor="middle">{lbl}</text>'
        )

    # Horizontal beat and bar lines.
    first_line = int(np.ceil(start_beat))
    last_line = int(np.floor(end_beat))
    p1_left, _ = _lane_x_and_width(0, pad_x=pad_x)
    p2_right = last_x + last_w
    for b in range(first_line, last_line + 1):
        y = beat_to_y(float(b))
        is_bar = (b % 4) == 0
        stroke = "#94a3b8" if is_bar else "#334155"
        sw = "1.4" if is_bar else "0.7"
        parts.append(f'<line x1="{p1_left:.1f}" y1="{y:.1f}" x2="{p2_right:.1f}" y2="{y:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        if is_bar:
            parts.append(f'<text x="6" y="{y + 3:.1f}" fill="#94a3b8" font-size="9">{b // 4}</text>')

    # BPM change markers inside the passage.
    for sb, sv in bpm_in_win:
        y = beat_to_y(sb)
        parts.append(
            f'<line x1="{p1_left:.1f}" y1="{y:.1f}" x2="{p2_right:.1f}" y2="{y:.1f}" '
            f'stroke="#22c55e" stroke-width="1.2" stroke-dasharray="3,2"/>'
        )
        parts.append(
            f'<text x="{p2_right - 2:.1f}" y="{y - 2:.1f}" fill="#4ade80" font-size="8" '
            f'text-anchor="end">{_format_bpm(sv)}</text>'
        )

    # Draw holds first (under taps), then tap/endpoint bars.
    lo = int(np.searchsorted(ev.times_ms, start_ms, side="left")) if len(ev) > 0 else 0
    hi = int(np.searchsorted(ev.times_ms, end_ms, side="left")) if len(ev) > 0 else 0
    init_holds = _active_holds_at_start(ev, start_ms)
    note_h = 4.2

    for col in range(RAW_DP_LANES):
        draw_col = (RAW_DP_LANES - 1 - col) if mirror else col
        lx, lw = _lane_x_and_width(draw_col, pad_x=pad_x)
        src_side = 0 if col < 8 else 1
        dimmed = highlight_side is not None and src_side != highlight_side
        note_op = 0.25 if dimmed else 1.0
        body_op = 0.18 if dimmed else 0.65
        op_attr = f' fill-opacity="{note_op:.2f}" stroke-opacity="{note_op:.2f}"' if dimmed else ""
        holding, open_kind = init_holds[col]
        open_beat = start_beat

        rows = (
            np.flatnonzero(ev.lanes[lo:hi, col] & (TAP | HOLD_START | HOLD_END)) + lo
            if hi > lo
            else np.empty(0, dtype=np.int64)
        )
        for r in rows.tolist():
            val = int(ev.lanes[r, col])
            b = float(ev.beats[r])
            y = beat_to_y(b)

            if (val & int(HOLD_END)) and holding:
                y0 = beat_to_y(open_beat)
                top_y = min(y, y0)
                h = max(2.0, abs(y0 - y))
                fill = _HOLD_BODY_FILL[open_kind]
                parts.append(
                    f'<rect x="{lx + 2.5:.1f}" y="{top_y:.1f}" width="{lw - 5.0:.1f}" height="{h:.1f}" '
                    f'fill="{fill}" fill-opacity="{body_op:.2f}"/>'
                )
                parts.append(
                    f'<rect x="{lx + 1.0:.1f}" y="{y - note_h / 2:.1f}" width="{lw - 2.0:.1f}" '
                    f'height="{note_h:.1f}" fill="{fill}" stroke="#0f172a" stroke-width="0.6"{op_attr}/>'
                )
                holding = False

            if val & int(HOLD_START):
                open_kind = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT
                open_beat = b
                holding = True
                fill = _HOLD_BODY_FILL[open_kind]
                parts.append(
                    f'<rect x="{lx + 1.0:.1f}" y="{y - note_h / 2:.1f}" width="{lw - 2.0:.1f}" '
                    f'height="{note_h:.1f}" fill="{fill}" stroke="#ffffff" stroke-width="0.6"{op_attr}/>'
                )

            if val & int(TAP):
                fill = _NOTE_FILL[_lane_kind(draw_col)]
                parts.append(
                    f'<rect x="{lx + 1.0:.1f}" y="{y - note_h / 2:.1f}" width="{lw - 2.0:.1f}" '
                    f'height="{note_h:.1f}" fill="{fill}" stroke="#0f172a" stroke-width="0.6"{op_attr}/>'
                )

            if (val & int(HOLD_END)) and (val & int(HOLD_START)):
                # Coincident release/re-press: mark the junction distinctly from endpoints.
                parts.append(
                    f'<line x1="{lx:.1f}" y1="{y:.1f}" x2="{lx + lw:.1f}" y2="{y:.1f}" '
                    f'stroke="#22d3ee" stroke-width="2.0" data-role="hold-junction"{op_attr}/>'
                )

        if holding:
            y0 = beat_to_y(open_beat)
            y1 = beat_to_y(end_beat)
            top_y = min(y0, y1)
            h = max(2.0, abs(y0 - y1))
            fill = _HOLD_BODY_FILL[open_kind]
            parts.append(
                f'<rect x="{lx + 2.5:.1f}" y="{top_y:.1f}" width="{lw - 5.0:.1f}" height="{h:.1f}" '
                f'fill="{fill}" fill-opacity="{body_op:.2f}"/>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


@dataclass(frozen=True)
class BlindABItem:
    """One blind A/B comparison: query passage + candidate from system A vs system B."""

    item_id: str
    query_svg: str
    cand_a_svg: str
    cand_b_svg: str
    query_meta: dict
    cand_a_meta: dict
    cand_b_meta: dict


def write_blind_ab_packet(
    items: list[BlindABItem],
    *,
    system_a_name: str,
    system_b_name: str,
    out_dir: str | Path,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Write a self-contained blind A/B HTML judging sheet and separate answer key JSON."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    key_records: list[dict] = []
    cards_html: list[str] = []

    for idx, item in enumerate(items):
        swap = bool(rng.integers(0, 2))
        left_svg = item.cand_b_svg if swap else item.cand_a_svg
        right_svg = item.cand_a_svg if swap else item.cand_b_svg
        left_sys = system_b_name if swap else system_a_name
        right_sys = system_a_name if swap else system_b_name
        public_id = f"item_{idx + 1:03d}"
        key_records.append(
            {
                "item_id": item.item_id,
                "public_item_id": public_id,
                "left_system": left_sys,
                "right_system": right_sys,
                "query_meta": item.query_meta,
                "left_meta": item.cand_b_meta if swap else item.cand_a_meta,
                "right_meta": item.cand_a_meta if swap else item.cand_b_meta,
            }
        )
        cards_html.append(
            f"""
            <section class="card" data-item="{public_id}">
              <h3>Item {idx + 1}: {public_id}</h3>
              <div class="row">
                <div class="col"><div class="lbl">Query</div>{item.query_svg}</div>
                <div class="col"><div class="lbl">Candidate Left</div>{left_svg}</div>
                <div class="col"><div class="lbl">Candidate Right</div>{right_svg}</div>
              </div>
              <div class="vote">
                <label><input type="radio" name="v_{idx}" value="left"> Left feels closer</label>
                <label><input type="radio" name="v_{idx}" value="right"> Right feels closer</label>
                <label><input type="radio" name="v_{idx}" value="tie"> Tie / Both similar</label>
                <label><input type="radio" name="v_{idx}" value="neither"> Neither</label>
              </div>
            </section>
            """
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>IIDX DP Blind A/B Similarity Judging</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #020617; color: #e2e8f0; margin: 20px; }}
    .card {{ background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 20px; }}
    .row {{ display: flex; gap: 18px; flex-wrap: wrap; align-items: flex-start; }}
    .col {{ display: flex; flex-direction: column; gap: 6px; }}
    .lbl {{ font-weight: 600; color: #94a3b8; font-size: 13px; }}
    .vote {{ margin-top: 12px; display: flex; gap: 18px; flex-wrap: wrap; }}
    button {{ background: #2563eb; color: #fff; border: none; padding: 10px 16px; border-radius: 6px; cursor: pointer; }}
  </style>
</head>
<body>
  <h2>IIDX DP Blind A/B Passage Similarity ({len(items)} items)</h2>
  <p>Legend: White/Blue = keys, Red = scratch, Amber = CN, Magenta = HCN, Crimson = BSS, Rose = MSS.</p>
  {"".join(cards_html)}
  <button onclick="exportVotes()">Export Judgments (JSONL)</button>
  <script>
    function exportVotes() {{
      const rows = [];
      document.querySelectorAll('.card').forEach((card, idx) => {{
        const checked = card.querySelector('input[type=radio]:checked');
        rows.push(JSON.stringify({{item_id: card.dataset.item, choice: checked ? checked.value : null}}));
      }});
      const blob = new Blob([rows.join('\\n') + '\\n'], {{type: 'application/json'}});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'blind_ab_votes.jsonl';
      a.click();
    }}
  </script>
</body>
</html>
"""

    html_path = out_path / "blind_ab_judge.html"
    key_path = out_path / "blind_ab_answer_key.json"
    html_path.write_text(html_doc, encoding="utf-8")
    key_path.write_text(
        json.dumps({"seed": seed, "system_a": system_a_name, "system_b": system_b_name, "items": key_records}, indent=2),
        encoding="utf-8",
    )
    return html_path, key_path


def build_blind_ab_packet_from_rankings(
    corpus,
    query_specs,
    cand_a_specs,
    cand_b_specs,
    *,
    system_a_name: str,
    system_b_name: str,
    out_dir: str | Path,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Render ranked passages blindly and write a blind A/B judging packet."""
    if not (len(query_specs) == len(cand_a_specs) == len(cand_b_specs)):
        raise ValueError("query_specs, cand_a_specs, and cand_b_specs must have equal lengths")

    def render_spec(spec, event_cache: dict[int, ChartEvents]) -> str:
        chart_idx = int(spec.chart_idx)
        if chart_idx not in event_cache:
            event_cache[chart_idx] = corpus.events(chart_idx)
        # Always render blind: chart titles and other identifying metadata must not leak.
        return render_passage_svg(
            event_cache[chart_idx],
            spec.start_beat,
            spec.end_beat,
            title="",
            blind=True,
        )

    def meta(spec) -> dict:
        return {
            "chart_id": spec.chart_id,
            "chart_idx": int(spec.chart_idx),
            "source": spec.source,
            "start_beat": float(spec.start_beat),
            "end_beat": float(spec.end_beat),
        }

    event_cache: dict[int, ChartEvents] = {}
    items: list[BlindABItem] = []
    for i, (q, a, b) in enumerate(zip(query_specs, cand_a_specs, cand_b_specs)):
        items.append(
            BlindABItem(
                item_id=f"{q.chart_id}:{q.start_beat:g}-{q.end_beat:g}:{i}",
                query_svg=render_spec(q, event_cache),
                cand_a_svg=render_spec(a, event_cache),
                cand_b_svg=render_spec(b, event_cache),
                query_meta=meta(q),
                cand_a_meta=meta(a),
                cand_b_meta=meta(b),
            )
        )
    return write_blind_ab_packet(
        items,
        system_a_name=system_a_name,
        system_b_name=system_b_name,
        out_dir=out_dir,
        seed=seed,
    )


def score_blind_ab_votes(votes_jsonl_path: str | Path, answer_key_path: str | Path) -> dict[str, int]:
    """Aggregate blind A/B vote JSONL into system A/B win counts and ties."""
    key_data = json.loads(Path(answer_key_path).read_text(encoding="utf-8"))
    votes: dict[str, str | None] = {}
    votes_path = Path(votes_jsonl_path)
    if votes_path.exists():
        for line in votes_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            item_key = row.get("public_item_id", row.get("item_id"))
            if item_key is not None:
                votes[str(item_key)] = row.get("choice")

    summary = {"wins_a": 0, "wins_b": 0, "ties": 0, "neither": 0, "unanswered": 0}
    for record in key_data.get("items", []):
        item_key = str(record.get("public_item_id", record.get("item_id")))
        choice = votes.get(item_key)
        if choice == "left":
            if record.get("left_system") == key_data.get("system_a"):
                summary["wins_a"] += 1
            else:
                summary["wins_b"] += 1
        elif choice == "right":
            if record.get("right_system") == key_data.get("system_a"):
                summary["wins_a"] += 1
            else:
                summary["wins_b"] += 1
        elif choice == "tie":
            summary["ties"] += 1
        elif choice == "neither":
            summary["neither"] += 1
        else:
            summary["unanswered"] += 1
    return summary
