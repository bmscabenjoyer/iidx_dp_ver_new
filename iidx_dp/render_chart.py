"""Pure-stdlib SVG visual chart strip renderers.

Renders 4-bar DP passages in familiar bottom-to-top IIDX scrolling layout, both
on a beat axis and on a physical-time (`ms`) axis:
  Left:  1P [S | 1 2 3 4 5 6 7]
  Right: 2P [1 2 3 4 5 6 7 | S]

Colors distinguish white/blue keys, scratches, and CN/HCN/BSS/MSS holds while
showing bar/beat gridlines, active-at-start holds, and BPM markers.
"""

from __future__ import annotations

import html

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
from iidx_dp.beat_time import resolve_beat_boundary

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
) -> str:
    """Render `[start_beat, end_beat)` of `ev` as a self-contained SVG string."""
    if end_beat <= start_beat:
        raise ValueError("end_beat must be > start_beat")

    b_start = resolve_beat_boundary(ev, start_beat)
    b_end = resolve_beat_boundary(ev, end_beat)
    start_ms = b_start.time_ms
    end_ms = b_end.time_ms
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
    if title and not blind:
        header = f"{title} ({header})"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w:.0f}" height="{total_h:.0f}" '
        f'viewBox="0 0 {total_w:.0f} {total_h:.0f}" style="background:#0f172a;border-radius:6px;'
        f'font-family:monospace">',
        f'<text x="10" y="20" fill="#e2e8f0" font-size="11" font-weight="bold">{html.escape(header)}</text>',
    ]

    # Lane backgrounds.
    for col in range(RAW_DP_LANES):
        lx, lw = _lane_x_and_width(col, pad_x=pad_x)
        bg = "#1e1b2e" if col in (0, 15) else ("#1e293b" if _lane_kind(col) == "white" else "#162032")
        parts.append(
            f'<rect x="{lx:.1f}" y="{pad_top:.1f}" width="{lw:.1f}" height="{body_h:.1f}" '
            f'fill="{bg}" stroke="#334155" stroke-width="0.6"/>'
        )
        lbl = "S" if col in (0, 15) else str(col if col <= 7 else col - 7)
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
    lo = b_start.event_idx
    hi = b_end.event_idx
    init_holds = _active_holds_at_start(ev, start_ms)
    note_h = 4.2

    for col in range(RAW_DP_LANES):
        lx, lw = _lane_x_and_width(col, pad_x=pad_x)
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
                    f'fill="{fill}" fill-opacity="0.65"/>'
                )
                parts.append(
                    f'<rect x="{lx + 1.0:.1f}" y="{y - note_h / 2:.1f}" width="{lw - 2.0:.1f}" '
                    f'height="{note_h:.1f}" fill="{fill}" stroke="#0f172a" stroke-width="0.6"/>'
                )
                holding = False

            if val & int(HOLD_START):
                open_kind = (val & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT
                open_beat = b
                holding = True
                fill = _HOLD_BODY_FILL[open_kind]
                parts.append(
                    f'<rect x="{lx + 1.0:.1f}" y="{y - note_h / 2:.1f}" width="{lw - 2.0:.1f}" '
                    f'height="{note_h:.1f}" fill="{fill}" stroke="#ffffff" stroke-width="0.6"/>'
                )

            if val & int(TAP):
                fill = _NOTE_FILL[_lane_kind(col)]
                parts.append(
                    f'<rect x="{lx + 1.0:.1f}" y="{y - note_h / 2:.1f}" width="{lw - 2.0:.1f}" '
                    f'height="{note_h:.1f}" fill="{fill}" stroke="#0f172a" stroke-width="0.6"/>'
                )

            if (val & int(HOLD_END)) and (val & int(HOLD_START)):
                # Coincident release/re-press: mark the junction distinctly from endpoints.
                parts.append(
                    f'<line x1="{lx:.1f}" y1="{y:.1f}" x2="{lx + lw:.1f}" y2="{y:.1f}" '
                    f'stroke="#22d3ee" stroke-width="2.0" data-role="hold-junction"/>'
                )

        if holding:
            y0 = beat_to_y(open_beat)
            y1 = beat_to_y(end_beat)
            top_y = min(y0, y1)
            h = max(2.0, abs(y0 - y1))
            fill = _HOLD_BODY_FILL[open_kind]
            parts.append(
                f'<rect x="{lx + 2.5:.1f}" y="{top_y:.1f}" width="{lw - 5.0:.1f}" height="{h:.1f}" '
                f'fill="{fill}" fill-opacity="0.65"/>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def render_passage_ms_svg(
    ev: ChartEvents,
    start_ms: float,
    end_ms: float,
    *,
    start_beat: float | None = None,
    end_beat: float | None = None,
    mirror: bool = False,
    px_per_sec: float = 72.0,
    title: str = "",
    blind: bool = False,
) -> str:
    """Render `[start_ms, end_ms)` on a physical-time (ms) vertical axis (`px_per_sec`).

    When `blind=True`, no title, chart ID, or system metadata is emitted at all.
    """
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
    if title and not blind:
        header = f"{title} | {header}"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w:.0f}" height="{total_h:.0f}" '
        f'viewBox="0 0 {total_w:.0f} {total_h:.0f}" data-mirrored="{str(bool(mirror)).lower()}" '
        f'style="background:#0f172a;border-radius:6px;font-family:monospace">',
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
