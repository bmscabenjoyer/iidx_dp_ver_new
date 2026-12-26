"""Generate a visual HTML/SVG preview and summary stats for Stage 2 DP segmentation on `val`."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import torch

from iidx_dp.corpus import ChartEvents, Corpus
from iidx_dp.dp_readout import DP_COORD_LAYERS
from iidx_dp.dp_segmentation import (
    AtomicUnit,
    ChartSegment,
    SegmentationConfig,
    UnitFeatures,
    segment_chart,
)
from iidx_dp.eval_dp_retrieval import load_dp_model
from iidx_dp.readout_cache import (
    default_calibrator_path,
    dp_calibrator_key,
    load_or_fit_dp_calibrator,
    sha256_file,
)
from iidx_dp.render_chart import render_passage_svg

_REASON_COLORS: dict[str, str] = {
    "start": "#64748b",
    "rest": "#334155",
    "bpm": "#22c55e",
    "pattern": "#3b82f6",
    "coord": "#a855f7",
    "hold": "#f59e0b",
    "sync": "#06b6d4",
    "density": "#ef4444",
}


def _select_diverse_val_indices(corpus: Corpus, n_charts: int) -> list[int]:
    """Select diverse `val` IIDX DP10-12 charts (soflan, holds, DP10/11/12 spread)."""
    table = corpus.table("val")
    keep = (table.source == "iidx_dp") & table.level.isin([10, 11, 12])
    sub = table[keep].copy()
    raw_indices = corpus.chart_indices("val")[keep.to_numpy(dtype=bool, na_value=False)]
    sub = sub.assign(_corpus_idx=raw_indices)
    if sub.empty:
        return []

    chosen: list[int] = []
    used: set[int] = set()

    def _pick(df) -> None:
        for idx in df["_corpus_idx"].tolist():
            i = int(idx)
            if i not in used and len(chosen) < n_charts:
                chosen.append(i)
                used.add(i)

    # Prioritize DP12 charts with BPM changes (soflan), holds, and high density, plus DP10/11.
    has_soflan = (sub["bpm_max"] / sub["bpm_min"].clip(lower=1.0)) >= 1.25
    _pick(sub[(sub["level"] == 12) & has_soflan].sort_values("n_events", ascending=False).head(2))
    _pick(sub[(sub["level"] == 12) & (sub["has_holds"] == True) & ~has_soflan].sort_values("n_events", ascending=False).head(3))  # noqa: E712
    _pick(sub[(sub["level"] == 12) & (sub["has_holds"] == False) & ~has_soflan].sort_values("n_events", ascending=False).head(3))  # noqa: E712
    _pick(sub[sub["level"] == 11].sort_values("n_events", ascending=False).head(2))
    _pick(sub[sub["level"] == 10].sort_values("n_events", ascending=False).head(2))
    if len(chosen) < n_charts:
        remaining = sub[~sub["_corpus_idx"].isin(used)].sort_values("chart_id")
        if not remaining.empty:
            pos = np.linspace(0, len(remaining) - 1, min(len(remaining), n_charts - len(chosen)), dtype=int)
            _pick(remaining.iloc[pos])
    return chosen[:n_charts]


def _timeline_svg(
    segments: list[ChartSegment],
    units: list[AtomicUnit],
    features: UnitFeatures,
) -> str:
    """Render a compact horizontal timeline showing segments, event rate, and boundaries."""
    if not segments or not units:
        return ""
    total_beats = max(segments[-1].end_beat - segments[0].start_beat, 1.0)
    origin_beat = segments[0].start_beat
    width = 960.0
    pad_l, pad_r = 40.0, 16.0
    plot_w = width - pad_l - pad_r
    seg_y, seg_h = 18.0, 34.0
    curve_y, curve_h = 66.0, 44.0
    height = 128.0

    def bx(beat: float) -> float:
        return pad_l + plot_w * ((beat - origin_beat) / total_beats)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" style="width:100%;max-width:{width:.0f}px;'
        f'background:#020617;border-radius:6px;font-family:monospace">'
    ]

    # Segment blocks.
    for seg in segments:
        x0 = bx(seg.start_beat)
        x1 = bx(seg.end_beat)
        w = max(2.0, x1 - x0 - 1.5)
        fill = "#1e293b" if seg.is_rest else _REASON_COLORS.get(seg.split_reason, "#3b82f6")
        opacity = "0.55" if seg.is_rest else "0.82"
        parts.append(
            f'<rect x="{x0:.1f}" y="{seg_y:.1f}" width="{w:.1f}" height="{seg_h:.1f}" '
            f'rx="3" fill="{fill}" fill-opacity="{opacity}" stroke="#0f172a" stroke-width="1"/>'
        )
        if w >= 28:
            lbl = "REST" if seg.is_rest else f"S{seg.segment_index}"
            parts.append(
                f'<text x="{x0 + w / 2:.1f}" y="{seg_y + 15:.1f}" fill="#f8fafc" '
                f'font-size="10" font-weight="bold" text-anchor="middle">{lbl}</text>'
            )
            parts.append(
                f'<text x="{x0 + w / 2:.1f}" y="{seg_y + 28:.1f}" fill="#e2e8f0" '
                f'font-size="8.5" text-anchor="middle">{seg.n_bars:g}b</text>'
            )

    # Event-rate (events/s) curve per atomic unit.
    rates = features.events_per_sec
    max_rate = max(float(rates.max()) if len(rates) else 1.0, 1.0)
    pts = []
    for u, r in zip(units, rates.tolist()):
        mid_b = 0.5 * (u.start_beat + u.end_beat)
        px = bx(mid_b)
        py = curve_y + curve_h * (1.0 - r / max_rate)
        pts.append(f"{px:.1f},{py:.1f}")
    parts.append(
        f'<rect x="{pad_l:.1f}" y="{curve_y:.1f}" width="{plot_w:.1f}" height="{curve_h:.1f}" '
        f'fill="#0f172a" stroke="#1e293b"/>'
    )
    if pts:
        parts.append(
            f'<polyline fill="none" stroke="#38bdf8" stroke-width="1.6" points="{" ".join(pts)}"/>'
        )
    parts.append(
        f'<text x="4" y="{curve_y + 10:.1f}" fill="#94a3b8" font-size="8.5">{max_rate:.0f}/s</text>'
    )
    parts.append(
        f'<text x="4" y="{curve_y + curve_h:.1f}" fill="#94a3b8" font-size="8.5">0/s</text>'
    )

    # Vertical split markers across the density curve.
    for seg in segments[1:]:
        x = bx(seg.start_beat)
        color = _REASON_COLORS.get(seg.split_reason, "#e2e8f0")
        parts.append(
            f'<line x1="{x:.1f}" y1="{curve_y:.1f}" x2="{x:.1f}" y2="{curve_y + curve_h:.1f}" '
            f'stroke="{color}" stroke-width="1.2" stroke-dasharray="3,2"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_chart_card(
    ev: ChartEvents,
    meta_row: dict,
    segments: list[ChartSegment],
    units: list[AtomicUnit],
    features: UnitFeatures,
) -> str:
    title = html.escape(str(meta_row.get("title", ev.chart_id)))
    diftype = html.escape(str(meta_row.get("diftype", "")))
    level = meta_row.get("level", "")
    bpm_min = float(meta_row.get("bpm_min", 0.0))
    bpm_max = float(meta_row.get("bpm_max", 0.0))
    bpm_txt = f"{bpm_min:g}" if abs(bpm_max - bpm_min) < 1e-6 else f"{bpm_min:g}–{bpm_max:g}"
    active_segs = [s for s in segments if not s.is_rest]
    rest_segs = [s for s in segments if s.is_rest]
    timeline = _timeline_svg(segments, units, features)

    seg_cards: list[str] = []
    for seg in segments:
        color = _REASON_COLORS.get(seg.split_reason, "#3b82f6")
        badge = f'<span class="badge" style="background:{color}">{seg.split_reason}</span>'
        if seg.is_rest:
            seg_cards.append(
                f'<div class="seg-card rest-card">'
                f'<div class="seg-hdr"><b>S{seg.segment_index} · REST</b> {badge}</div>'
                f'<div class="seg-meta">Bars {seg.start_beat / 4:g}–{seg.end_beat / 4:g} '
                f'({seg.n_bars:g}b · {seg.duration_ms / 1000:.2f}s)</div>'
                f'</div>'
            )
            continue
        svg = render_passage_svg(
            ev,
            seg.start_beat,
            seg.end_beat,
            title=f"S{seg.segment_index}",
            blind=False,
            px_per_beat=16.0,
        )
        hold_tag = " · HOLD" if seg.has_hold else ""
        deltas_txt = " ".join(
            f"{k}:{v:.2f}"
            for k, v in sorted(seg.axis_deltas.items(), key=lambda kv: -kv[1])[:3]
            if v > 0
        )
        seg_cards.append(
            f'<div class="seg-card">'
            f'<div class="seg-hdr"><b>S{seg.segment_index}</b> {badge} '
            f'<span class="score">Δ={seg.boundary_score:.2f}</span></div>'
            f'<div class="seg-meta">Bars {seg.start_beat / 4:g}–{seg.end_beat / 4:g} '
            f'({seg.n_bars:g}b · {seg.duration_ms / 1000:.2f}s · {seg.events_per_sec:.1f} ev/s{hold_tag})</div>'
            f'<div class="seg-deltas">{html.escape(deltas_txt)}</div>'
            f'{svg}'
            f'</div>'
        )

    return f"""
    <section class="chart-card">
      <div class="chart-hdr">
        <h2>{title} <span class="sub">{diftype} · ☆{level} · BPM {bpm_txt}</span></h2>
        <div class="sub">{len(active_segs)} active + {len(rest_segs)} rest segments ({len(units)} atomic units)</div>
      </div>
      <div class="timeline">{timeline}</div>
      <div class="seg-strip">{"".join(seg_cards)}</div>
    </section>
    """


def summarize_segmentation_stats(all_segments: list[list[ChartSegment]]) -> dict:
    """Compute aggregate segment-length and split-reason distributions."""
    active = [s for segs in all_segments for s in segs if not s.is_rest]
    rests = [s for segs in all_segments for s in segs if s.is_rest]
    bars = np.array([s.n_bars for s in active], dtype=np.float64) if active else np.zeros(0)
    durs = np.array([s.duration_ms / 1000.0 for s in active], dtype=np.float64) if active else np.zeros(0)
    reasons: dict[str, int] = {}
    for segs in all_segments:
        for s in segs[1:]:
            reasons[s.split_reason] = reasons.get(s.split_reason, 0) + 1

    def _pct(arr: np.ndarray) -> dict[str, float]:
        if not len(arr):
            return {}
        q = np.percentile(arr, [5, 25, 50, 75, 95, 100])
        return {k: round(float(v), 3) for k, v in zip(("p5", "p25", "p50", "p75", "p95", "max"), q)}

    return {
        "n_charts": len(all_segments),
        "n_active_segments": len(active),
        "n_rest_segments": len(rests),
        "mean_active_per_chart": round(len(active) / max(len(all_segments), 1), 2),
        "active_bars": _pct(bars),
        "active_seconds": _pct(durs),
        "pct_active_le_16s": round(100.0 * float((durs <= 16.0 + 1e-6).mean()), 2) if len(durs) else 0.0,
        "split_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--dp-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--calibrator", type=Path, default=None)
    parser.add_argument("--coord-layer", choices=DP_COORD_LAYERS, default="final")
    parser.add_argument("--split-penalty", type=float, default=0.70)
    parser.add_argument("--short-penalty", type=float, default=0.35)
    parser.add_argument("--n-preview-charts", type=int, default=8)
    parser.add_argument("--n-stat-charts", type=int, default=40)
    parser.add_argument("--center-crops", type=int, default=512)
    args = parser.parse_args(argv)

    corpus = Corpus.open(args.corpus, allow_test=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = load_dp_model(args.dp_checkpoint, None, seed=42, device=device)
    if config.get("fingerprint") != corpus.fingerprint:
        raise ValueError("checkpoint corpus fingerprint does not match --corpus")

    if args.calibrator is not None:
        cal_path = args.calibrator
    else:
        key = dp_calibrator_key(
            checkpoint_sha256=sha256_file(args.dp_checkpoint),
            corpus_fingerprint=corpus.fingerprint,
            coord_layer=args.coord_layer,
            center_crops=args.center_crops,
            seed=20261226,
        )
        cal_path = default_calibrator_path(
            args.out_dir, coord_layer=args.coord_layer, calibrator_key=key
        )
    calibrator = load_or_fit_dp_calibrator(
        model,
        corpus,
        checkpoint_path=args.dp_checkpoint,
        cache_path=cal_path,
        coord_layer=args.coord_layer,
        center_crops=args.center_crops,
        seed=20261226,
        device=device,
    )

    cfg = SegmentationConfig(
        coord_layer=args.coord_layer,
        split_penalty=args.split_penalty,
        short_segment_penalty=args.short_penalty,
    )

    preview_indices = _select_diverse_val_indices(corpus, args.n_preview_charts)
    table_all = corpus.table("val")
    val_keep = ((table_all.source == "iidx_dp") & table_all.level.isin([10, 11, 12])).to_numpy(dtype=bool, na_value=False)
    val_indices = corpus.chart_indices("val")[val_keep]
    val_rows = table_all[val_keep].reset_index(drop=True)
    idx_to_meta = {int(c_idx): val_rows.iloc[pos].to_dict() for pos, c_idx in enumerate(val_indices)}

    stat_pos = np.linspace(0, len(val_indices) - 1, min(len(val_indices), args.n_stat_charts), dtype=int)
    stat_indices = sorted(set(preview_indices) | {int(val_indices[p]) for p in stat_pos})

    all_segments: list[list[ChartSegment]] = []
    preview_cards: list[str] = []
    preview_set = set(preview_indices)
    rendered_by_idx: dict[int, str] = {}

    for c_idx in stat_indices:
        ev = corpus.events(c_idx)
        segs, units, feats = segment_chart(ev, model, calibrator, cfg)
        all_segments.append(segs)
        if c_idx in preview_set:
            rendered_by_idx[c_idx] = _render_chart_card(ev, idx_to_meta[c_idx], segs, units, feats)

    for c_idx in preview_indices:
        if c_idx in rendered_by_idx:
            preview_cards.append(rendered_by_idx[c_idx])

    stats = summarize_segmentation_stats(all_segments)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    legend = " ".join(
        f'<span class="badge" style="background:{col}">{name}</span>'
        for name, col in _REASON_COLORS.items()
        if name != "start"
    )
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Stage 2 DP Chart Segmentation Preview (val)</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #020617; color: #e2e8f0; margin: 20px; }}
    .summary {{ background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 14px 18px; margin-bottom: 20px; }}
    .chart-card {{ background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 22px; }}
    .chart-hdr {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
    .chart-hdr h2 {{ margin: 0; font-size: 18px; }}
    .sub {{ color: #94a3b8; font-size: 13px; font-weight: 400; }}
    .timeline {{ margin-bottom: 12px; overflow-x: auto; }}
    .seg-strip {{ display: flex; gap: 12px; overflow-x: auto; padding-bottom: 8px; align-items: flex-start; }}
    .seg-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 8px; flex: 0 0 auto; }}
    .rest-card {{ background: #0f172a; border-style: dashed; min-width: 140px; }}
    .seg-hdr {{ display: flex; align-items: center; gap: 6px; margin-bottom: 4px; font-size: 13px; }}
    .seg-meta {{ color: #cbd5e1; font-size: 11px; margin-bottom: 4px; }}
    .seg-deltas {{ color: #94a3b8; font-size: 10px; font-family: monospace; margin-bottom: 6px; }}
    .badge {{ display: inline-block; padding: 1px 6px; border-radius: 4px; color: #f8fafc; font-size: 10px; font-weight: 600; }}
    .score {{ color: #94a3b8; font-size: 11px; font-family: monospace; }}
    pre {{ background: #020617; padding: 10px; border-radius: 6px; font-size: 12px; overflow-x: auto; }}
  </style>
</head>
<body>
  <h1>Stage 2 DP Chart Segmentation Preview (<code>val</code> split)</h1>
  <div class="summary">
    <div>Split reasons: {legend}</div>
    <pre>{html.escape(json.dumps(stats, indent=2))}</pre>
  </div>
  {"".join(preview_cards)}
</body>
</html>
"""
    html_path = args.out_dir / "segmentation_preview.html"
    html_path.write_text(html_doc, encoding="utf-8")
    print(json.dumps({"html": str(html_path), "stats": stats}, indent=2))


if __name__ == "__main__":
    main()
