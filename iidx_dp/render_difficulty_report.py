"""Interactive self-contained HTML diagnostic viewer for segmented difficulty & gauge curves.

Reads exported non-test ensemble detail JSON (`*_val_details.json`) and renders:
- Per-chart actual vs. predicted `(EC, Zasa, HC, EXH)` ratings and `(HC-EC, EXH-HC)` gaps
- Synchronized physical-time tracks:
  1. Sub-unit common difficulty `d_t`, effective difficulty `d_eff`, and segment `(d_mean, d_peak)`
  2. Physical note density (`notes/s`) + `HCN` (red) vs `CN` (blue) overlays
  3. Simulated gauge trajectories `G_t(s*_g)` for `EC`, `NC`, `HC` (30% line), `EXH`
- Click-to-inspect physical-ms 16-lane SVG strips (reusing `render_passage_ms_svg`, `test` sealed).
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from iidx_dp.corpus import Corpus
from iidx_dp.dp_search_server import render_passage_ms_svg


def _select_representative_charts(charts: list[dict], max_charts: int) -> list[dict]:
    """Pick diverse charts without fabricating missing ratings as zero."""
    if max_charts <= 0 or len(charts) <= max_charts:
        return charts
    chosen_ids: set[str] = set()
    selected: list[dict] = []

    def _add(sub: list[dict], k: int) -> None:
        for ch in sub:
            if len(selected) >= max_charts or k <= 0:
                return
            if ch["chart_id"] not in chosen_ids:
                chosen_ids.add(ch["chart_id"])
                selected.append(ch)
                k -= 1

    def _has_gap_label(ch: dict) -> bool:
        labels = ch.get("labels") or {}
        return labels.get("hc") is not None and labels.get("ec") is not None

    # 1. Largest actual HC - EC gaps (early/local burst vs easy clear).
    gap_charts = [ch for ch in charts if _has_gap_label(ch)]
    _add(
        sorted(
            gap_charts,
            key=lambda c: -(
                float(c["labels"]["hc"]) - float(c["labels"]["ec"])
            ),
        ),
        max(1, max_charts // 4),
    )
    # 2. Smallest actual HC - EC gaps (ending-heavy / sustained charts).
    _add(
        sorted(
            gap_charts,
            key=lambda c: (
                float(c["labels"]["hc"]) - float(c["labels"]["ec"])
            ),
        ),
        max(1, max_charts // 5),
    )
    # 3. Highest HCN exposure charts.
    _add(
        sorted(
            charts,
            key=lambda c: -sum(float(x) for x in (c.get("hcn_lane_s") or [])),
        ),
        max(1, max_charts // 5),
    )
    # 4. Largest HC prediction errors (only charts with both label and prediction).
    error_charts = [
        ch
        for ch in charts
        if isinstance(ch.get("labels"), dict)
        and ch["labels"].get("hc") is not None
        and isinstance(ch.get("pred"), dict)
        and ch["pred"].get("hc") is not None
    ]
    _add(
        sorted(
            error_charts,
            key=lambda c: -abs(
                float(c["pred"]["hc"]) - float(c["labels"]["hc"])
            ),
        ),
        max(1, max_charts // 5),
    )
    # 5. Fill remaining evenly sorted by HC rating (only charts that have an HC label).
    by_hc = sorted(
        [
            ch
            for ch in charts
            if isinstance(ch.get("labels"), dict)
            and ch["labels"].get("hc") is not None
        ],
        key=lambda c: float(c["labels"]["hc"]),
    )
    if by_hc:
        step = max(1, len(by_hc) // max(1, max_charts - len(selected)))
        _add(by_hc[::step], max_charts - len(selected))
        _add(by_hc, max_charts - len(selected))
    # 6. Deterministic fallback without using missing labels as ratings.
    if len(selected) < max_charts:
        _add(
            sorted(charts, key=lambda c: str(c.get("chart_id", ""))),
            max_charts - len(selected),
        )
    return selected


def _validate_report_provenance(payload: dict, corpus: Corpus) -> None:
    """Validate v2 report provenance, chart identities, and timeline lengths before events()."""
    if payload.get("details_schema_version") != 2:
        raise ValueError("Unsupported difficulty details schema")
    if payload.get("corpus_fingerprint") != corpus.fingerprint:
        raise ValueError("Report corpus_fingerprint mismatch")
    prediction_split = payload.get("prediction_split")
    if prediction_split not in ("train-OOF", "val"):
        raise ValueError("Report split mismatch")
    expected_corpus_split = "train" if prediction_split == "train-OOF" else "val"
    charts = payload.get("charts")
    if not isinstance(charts, list):
        raise ValueError("Report chart identity mismatch: charts must be a list")
    if payload.get("n_charts") != len(charts):
        raise ValueError("Report chart identity mismatch: n_charts mismatch")

    seen_ids: set = set()
    for ch in charts:
        if not isinstance(ch, dict):
            raise ValueError("Report chart identity mismatch")
        chart_id = ch.get("chart_id")
        if chart_id in seen_ids:
            raise ValueError("Duplicate report chart_id")
        seen_ids.add(chart_id)

    split_indices = {
        int(idx) for idx in corpus.chart_indices(expected_corpus_split)
    }
    table = corpus.table()
    rows_by_idx: dict[int, object] = {}
    for row_idx, row in table.iterrows():
        try:
            rows_by_idx[int(row_idx)] = row
        except (TypeError, ValueError):
            continue

    required_timeline_fields = (
        "d_t",
        "d_eff",
        "fatigue",
        "subunit_start_ms",
        "subunit_end_ms",
        "n_judged",
        "duration_s",
        "hcn_lane_s",
        "cn_lane_s",
        "is_rest",
    )
    for ch in charts:
        if ch.get("split") != expected_corpus_split:
            raise ValueError("Report split mismatch")
        try:
            chart_idx_raw = ch.get("chart_idx")
            if isinstance(chart_idx_raw, bool):
                raise ValueError
            chart_idx = int(chart_idx_raw)
        except (TypeError, ValueError):
            raise ValueError("Report chart identity mismatch") from None
        if chart_idx not in split_indices:
            raise ValueError("Report chart identity mismatch")
        row = rows_by_idx.get(chart_idx)
        if row is None:
            raise ValueError("Report chart identity mismatch")
        try:
            level_matches = int(row["level"]) == int(ch.get("level"))
        except (TypeError, ValueError):
            level_matches = False
        if (
            str(row["chart_id"]) != str(ch.get("chart_id"))
            or str(row["song_group_id"]) != str(ch.get("song_group_id"))
            or not level_matches
            or str(row["split"]) != expected_corpus_split
        ):
            raise ValueError("Report chart identity mismatch")

        d_t = ch.get("d_t")
        if d_t is None:
            raise ValueError("Report requires subunit difficulty curves")
        if not isinstance(d_t, (list, tuple)):
            raise ValueError("Report timeline length mismatch")
        timeline_len = len(d_t)
        for field in required_timeline_fields:
            value = ch.get(field)
            if not isinstance(value, (list, tuple)) or len(value) != timeline_len:
                raise ValueError("Report timeline length mismatch")
        trajectories = ch.get("trajectories")
        if trajectories is not None:
            if not isinstance(trajectories, dict):
                raise ValueError("Report timeline length mismatch")
            for values in trajectories.values():
                if values is None:
                    continue
                if not isinstance(values, (list, tuple)) or len(values) != timeline_len:
                    raise ValueError("Report timeline length mismatch")


def build_difficulty_report_html(
    details_json_path: str | Path,
    corpus_dir: str | Path,
    output_html_path: str | Path,
    *,
    max_charts: int = 30,
    title: str = "DP12 Segmented Common Difficulty & Gauge Trajectory Viewer",
) -> Path:
    """Render an interactive self-contained HTML viewer (strictly non-test charts)."""
    payload = json.loads(Path(details_json_path).read_text(encoding="utf-8"))
    corpus = Corpus.open(corpus_dir, allow_test=False)
    _validate_report_provenance(payload, corpus)
    all_charts = payload["charts"]

    selected = _select_representative_charts(all_charts, max_charts=max_charts)

    rendered_charts: list[dict] = []
    for ch in selected:
        ev = corpus.events(int(ch["chart_idx"]))
        seg_svgs: list[str] = []
        for seg in ch["segments"]:
            if seg["is_rest"] or seg["end_ms"] <= seg["start_ms"]:
                seg_svgs.append('<div class="muted">Rest segment (no notes)</div>')
            else:
                seg_svgs.append(
                    render_passage_ms_svg(
                        ev,
                        float(seg["start_ms"]),
                        float(seg["end_ms"]),
                        start_beat=float(seg["start_beat"]),
                        end_beat=float(seg["end_beat"]),
                        px_per_sec=56.0,
                    )
                )
        rendered_charts.append({**ch, "segment_svgs": seg_svgs})

    data_json = json.dumps(rendered_charts).replace("</", "<\\/")
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; background: #0f131a; color: #e6edf3; }}
  header {{ padding: 14px 20px; background: #161b22; border-bottom: 1px solid #2b3240; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }}
  select {{ background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 6px 10px; font-size: 14px; min-width: 340px; }}
  .stats {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 13px; }}
  .pill {{ background: #21262d; padding: 4px 10px; border-radius: 6px; border: 1px solid #30363d; }}
  .main {{ display: grid; grid-template-columns: 1fr 340px; gap: 16px; padding: 16px 20px; }}
  .panel {{ background: #161b22; border: 1px solid #2b3240; border-radius: 8px; padding: 14px; }}
  .track-title {{ font-size: 12px; color: #8b949e; margin: 8px 0 4px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }}
  svg.plot {{ width: 100%; height: auto; display: block; background: #0d1117; border-radius: 6px; }}
  .seg-list {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
  .seg-btn {{ background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 5px; padding: 4px 8px; cursor: pointer; font-size: 12px; }}
  .seg-btn.active {{ background: #1f6feb; border-color: #58a6ff; }}
  .seg-btn.rest {{ opacity: 0.55; }}
  .svg-box {{ max-height: 680px; overflow-y: auto; background: #0d1117; border-radius: 6px; padding: 8px; text-align: center; }}
  .muted {{ color: #8b949e; font-size: 13px; padding: 20px; }}
</style>
</head>
<body>
<header>
  <strong>{html.escape(title)}</strong>
  <select id="chartSelect"></select>
  <div id="statsBar" class="stats"></div>
</header>
<div class="main">
  <div class="panel">
    <div class="track-title">1. Segment Common Difficulty (d_t cyan, d_eff orange dashed, segment mean green)</div>
    <svg id="diffPlot" class="plot" viewBox="0 0 920 190"></svg>
    <div class="track-title">2. Physical Density (notes/s gray) &amp; HCN (red) / CN (blue) Exposure</div>
    <svg id="loadPlot" class="plot" viewBox="0 0 920 130"></svg>
    <div class="track-title">3. Simulated Gauge Trajectories G_t(s*_g): EC (green), NC (blue), HC (orange, 30% line), EXH (red)</div>
    <svg id="gaugePlot" class="plot" viewBox="0 0 920 200"></svg>
    <div class="track-title">Click a Segment to Inspect Chart Strip</div>
    <div id="segButtons" class="seg-list"></div>
  </div>
  <div class="panel">
    <div id="segInfo" class="track-title">Segment Detail</div>
    <div id="svgBox" class="svg-box"></div>
  </div>
</div>
<script>
const CHARTS = {data_json};
const sel = document.getElementById("chartSelect");
CHARTS.forEach((c, idx) => {{
  const opt = document.createElement("option");
  const labels = c.labels || {{}};
  const hc = labels.hc != null ? labels.hc.toFixed(2) : "?";
  const ec = labels.ec != null ? labels.ec.toFixed(2) : "?";
  const predHc = (c.pred && c.pred.hc != null) ? c.pred.hc.toFixed(2) : "?";
  opt.value = idx;
  opt.textContent = `${{c.title}} [${{c.diftype}}] (HC ${{hc}} vs ${{predHc}} | EC ${{ec}})`;
  sel.appendChild(opt);
}});

function fmt(v, d=2) {{ return v == null ? "N/A" : Number(v).toFixed(d); }}
function linePath(xs, ys) {{
  return xs.map((x, i) => (i === 0 ? "M" : "L") + x.toFixed(1) + "," + ys[i].toFixed(1)).join(" ");
}}

function renderChart(idx) {{
  const c = CHARTS[idx];
  const l = c.labels || {{}}, p = c.pred || {{}};
  const gapTrue = (l.hc != null && l.ec != null) ? (l.hc - l.ec) : null;
  const gapPred = p.hc - p.ec;
  const exhTrue = (l.exh != null && l.hc != null) ? (l.exh - l.hc) : null;
  const exhPred = p.exh - p.hc;
  document.getElementById("statsBar").innerHTML = `
    <span class="pill">EC: <b>${{fmt(p.ec)}}</b> (true ${{fmt(l.ec)}})</span>
    <span class="pill">Zasa: <b>${{fmt(p.zasa,3)}}</b> (true ${{fmt(l.zasa,2)}})</span>
    <span class="pill">HC: <b>${{fmt(p.hc)}}</b> (true ${{fmt(l.hc)}})</span>
    <span class="pill">EXH: <b>${{fmt(p.exh)}}</b> (true ${{fmt(l.exh)}})</span>
    <span class="pill">HC-EC: <b>${{fmt(gapPred)}}</b> (true ${{fmt(gapTrue)}})</span>
    <span class="pill">EXH-HC: <b>${{fmt(exhPred)}}</b> (true ${{fmt(exhTrue)}})</span>
  `;

  const W = 920, padL = 42, padR = 14, padT = 12, padB = 22;
  const maxMs = Math.max(...c.subunit_end_ms, 1000);
  const tx = (ms) => padL + (ms / maxMs) * (W - padL - padR);
  const midX = c.subunit_start_ms.map((s, i) => tx(0.5 * (s + c.subunit_end_ms[i])));

  function segBands(H) {{
    return c.segments.map((s, k) => {{
      const x0 = tx(s.start_ms), x1 = tx(s.end_ms);
      const fill = s.is_rest ? "#1c2128" : (k % 2 === 0 ? "#11161f" : "#151c27");
      return `<rect x="${{x0.toFixed(1)}}" y="${{padT}}" width="${{Math.max(1, x1-x0).toFixed(1)}}" height="${{H-padT-padB}}" fill="${{fill}}" />`;
    }}).join("");
  }}

  // 1. Common Difficulty Plot
  const H1 = 190;
  const activeD = c.d_eff.filter((_, i) => !c.is_rest[i]);
  const dMin = Math.min(2, ...activeD) - 0.5;
  const dMax = Math.max(13, ...activeD) + 0.5;
  const ty1 = (v) => padT + (1 - (v - dMin) / (dMax - dMin)) * (H1 - padT - padB);
  const dPts = [], deffPts = [];
  c.d_t.forEach((v, i) => {{
    if (!c.is_rest[i]) {{
      dPts.push([midX[i], ty1(v)]);
      deffPts.push([midX[i], ty1(c.d_eff[i])]);
    }}
  }});
  const segLines = (c.segment_rollup || []).map((r, k) => {{
    if (r.is_rest || !isFinite(r.d_mean)) return "";
    const s = c.segments[k];
    const x0 = tx(s.start_ms), x1 = tx(s.end_ms), ym = ty1(r.d_mean);
    return `<line x1="${{x0.toFixed(1)}}" y1="${{ym.toFixed(1)}}" x2="${{x1.toFixed(1)}}" y2="${{ym.toFixed(1)}}" stroke="#3fb950" stroke-width="2.5" opacity="0.85" />`;
  }}).join("");
  const grid1 = [4, 8, 12].filter(v => v >= dMin && v <= dMax).map(v =>
    `<line x1="${{padL}}" y1="${{ty1(v).toFixed(1)}}" x2="${{W-padR}}" y2="${{ty1(v).toFixed(1)}}" stroke="#2b3240" stroke-dasharray="3,3" />
     <text x="6" y="${{(ty1(v)+4).toFixed(1)}}" fill="#8b949e" font-size="10">${{v}}</text>`
  ).join("");
  document.getElementById("diffPlot").innerHTML =
    segBands(H1) + grid1 + segLines +
    `<path d="${{linePath(dPts.map(p=>p[0]), dPts.map(p=>p[1]))}}" fill="none" stroke="#58a6ff" stroke-width="1.8" />` +
    `<path d="${{linePath(deffPts.map(p=>p[0]), deffPts.map(p=>p[1]))}}" fill="none" stroke="#f0883e" stroke-width="1.5" stroke-dasharray="4,3" />`;

  // 2. Physical Load + HCN/CN
  const H2 = 130;
  const nps = c.n_judged.map((n, i) => n / Math.max(c.duration_s[i], 0.25));
  const maxNps = Math.max(20, ...nps);
  const ty2 = (v) => padT + (1 - v / maxNps) * (H2 - padT - padB);
  const bars2 = nps.map((v, i) => {{
    const x0 = tx(c.subunit_start_ms[i]), x1 = tx(c.subunit_end_ms[i]);
    const h = (H2 - padB) - ty2(v);
    const hcnFill = c.hcn_lane_s[i] > 0.05 ? "#f85149" : (c.cn_lane_s[i] > 0.05 ? "#388bfd" : "#484f58");
    return `<rect x="${{x0.toFixed(1)}}" y="${{ty2(v).toFixed(1)}}" width="${{Math.max(1, x1-x0-0.5).toFixed(1)}}" height="${{Math.max(0, h).toFixed(1)}}" fill="${{hcnFill}}" opacity="0.8" />`;
  }}).join("");
  document.getElementById("loadPlot").innerHTML =
    segBands(H2) + bars2 +
    `<text x="6" y="${{padT+10}}" fill="#8b949e" font-size="10">${{maxNps.toFixed(0)}}/s</text>`;

  // 3. Simulated Gauge Trajectories
  const H3 = 200;
  const ty3 = (v) => padT + (1 - Math.max(-5, Math.min(102, v)) / 105) * (H3 - padT - padB);
  const refLines = [
    [80, "#3fb950", "80%"], [30, "#f0883e", "30%"], [0, "#f85149", "0%"]
  ].map(([v, col, lbl]) =>
    `<line x1="${{padL}}" y1="${{ty3(v).toFixed(1)}}" x2="${{W-padR}}" y2="${{ty3(v).toFixed(1)}}" stroke="${{col}}" stroke-dasharray="3,3" opacity="0.6" />
     <text x="6" y="${{(ty3(v)+4).toFixed(1)}}" fill="${{col}}" font-size="10">${{lbl}}</text>`
  ).join("");
  let trajPaths = "";
  if (c.trajectories) {{
    const colors = {{ ec: "#3fb950", nc: "#58a6ff", hc: "#f0883e", exh: "#f85149" }};
    for (const [g, col] of Object.entries(colors)) {{
      const arr = c.trajectories[g];
      if (!arr) continue;
      trajPaths += `<path d="${{linePath(midX, arr.map(ty3))}}" fill="none" stroke="${{col}}" stroke-width="1.8" />`;
    }}
  }}
  document.getElementById("gaugePlot").innerHTML = segBands(H3) + refLines + trajPaths;

  // Segment buttons
  const btnBox = document.getElementById("segButtons");
  btnBox.innerHTML = "";
  let firstActive = 0;
  c.segments.forEach((s, k) => {{
    const r = (c.segment_rollup || [])[k];
    const btn = document.createElement("button");
    btn.className = "seg-btn" + (s.is_rest ? " rest" : "");
    const dStr = (r && !r.is_rest && isFinite(r.d_mean)) ? ` d=${{r.d_mean.toFixed(1)}} (pk ${{r.d_peak.toFixed(1)}})` : " REST";
    btn.textContent = `#${{k}} [${{s.split_reason}}]${{dStr}}`;
    btn.onclick = () => selectSegment(c, k);
    btnBox.appendChild(btn);
    if (!s.is_rest && firstActive === 0 && k > 0 && c.segments[0].is_rest) firstActive = k;
  }});
  if (!c.segments || c.segments.length === 0) {{
    document.getElementById("segInfo").textContent = "No active segments";
    document.getElementById("svgBox").innerHTML = "";
    return;
  }}
  selectSegment(c, firstActive);
}}

function selectSegment(c, k) {{
  if (!c.segments || !c.segments[k]) return;
  document.querySelectorAll(".seg-btn").forEach((b, i) => b.classList.toggle("active", i === k));
  const s = c.segments[k];
  const r = (c.segment_rollup || [])[k];
  const dur = ((s.end_ms - s.start_ms) / 1000).toFixed(1);
  const dInfo = (r && !r.is_rest && isFinite(r.d_mean))
    ? `d_mean=${{r.d_mean.toFixed(2)}}, d_peak=${{r.d_peak.toFixed(2)}}, d_p90=${{r.d_p90.toFixed(2)}}`
    : "REST";
  document.getElementById("segInfo").textContent =
    `Segment #${{k}} (${{dur}}s, BPM ${{s.eff_bpm.toFixed(0)}}, ${{s.split_reason}}) — ${{dInfo}}`;
  document.getElementById("svgBox").innerHTML = c.segment_svgs[k] || "";
}}

sel.onchange = () => renderChart(Number(sel.value));
if (CHARTS.length > 0) renderChart(0);
</script>
</body>
</html>
"""
    out = Path(output_html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render interactive segmented difficulty HTML report.")
    parser.add_argument("--details-json", required=True)
    parser.add_argument("--corpus", default="data/v1_dp10_dp12_bms_ereter_20261223")
    parser.add_argument("--out-html", required=True)
    parser.add_argument("--max-charts", type=int, default=30)
    args = parser.parse_args(argv)
    out = build_difficulty_report_html(
        args.details_json, args.corpus, args.out_html, max_charts=args.max_charts
    )
    print(f"Rendered HTML diagnostic report to {out}")


if __name__ == "__main__":
    main()
