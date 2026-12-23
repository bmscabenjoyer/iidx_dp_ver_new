"""Offline parser for manually saved Ereter HTML pages (zero network access).

Supports the five aggregate HTML pages:
  - IIDX ratings:  https://ereter.net/iidxsongs/analytics/perlevel/
  - IIDX stats:    https://ereter.net/iidxsongs/stat/level/{10,11,12}/
  - DPBMS ratings: https://ereter.net/bmssongs/dpbms/analytics/perlevel/

Handles browser-saved HTML quirks (UTF-8 BOM, cloned sticky-header tables,
spacer rows, non-breaking spaces, relative/absolute links) and preserves
full-precision `sort-value` ratings, analytics counts, `MAXCL` lamp label +
numeric code, and DPBMS clear-rate tooltip percentages.

Usage:
    python3 -m iidx_dp.parse_ereter \\
        --ereter-dir data/ereter_manual_YYYYMMDD \\
        --out data/ereter_parsed_YYYYMMDD
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlparse

import pandas as pd

ERETER_RATINGS_URL = "https://ereter.net/iidxsongs/analytics/perlevel/"
ERETER_STATS_URL_TEMPLATE = "https://ereter.net/iidxsongs/stat/level/{level}/"
ERETER_DPBMS_URL = "https://ereter.net/bmssongs/dpbms/analytics/perlevel/"

EXPECTED_RATINGS_HEADERS = [
    "☆",
    "Title",
    "EC diff",
    "HC diff",
    "EXH diff",
    "EC count",
    "HC count",
    "EXH count",
]
EXPECTED_STATS_HEADERS = [
    "☆",
    "Title",
    "FC",
    "EXH",
    "HC",
    "EC",
    "AAA",
    "AA",
    "A",
    "MAXSC",
    "MAXCL",
]
EXPECTED_DPBMS_HEADERS = [
    "★",
    "Title",
    "IR",
    "EC diff",
    "HC diff",
    "EC count",
    "HC count",
]

TITLE_DIFF_RE = re.compile(r"^(.*?)\s*\((NORMAL|HYPER|ANOTHER|LEGGENDARIA)\)$")
BMS_RANKING_RE = re.compile(r"/bmsranking/(\d+)/?")
IIDX_RANKING_RE = re.compile(r"/iidxranking/(\d+)/?")

IIDX_INT_COLUMNS = (
    "level",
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
)
IIDX_FLOAT_COLUMNS = (
    "iidx_rating_stat",
    "iidx_rating_ec",
    "iidx_rating_hc",
    "iidx_rating_exh",
    "iidx_max_score_pct",
)
IIDX_STRING_COLUMNS = (
    "ereter_url",
    "title",
    "diftype",
    "iidx_max_clear_label",
)
IIDX_OUTPUT_COLUMNS = (
    "ereter_url",
    "ereter_id",
    "title",
    "diftype",
    "level",
    "iidx_rating_stat",
    "iidx_rating_ec",
    "iidx_rating_hc",
    "iidx_rating_exh",
    "iidx_analytics_count_ec",
    "iidx_analytics_count_hc",
    "iidx_analytics_count_exh",
    "iidx_count_fc",
    "iidx_count_exh",
    "iidx_count_hc",
    "iidx_count_ec",
    "iidx_count_aaa",
    "iidx_count_aa",
    "iidx_count_a",
    "iidx_max_score_pct",
    "iidx_max_clear_label",
    "iidx_max_clear_code",
)

DPBMS_OUTPUT_COLUMNS = (
    "ereter_url",
    "ereter_bmsid",
    "delta_level",
    "title",
    "ereter_ir_url",
    "bms_rating_ec",
    "bms_rating_hc",
    "bms_count_ec",
    "bms_count_hc",
    "bms_rate_ec_pct",
    "bms_rate_hc_pct",
)


class _AllTablesParser(HTMLParser):
    """Collect headers and body rows from every top-level <table> in an HTML page.

    Browser-saved snapshots often include cloned sticky-header tables before or
    after the real data table; callers pick the first matching table with rows.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[tuple[list[str], list[list[dict]]]] = []
        self.table_depth = 0
        self.in_thead = False
        self.in_tbody = False
        self.in_row = False
        self.in_cell = False
        self.cell_tag = ""
        self.cell_text: list[str] = []
        self.cell_attrs: dict[str, str] = {}
        self.cell_href: str | None = None
        self.headers: list[str] = []
        self.rows: list[list[dict]] = []
        self.current_row: list[dict] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        if tag == "table":
            self.table_depth += 1
            if self.table_depth == 1:
                self.headers = []
                self.rows = []
                self.in_thead = False
                self.in_tbody = False
                self.in_row = False
                self.in_cell = False
            return
        if self.table_depth != 1:
            return
        if tag == "thead":
            self.in_thead = True
        elif tag == "tbody":
            self.in_tbody = True
        elif tag == "tr":
            self.in_row = True
            self.current_row = []
        elif tag in ("th", "td") and self.in_row:
            self.in_cell = True
            self.cell_tag = tag
            self.cell_text = []
            self.cell_attrs = attr_map
            self.cell_href = None
        elif tag == "a" and self.in_cell and self.cell_href is None and "href" in attr_map:
            self.cell_href = attr_map["href"]

    def handle_data(self, data: str) -> None:
        if self.in_cell and self.table_depth == 1:
            self.cell_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "table" and self.table_depth > 0:
            if self.table_depth == 1:
                self.tables.append((self.headers, self.rows))
            self.table_depth -= 1
            return
        if self.table_depth != 1:
            return
        if tag == "thead":
            self.in_thead = False
        elif tag == "tbody":
            self.in_tbody = False
        elif tag in ("th", "td") and self.in_cell and tag == self.cell_tag:
            text = re.sub(r"\s+", " ", "".join(self.cell_text)).strip()
            self.current_row.append(
                {"text": text, "attrs": self.cell_attrs, "href": self.cell_href}
            )
            self.in_cell = False
        elif tag == "tr" and self.in_row:
            self.in_row = False
            if not self.current_row:
                return
            if self.in_thead and not self.headers:
                self.headers = [cell["text"] for cell in self.current_row]
            elif self.in_tbody or (not self.in_thead and self.headers):
                if len(self.current_row) == 1 and "colspan" in self.current_row[0]["attrs"]:
                    return
                self.rows.append(self.current_row)


def _find_table(
    html: str,
    expected_headers: list[str],
    source_name: str,
) -> list[list[dict]]:
    parser = _AllTablesParser()
    parser.feed(html)
    seen_headers: list[list[str]] = []
    for headers, rows in parser.tables:
        if headers == expected_headers and rows:
            return rows
        if headers:
            seen_headers.append(headers)
    raise ValueError(
        f"Could not find table with headers {expected_headers!r} and data rows in {source_name} "
        f"(saw headers: {seen_headers!r})"
    )


def _parse_optional_float(raw: str, *, context: str) -> float:
    text = raw.strip()
    if text in ("", "-", "—", "★-", "☆-"):
        return float("nan")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if match is None:
        raise ValueError(f"Unrecognised float for {context}: {raw!r}")
    return float(match.group())


def _parse_optional_int(raw: str, *, context: str) -> int | None:
    text = raw.strip().replace(",", "")
    if text in ("", "-", "—"):
        return None
    if not text.lstrip("+-").isdigit():
        raise ValueError(f"Unrecognised integer for {context}: {raw!r}")
    return int(text)


def _parse_title_diff(raw_title: str) -> tuple[str, str]:
    text = raw_title.strip()
    match = TITLE_DIFF_RE.match(text)
    if match is None:
        raise ValueError(f"Unrecognised IIDX title/difficulty format: {raw_title!r}")
    return match.group(1).strip(), match.group(2)


def _parse_iidx_id(url: str) -> int:
    match = IIDX_RANKING_RE.search(url)
    if match is None:
        raise ValueError(f"Unexpected Ereter IIDX ranking URL: {url!r}")
    return int(match.group(1))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_html(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    return raw.decode("utf-8-sig"), _sha256_bytes(raw)


def parse_ereter_ratings_html(
    html: str,
    base_url: str = ERETER_RATINGS_URL,
) -> dict[str, dict]:
    """Parse Ereter IIDX analytics/perlevel HTML keyed by canonical Ereter URL."""
    rows = _find_table(html, EXPECTED_RATINGS_HEADERS, "ratings.html")
    records: dict[str, dict] = {}
    for row in rows:
        if len(row) != len(EXPECTED_RATINGS_HEADERS):
            raise ValueError(f"Unexpected ratings.html row width: {len(row)}")
        href = row[1]["href"]
        if not href:
            raise ValueError(f"Missing Ereter chart link for {row[1]['text']!r}")
        url = urljoin(base_url, href)
        ereter_id = _parse_iidx_id(url)
        if url in records:
            raise ValueError(f"Duplicate Ereter URL in ratings.html: {url}")
        title, diftype = _parse_title_diff(row[1]["text"])
        records[url] = {
            "ereter_url": url,
            "ereter_id": ereter_id,
            "title": title,
            "diftype": diftype,
            "iidx_rating_stat": _parse_optional_float(
                row[0]["attrs"].get("sort-value") or row[0]["text"], context="rating_stat"
            ),
            "iidx_rating_ec": _parse_optional_float(
                row[2]["attrs"].get("sort-value") or row[2]["text"], context="rating_ec"
            ),
            "iidx_rating_hc": _parse_optional_float(
                row[3]["attrs"].get("sort-value") or row[3]["text"], context="rating_hc"
            ),
            "iidx_rating_exh": _parse_optional_float(
                row[4]["attrs"].get("sort-value") or row[4]["text"], context="rating_exh"
            ),
            "iidx_analytics_count_ec": _parse_optional_int(row[5]["text"], context="analytics_ec"),
            "iidx_analytics_count_hc": _parse_optional_int(row[6]["text"], context="analytics_hc"),
            "iidx_analytics_count_exh": _parse_optional_int(row[7]["text"], context="analytics_exh"),
        }
    return records


def parse_ereter_stats_html(html: str, level: int) -> dict[str, dict]:
    """Parse Ereter IIDX stat/level/{level} HTML keyed by canonical Ereter URL."""
    source_name = f"stats_{level}.html"
    rows = _find_table(html, EXPECTED_STATS_HEADERS, source_name)
    base_url = ERETER_STATS_URL_TEMPLATE.format(level=level)
    records: dict[str, dict] = {}
    for row in rows:
        if len(row) != len(EXPECTED_STATS_HEADERS):
            raise ValueError(f"Unexpected {source_name} row width: {len(row)}")
        href = row[1]["href"]
        if not href:
            raise ValueError(f"Missing Ereter chart link for {row[1]['text']!r}")
        url = urljoin(base_url, href)
        ereter_id = _parse_iidx_id(url)
        if url in records:
            raise ValueError(f"Duplicate Ereter URL in {source_name}: {url}")
        title, diftype = _parse_title_diff(row[1]["text"])
        max_sc_raw = row[9]["attrs"].get("sort-value") or row[9]["text"]
        max_cl_code_raw = row[10]["attrs"].get("sort-value", "")
        records[url] = {
            "ereter_url": url,
            "ereter_id": ereter_id,
            "title": title,
            "diftype": diftype,
            "level": level,
            "iidx_count_fc": _parse_optional_int(row[2]["text"], context="count_fc"),
            "iidx_count_exh": _parse_optional_int(row[3]["text"], context="count_exh"),
            "iidx_count_hc": _parse_optional_int(row[4]["text"], context="count_hc"),
            "iidx_count_ec": _parse_optional_int(row[5]["text"], context="count_ec"),
            "iidx_count_aaa": _parse_optional_int(row[6]["text"], context="count_aaa"),
            "iidx_count_aa": _parse_optional_int(row[7]["text"], context="count_aa"),
            "iidx_count_a": _parse_optional_int(row[8]["text"], context="count_a"),
            "iidx_max_score_pct": _parse_optional_float(max_sc_raw, context="max_score_pct"),
            "iidx_max_clear_label": row[10]["text"].strip(),
            "iidx_max_clear_code": _parse_optional_int(max_cl_code_raw, context="max_clear_code"),
        }
    return records


def parse_ereter_dpbms_html(
    html: str,
    base_url: str = ERETER_DPBMS_URL,
) -> list[dict]:
    """Parse Ereter DPBMS analytics/perlevel HTML preserving sort-value and tooltip rates."""
    rows = _find_table(html, EXPECTED_DPBMS_HEADERS, "dpbms_perlevel.html")
    records: list[dict] = []
    seen_ids: set[int] = set()
    for row in rows:
        if len(row) != len(EXPECTED_DPBMS_HEADERS):
            raise ValueError(f"Unexpected DPBMS row width: {len(row)}")
        level_match = re.fullmatch(r"★(\d+)", row[0]["text"])
        if level_match is None:
            raise ValueError(f"Unrecognised DPBMS level cell: {row[0]['text']!r}")
        title_href = row[1]["href"]
        ir_href = row[2]["href"]
        if not title_href or not ir_href:
            raise ValueError(f"Missing ranking or IR link for {row[1]['text']!r}")
        ranking_match = BMS_RANKING_RE.search(title_href)
        ir_id = parse_qs(urlparse(ir_href).query).get("bmsid", [None])[0]
        if ranking_match is None or ir_id is None or ranking_match.group(1) != str(ir_id):
            raise ValueError(f"Conflicting Ereter/LR2IR identity for {row[1]['text']!r}")
        bmsid = int(ranking_match.group(1))
        if bmsid in seen_ids:
            raise ValueError(f"Duplicate Ereter BMS ID: {bmsid}")
        seen_ids.add(bmsid)

        ec_rate_raw = row[5]["attrs"].get("title", "").strip()
        hc_rate_raw = row[6]["attrs"].get("title", "").strip()
        if ec_rate_raw and re.fullmatch(r"[-+]?\d+(?:\.\d+)?%", ec_rate_raw) is None:
            raise ValueError(f"Unexpected EC rate tooltip: {ec_rate_raw!r}")
        if hc_rate_raw and re.fullmatch(r"[-+]?\d+(?:\.\d+)?%", hc_rate_raw) is None:
            raise ValueError(f"Unexpected HC rate tooltip: {hc_rate_raw!r}")

        records.append(
            {
                "ereter_url": urljoin(base_url, title_href),
                "ereter_bmsid": bmsid,
                "delta_level": int(level_match.group(1)),
                "title": row[1]["text"],
                "ereter_ir_url": ir_href,
                "bms_rating_ec": _parse_optional_float(
                    row[3]["attrs"].get("sort-value") or row[3]["text"], context="bms_rating_ec"
                ),
                "bms_rating_hc": _parse_optional_float(
                    row[4]["attrs"].get("sort-value") or row[4]["text"], context="bms_rating_hc"
                ),
                "bms_count_ec": _parse_optional_int(row[5]["text"], context="bms_count_ec"),
                "bms_count_hc": _parse_optional_int(row[6]["text"], context="bms_count_hc"),
                "bms_rate_ec_pct": _parse_optional_float(ec_rate_raw, context="bms_rate_ec_pct"),
                "bms_rate_hc_pct": _parse_optional_float(hc_rate_raw, context="bms_rate_hc_pct"),
            }
        )
    return records


def _build_iidx_dataframe(
    ratings_map: dict[str, dict],
    stats_map: dict[str, dict],
) -> pd.DataFrame:
    all_urls = sorted(set(ratings_map) | set(stats_map))
    merged: list[dict] = []
    for url in all_urls:
        rec: dict = {col: None for col in IIDX_OUTPUT_COLUMNS}
        for col in IIDX_FLOAT_COLUMNS:
            rec[col] = float("nan")
        for col in IIDX_STRING_COLUMNS:
            rec[col] = ""
        if url in stats_map:
            rec.update(stats_map[url])
        if url in ratings_map:
            r = ratings_map[url]
            # Prefer stats-page identity when both pages exist; otherwise keep ratings identity.
            for k, v in r.items():
                if k in ("title", "diftype") and rec[k]:
                    continue
                rec[k] = v
        merged.append(rec)

    df = pd.DataFrame(merged, columns=list(IIDX_OUTPUT_COLUMNS))
    for col in IIDX_STRING_COLUMNS:
        df[col] = df[col].astype("string").fillna("")
    df["ereter_id"] = pd.array(df["ereter_id"], dtype="Int64")
    for col in IIDX_INT_COLUMNS:
        df[col] = pd.array(df[col], dtype="Int64")
    df["iidx_max_clear_code"] = pd.array(df["iidx_max_clear_code"], dtype="Int8")
    for col in IIDX_FLOAT_COLUMNS:
        df[col] = df[col].astype("float64")
    return df


def _build_dpbms_dataframe(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=list(DPBMS_OUTPUT_COLUMNS))
    for col in ("ereter_url", "title", "ereter_ir_url"):
        df[col] = df[col].astype("string").fillna("")
    for col in ("ereter_bmsid", "delta_level", "bms_count_ec", "bms_count_hc"):
        df[col] = pd.array(df[col], dtype="Int64")
    for col in ("bms_rating_ec", "bms_rating_hc", "bms_rate_ec_pct", "bms_rate_hc_pct"):
        df[col] = df[col].astype("float64")
    return df


def parse_directory(
    out_dir: Path,
    *,
    ratings_path: Path | None = None,
    stats_paths: dict[int, Path] | None = None,
    dpbms_path: Path | None = None,
) -> dict:
    """Parse any supplied Ereter HTML snapshots and write Parquet/CSV + report."""
    stats_paths = stats_paths or {}
    if ratings_path is None and not stats_paths and dpbms_path is None:
        raise ValueError("Provide at least one HTML file to parse")

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "parsed_at": datetime.now(timezone.utc).isoformat(),
        "network_requests": 0,
        "inputs": {},
        "outputs": {},
    }

    ratings_map: dict[str, dict] = {}
    stats_map: dict[str, dict] = {}
    if ratings_path is not None:
        html, digest = _read_html(ratings_path)
        ratings_map = parse_ereter_ratings_html(html)
        report["inputs"]["ratings.html"] = {
            "path": str(ratings_path),
            "sha256": digest,
            "rows": len(ratings_map),
        }

    for level in sorted(stats_paths):
        path = stats_paths[level]
        html, digest = _read_html(path)
        parsed = parse_ereter_stats_html(html, level)
        overlap = set(stats_map) & set(parsed)
        if overlap:
            raise ValueError(f"Duplicate Ereter URLs across stats levels: {len(overlap)}")
        stats_map.update(parsed)
        report["inputs"][f"stats_{level}.html"] = {
            "path": str(path),
            "sha256": digest,
            "rows": len(parsed),
        }

    if ratings_map or stats_map:
        df_iidx = _build_iidx_dataframe(ratings_map, stats_map)
        parquet_out = out_dir / "ereter_iidx.parquet"
        csv_out = out_dir / "ereter_iidx.csv"
        df_iidx.to_parquet(parquet_out, index=False)
        df_iidx.to_csv(csv_out, index=False)
        report["outputs"]["iidx"] = {
            "rows": len(df_iidx),
            "rated_rows": int(df_iidx["iidx_rating_ec"].notna().sum()),
            "with_stats_rows": int(df_iidx["iidx_count_ec"].notna().sum()),
            "with_max_clear_code": int(df_iidx["iidx_max_clear_code"].notna().sum()),
            "parquet": str(parquet_out),
            "csv": str(csv_out),
        }

    if dpbms_path is not None:
        html, digest = _read_html(dpbms_path)
        records = parse_ereter_dpbms_html(html)
        df_bms = _build_dpbms_dataframe(records)
        parquet_out = out_dir / "ereter_dpbms.parquet"
        csv_out = out_dir / "ereter_dpbms.csv"
        df_bms.to_parquet(parquet_out, index=False)
        df_bms.to_csv(csv_out, index=False)
        report["inputs"]["dpbms_perlevel.html"] = {
            "path": str(dpbms_path),
            "sha256": digest,
            "rows": len(records),
        }
        report["outputs"]["dpbms"] = {
            "rows": len(df_bms),
            "rated_rows": int(df_bms["bms_rating_ec"].notna().sum()),
            "with_ec_rate_pct": int(df_bms["bms_rate_ec_pct"].notna().sum()),
            "parquet": str(parquet_out),
            "csv": str(csv_out),
        }

    report_path = out_dir / "parse_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _auto_discover(ereter_dir: Path) -> tuple[Path | None, dict[int, Path], Path | None]:
    def _first(*names: str) -> Path | None:
        for name in names:
            candidate = ereter_dir / name
            if candidate.is_file():
                return candidate
        return None

    ratings_path = _first("ratings.html", "ratings.htm")
    stats_paths: dict[int, Path] = {}
    for level in (10, 11, 12):
        candidate = _first(f"stats_{level}.html", f"stats_{level}.htm")
        if candidate is not None:
            stats_paths[level] = candidate
    dpbms_path = _first(
        "dpbms_perlevel.html",
        "dpbms_perlevel.htm",
        "perlevel.html",
        "perlevel.htm",
    )
    return ratings_path, stats_paths, dpbms_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ereter-dir", type=Path, help="Directory with saved Ereter HTML files")
    parser.add_argument("--ratings", type=Path, help="Saved ratings.html (analytics/perlevel)")
    parser.add_argument("--stats-10", type=Path, help="Saved stats_10.html")
    parser.add_argument("--stats-11", type=Path, help="Saved stats_11.html")
    parser.add_argument("--stats-12", type=Path, help="Saved stats_12.html")
    parser.add_argument("--dpbms", type=Path, help="Saved DPBMS perlevel.html")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    ratings_path: Path | None = None
    stats_paths: dict[int, Path] = {}
    dpbms_path: Path | None = None
    if args.ereter_dir is not None:
        ratings_path, stats_paths, dpbms_path = _auto_discover(args.ereter_dir)
    if args.ratings is not None:
        ratings_path = args.ratings
    for level, val in ((10, args.stats_10), (11, args.stats_11), (12, args.stats_12)):
        if val is not None:
            stats_paths[level] = val
    if args.dpbms is not None:
        dpbms_path = args.dpbms

    report = parse_directory(
        args.out,
        ratings_path=ratings_path,
        stats_paths=stats_paths,
        dpbms_path=dpbms_path,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
