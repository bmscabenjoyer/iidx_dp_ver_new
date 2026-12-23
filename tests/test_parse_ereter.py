"""Offline synthetic unit tests for iidx_dp.parse_ereter."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from iidx_dp.parse_ereter import (
    _auto_discover,
    parse_directory,
    parse_ereter_dpbms_html,
    parse_ereter_ratings_html,
    parse_ereter_stats_html,
)


class TestParseEreter(unittest.TestCase):
    def test_skips_cloned_header_table_and_handles_bom(self) -> None:
        html = (
            "\ufeff<html><body>"
            "<table><thead><tr><th>☆</th><th>Title</th><th>EC diff</th><th>HC diff</th>"
            "<th>EXH diff</th><th>EC count</th><th>HC count</th><th>EXH count</th></tr></thead>"
            "<tbody></tbody></table>"
            "<table><thead><tr><th>☆</th><th>Title</th><th>EC diff</th><th>HC diff</th>"
            "<th>EXH diff</th><th>EC count</th><th>HC count</th><th>EXH count</th></tr></thead>"
            "<tbody>"
            '<tr><td colspan="8">group spacer</td></tr>'
            "<tr>"
            "<td>☆11.6</td>"
            '<td><a href="/iidxranking/1515/">n/a&nbsp;(ANOTHER)</a></td>'
            '<td sort-value="0.7543992561531587">★0.8</td>'
            '<td sort-value="3.863139662214569">★3.9</td>'
            '<td sort-value="7.945825288723665">★7.9</td>'
            "<td>3,024</td><td>2,340</td><td>825</td>"
            "</tr>"
            "</tbody></table>"
            "</body></html>"
        )
        parsed = parse_ereter_ratings_html(html.lstrip("\ufeff"))
        rec = parsed["https://ereter.net/iidxranking/1515/"]
        self.assertEqual(rec["title"], "n/a")
        self.assertEqual(rec["diftype"], "ANOTHER")
        self.assertEqual(rec["ereter_id"], 1515)
        self.assertAlmostEqual(rec["iidx_rating_ec"], 0.7543992561531587, places=15)
        self.assertEqual(rec["iidx_analytics_count_ec"], 3024)

    def test_stats_html_preserves_maxcl_and_rejects_duplicate_url(self) -> None:
        row_html = (
            "<tr><td>☆12</td>"
            '<td><a href="https://ereter.net/iidxranking/42/">Song (LEGGENDARIA)</a></td>'
            "<td>10</td><td>200</td><td>1,000</td><td>2,000</td>"
            "<td>50</td><td>300</td><td>900</td>"
            '<td sort-value="96.25">96.25%</td>'
            '<td sort-value="7">FULLCOMBO</td></tr>'
        )
        html = (
            "<table><thead><tr><th>☆</th><th>Title</th><th>FC</th><th>EXH</th>"
            "<th>HC</th><th>EC</th><th>AAA</th><th>AA</th><th>A</th>"
            "<th>MAXSC</th><th>MAXCL</th></tr></thead><tbody>"
            + row_html
            + "</tbody></table>"
        )
        rec = parse_ereter_stats_html(html, 12)["https://ereter.net/iidxranking/42/"]
        self.assertEqual(rec["diftype"], "LEGGENDARIA")
        self.assertEqual(rec["level"], 12)
        self.assertEqual(rec["iidx_max_clear_label"], "FULLCOMBO")
        self.assertEqual(rec["iidx_max_clear_code"], 7)

        dup_html = html.replace("</tbody>", row_html + "</tbody>")
        with self.assertRaises(ValueError):
            parse_ereter_stats_html(dup_html, 12)

    def test_dpbms_html_preserves_precision_and_checks_lr2ir_id(self) -> None:
        html = (
            "<table><thead><tr><th>★</th><th>Title</th><th>IR</th>"
            "<th>EC diff</th><th>HC diff</th><th>EC count</th><th>HC count</th></tr></thead>"
            "<tbody><tr>"
            "<td>★1</td>"
            '<td><a href="/bmsranking/209763/">.workstation [14Computer]</a></td>'
            '<td><a href="http://example.invalid/search.cgi?mode=ranking&amp;bmsid=209763">IR</a></td>'
            '<td sort-value="1.3125915115027345">★1.3</td>'
            '<td sort-value="4.756159162091399">★4.8</td>'
            '<td title="92.56%">336</td>'
            '<td title="72.73%">264</td>'
            "</tr></tbody></table>"
        )
        recs = parse_ereter_dpbms_html(html)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["ereter_bmsid"], 209763)
        self.assertAlmostEqual(recs[0]["bms_rating_ec"], 1.3125915115027345, places=15)
        self.assertAlmostEqual(recs[0]["bms_rate_ec_pct"], 92.56)
        self.assertAlmostEqual(recs[0]["bms_rate_hc_pct"], 72.73)

        bad_html = html.replace("bmsid=209763", "bmsid=999999")
        with self.assertRaises(ValueError):
            parse_ereter_dpbms_html(bad_html)

        bad_tooltip_html = html.replace('title="92.56%"', 'title="336/363 (92.56%)"')
        with self.assertRaises(ValueError):
            parse_ereter_dpbms_html(bad_tooltip_html)

    def test_parse_directory_writes_all_outputs_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ratings_file = root / "ratings.html"
            stats_file = root / "stats_12.html"
            dpbms_file = root / "dpbms_perlevel.html"
            out_dir = root / "out"

            ratings_file.write_text(
                "\ufeff<table><thead><tr><th>☆</th><th>Title</th><th>EC diff</th><th>HC diff</th>"
                "<th>EXH diff</th><th>EC count</th><th>HC count</th><th>EXH count</th></tr></thead>"
                "<tbody><tr><td>☆12.1</td><td><a href='/iidxranking/7/'>n/a (ANOTHER)</a></td>"
                "<td sort-value='1.23456789'>★1.2</td><td sort-value='4.56789012'>★4.6</td>"
                "<td sort-value='8.90123456'>★8.9</td><td>100</td><td>80</td><td>20</td>"
                "</tr></tbody></table>",
                encoding="utf-8",
            )
            stats_file.write_text(
                "<table><thead><tr><th>☆</th><th>Title</th><th>FC</th><th>EXH</th>"
                "<th>HC</th><th>EC</th><th>AAA</th><th>AA</th><th>A</th>"
                "<th>MAXSC</th><th>MAXCL</th></tr></thead>"
                "<tbody><tr><td>☆12</td><td><a href='/iidxranking/7/'>n/a (ANOTHER)</a></td>"
                "<td>1</td><td>20</td><td>80</td><td>100</td><td>10</td><td>40</td><td>90</td>"
                "<td sort-value='95.12'>95.12%</td><td sort-value='6'>EX-HARD</td></tr></tbody></table>",
                encoding="utf-8",
            )
            dpbms_file.write_text(
                "<table><thead><tr><th>★</th><th>Title</th><th>IR</th>"
                "<th>EC diff</th><th>HC diff</th><th>EC count</th><th>HC count</th></tr></thead>"
                "<tbody><tr><td>★2</td><td><a href='/bmsranking/55/'>Demo [DP]</a></td>"
                "<td><a href='http://example.invalid/?bmsid=55'>IR</a></td>"
                "<td sort-value='2.3456789'>★2.3</td><td sort-value='5.6789012'>★5.7</td>"
                "<td title='88.0%'>50</td><td title='60.0%'>30</td></tr></tbody></table>",
                encoding="utf-8",
            )

            report = parse_directory(
                out_dir,
                ratings_path=ratings_file,
                stats_paths={12: stats_file},
                dpbms_path=dpbms_file,
            )
            self.assertEqual(report["network_requests"], 0)
            self.assertEqual(report["outputs"]["iidx"]["rows"], 1)
            self.assertEqual(report["outputs"]["dpbms"]["rows"], 1)

            iidx_df = pd.read_parquet(out_dir / "ereter_iidx.parquet")
            self.assertEqual(iidx_df.loc[0, "title"], "n/a")
            self.assertEqual(iidx_df.loc[0, "level"], 12)
            self.assertEqual(iidx_df.loc[0, "iidx_max_clear_label"], "EX-HARD")
            self.assertAlmostEqual(iidx_df.loc[0, "iidx_rating_ec"], 1.23456789, places=8)

    def test_ratings_prefers_sort_value_for_rating_stat(self) -> None:
        html = (
            "<table><thead><tr><th>☆</th><th>Title</th><th>EC diff</th><th>HC diff</th>"
            "<th>EXH diff</th><th>EC count</th><th>HC count</th><th>EXH count</th></tr></thead>"
            "<tbody><tr>"
            '<td sort-value="12.3456">☆12.3</td>'
            '<td><a href="/iidxranking/9/">Stat Song (ANOTHER)</a></td>'
            '<td sort-value="1.0">★1.0</td><td sort-value="2.0">★2.0</td><td sort-value="3.0">★3.0</td>'
            "<td>100</td><td>80</td><td>20</td>"
            "</tr></tbody></table>"
        )
        rec = parse_ereter_ratings_html(html)["https://ereter.net/iidxranking/9/"]
        self.assertAlmostEqual(rec["iidx_rating_stat"], 12.3456, places=6)

    def test_auto_discover_accepts_htm_extension_and_prefers_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(_auto_discover(root), (None, {}, None))
            for name in (
                "ratings.htm",
                "ratings.html",
                "stats_10.htm",
                "stats_11.html",
                "stats_12.htm",
                "dpbms_perlevel.htm",
                "perlevel.html",
            ):
                (root / name).write_text("", encoding="utf-8")
            ratings, stats, dpbms = _auto_discover(root)
            self.assertEqual(ratings, root / "ratings.html")
            self.assertEqual(
                stats,
                {10: root / "stats_10.htm", 11: root / "stats_11.html", 12: root / "stats_12.htm"},
            )
            self.assertEqual(dpbms, root / "dpbms_perlevel.htm")


if __name__ == "__main__":
    unittest.main()
