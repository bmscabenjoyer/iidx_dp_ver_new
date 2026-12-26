"""Offline synthetic tests for difficulty report provenance validation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from iidx_dp import render_difficulty_report as rdr


class _FakeCorpus:
    def __init__(self, fingerprint: str, rows: list[dict]) -> None:
        self.fingerprint = fingerprint
        self._table = pd.DataFrame(rows)
        self.events_calls = 0

    def chart_indices(self, split: str) -> np.ndarray:
        return np.flatnonzero(self._table["split"].to_numpy() == split)

    def table(self, split: str | None = None):
        if split is None:
            return self._table.copy()
        return self._table[self._table["split"] == split].copy()

    def events(self, idx: int):
        self.events_calls += 1
        return object()


def _rows(*specs: tuple[int, str, str, str, int]) -> list[dict]:
    return [
        {
            "chart_id": chart_id,
            "song_group_id": song_group_id,
            "split": split,
            "level": level,
            "title": chart_id,
            "diftype": "ANOTHER",
        }
        for _, chart_id, song_group_id, split, level in specs
    ]


def _chart_entry(
    chart_idx: int,
    chart_id: str,
    song_group_id: str,
    *,
    split: str = "train",
    level: int = 12,
    t: int = 0,
    labels: dict | None = None,
) -> dict:
    if labels is None:
        labels = {"ec": 5.0, "hc": 8.0, "exh": 11.0, "zasa": 12.0}
    return {
        "chart_idx": chart_idx,
        "chart_id": chart_id,
        "song_group_id": song_group_id,
        "title": chart_id,
        "diftype": "ANOTHER",
        "level": level,
        "split": split,
        "labels": labels,
        "pred": {"ec": 5.0, "hc": 8.0, "exh": 11.0, "zasa": 12.0},
        "s_star": {"ec": 5.0, "nc": 5.0, "hc": 8.0, "exh": 11.0},
        "segments": [],
        "subunit_segment_idx": [],
        "subunit_start_ms": [float(i * 1000) for i in range(t)],
        "subunit_end_ms": [float((i + 1) * 1000) for i in range(t)],
        "n_judged": [10.0 for _ in range(t)],
        "duration_s": [1.0 for _ in range(t)],
        "hcn_lane_s": [0.0 for _ in range(t)],
        "cn_lane_s": [0.0 for _ in range(t)],
        "is_rest": [False for _ in range(t)],
        "d_t": [5.0 for _ in range(t)],
        "d_eff": [5.0 for _ in range(t)],
        "fatigue": [0.0 for _ in range(t)],
        "trajectories": (
            {g: [50.0 for _ in range(t)] for g in ("ec", "nc", "hc", "exh")}
            if t > 0
            else None
        ),
        "segment_rollup": [],
        "has_gauge_updates": t > 0,
        "n_models": 1,
    }


def _payload(
    charts: list[dict],
    *,
    fingerprint: str = "a" * 64,
    prediction_split: str = "train-OOF",
    details_schema_version: int = 2,
) -> dict:
    return {
        "details_schema_version": details_schema_version,
        "variant": "A2",
        "prediction_split": prediction_split,
        "corpus_fingerprint": fingerprint,
        "cache_schema_version": 2,
        "feature_extraction_version": 2,
        "checkpoint_sha256": "b" * 64,
        "calibrator_sha256": "c" * 64,
        "features_sha256": "d" * 64,
        "cv_protocol": "fixed",
        "selection_biased": False,
        "seeds": [42],
        "folds": 2,
        "n_charts": len(charts),
        "charts": charts,
    }


class TestRenderDifficultyReport(unittest.TestCase):
    def _run_build(
        self,
        payload: dict,
        corpus: _FakeCorpus,
        *,
        max_charts: int = 30,
    ) -> str:
        with tempfile.TemporaryDirectory() as td_path:
            root = Path(td_path)
            payload_path = root / "details.json"
            payload_path.write_text(json.dumps(payload), encoding="utf-8")
            out_html = root / "report.html"
            with mock.patch.object(rdr.Corpus, "open", return_value=corpus):
                rdr.build_difficulty_report_html(
                    payload_path,
                    "ignored-corpus",
                    out_html,
                    max_charts=max_charts,
                )
            return out_html.read_text(encoding="utf-8")

    def test_report_rejects_wrong_corpus_before_event_access(self) -> None:
        corpus = _FakeCorpus(
            "a" * 64,
            _rows((0, "c0", "g0", "train", 12)),
        )
        payload = _payload(
            [_chart_entry(0, "c0", "g0", t=0)],
            fingerprint="f" * 64,
        )
        with self.assertRaisesRegex(ValueError, "Report corpus_fingerprint mismatch"):
            self._run_build(payload, corpus)
        self.assertEqual(corpus.events_calls, 0)

    def test_report_rejects_wrong_chart_id_or_split(self) -> None:
        corpus = _FakeCorpus(
            "a" * 64,
            _rows((0, "c0", "g0", "train", 12)),
        )
        bad_id = _payload([_chart_entry(0, "wrong_id", "g0", t=0)])
        with self.assertRaisesRegex(ValueError, "Report chart identity mismatch"):
            self._run_build(bad_id, corpus)
        self.assertEqual(corpus.events_calls, 0)

        bad_split = _payload(
            [_chart_entry(0, "c0", "g0", split="val", t=0)],
            prediction_split="train-OOF",
        )
        with self.assertRaisesRegex(ValueError, "Report split mismatch"):
            self._run_build(bad_split, corpus)
        self.assertEqual(corpus.events_calls, 0)

        bad_level = _payload([_chart_entry(0, "c0", "g0", level=11, t=0)])
        with self.assertRaisesRegex(ValueError, "Report chart identity mismatch"):
            self._run_build(bad_level, corpus)
        self.assertEqual(corpus.events_calls, 0)

    def test_report_validates_unselected_charts(self) -> None:
        corpus = _FakeCorpus(
            "a" * 64,
            _rows(
                (0, "c0", "g0", "train", 12),
                (1, "c1", "g1", "train", 12),
            ),
        )
        good = _chart_entry(0, "c0", "g0", t=0)
        bad_curves = _chart_entry(1, "c1", "g1", t=0)
        bad_curves["d_t"] = None
        payload = _payload([good, bad_curves])
        with self.assertRaisesRegex(ValueError, "Report requires subunit difficulty curves"):
            self._run_build(payload, corpus, max_charts=1)
        self.assertEqual(corpus.events_calls, 0)

        bad_timeline = _chart_entry(1, "c1", "g1", t=1)
        bad_timeline["hcn_lane_s"] = [0.0, 0.0]
        payload_bad_len = _payload([good, bad_timeline])
        with self.assertRaisesRegex(ValueError, "Report timeline length mismatch"):
            self._run_build(payload_bad_len, corpus, max_charts=1)
        self.assertEqual(corpus.events_calls, 0)

        duplicate = _payload([good, dict(good)])
        duplicate["n_charts"] = 2
        corpus_dup = _FakeCorpus("a" * 64, _rows((0, "c0", "g0", "train", 12)))
        with self.assertRaisesRegex(ValueError, "Duplicate report chart_id"):
            self._run_build(duplicate, corpus_dup, max_charts=1)
        self.assertEqual(corpus_dup.events_calls, 0)

    def test_report_handles_empty_chart_and_missing_labels(self) -> None:
        corpus = _FakeCorpus(
            "a" * 64,
            _rows(
                (0, "c0", "g0", "train", 12),
                (1, "c1", "g1", "train", 12),
            ),
        )
        empty_chart = _chart_entry(
            0,
            "c0",
            "g0",
            t=0,
            labels={"ec": None, "hc": None, "exh": None, "zasa": None},
        )
        missing_label_chart = _chart_entry(
            1,
            "c1",
            "g1",
            t=1,
            labels={"ec": 5.0, "hc": None, "exh": None, "zasa": None},
        )
        missing_label_chart["trajectories"] = {"ec": [50.0], "nc": None}
        html_text = self._run_build(
            _payload([empty_chart, missing_label_chart]),
            corpus,
            max_charts=10,
        )
        self.assertIn("No active segments", html_text)
        self.assertEqual(corpus.events_calls, 2)

        # Representative selection must not coerce missing labels to zero ratings.
        ranked = [
            _chart_entry(
                0,
                "missing",
                "g0",
                t=0,
                labels={"ec": None, "hc": None, "exh": None, "zasa": None},
            ),
            _chart_entry(
                1,
                "labeled",
                "g1",
                t=0,
                labels={"ec": 10.0, "hc": 5.0, "exh": 12.0, "zasa": 12.0},
            ),
            _chart_entry(
                2,
                "other",
                "g2",
                t=0,
                labels={"ec": 10.0, "hc": 2.0, "exh": 12.0, "zasa": 12.0},
            ),
        ]
        selected = rdr._select_representative_charts(ranked, max_charts=1)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["chart_id"], "labeled")

    def test_report_rejects_missing_or_short_duration_s(self) -> None:
        corpus = _FakeCorpus(
            "a" * 64,
            _rows((0, "c0", "g0", "train", 12)),
        )
        good = _chart_entry(0, "c0", "g0", t=1)

        missing = _chart_entry(0, "c0", "g0", t=1)
        missing.pop("duration_s")
        with self.assertRaisesRegex(ValueError, "Report timeline length mismatch"):
            self._run_build(_payload([missing]), corpus)

        short = _chart_entry(0, "c0", "g0", t=1)
        short["duration_s"] = [1.0, 2.0]
        with self.assertRaisesRegex(ValueError, "Report timeline length mismatch"):
            self._run_build(_payload([short]), corpus)

        html_text = self._run_build(_payload([good]), corpus)
        self.assertIn("<!doctype html>", html_text)
        self.assertEqual(corpus.events_calls, 1)


if __name__ == "__main__":
    unittest.main()
