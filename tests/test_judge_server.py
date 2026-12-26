"""Offline synthetic unit tests for iidx_dp.judge_server (schema v2)."""

from __future__ import annotations

import builtins
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

from iidx_dp.corpus import RAW_DP_LANES, TAP, ChartEvents, time_at_beat
from iidx_dp.judge_server import create_judge_server
from iidx_dp.tier3_ab import (
    ANSWER_KEY_FILENAME,
    VOTES_FILENAME,
    DisagreementPair,
    load_votes,
    score_tier3_packet,
    write_tier3_packet,
)
from iidx_dp.time_grid import PassageSpec


def _make_ev(chart_id: str, lane: int) -> ChartEvents:
    beats = np.arange(0.0, 16.0, 0.5, dtype=np.float64)
    lanes = np.zeros((len(beats), RAW_DP_LANES), dtype=np.uint8)
    lanes[:, lane] = TAP
    bpm_b = np.array([0.0], dtype=np.float64)
    bpm_v = np.array([150.0], dtype=np.float64)
    zeros = np.zeros(RAW_DP_LANES, dtype=np.uint8)
    ev0 = ChartEvents(chart_id, lanes, np.zeros(len(beats)), beats, bpm_b, bpm_v, zeros)
    times = np.array([time_at_beat(ev0, float(b)) for b in beats], dtype=np.float64)
    return ChartEvents(chart_id, lanes, times, beats, bpm_b, bpm_v, zeros)


class _MiniCorpus:
    def __init__(self, events_list: list[ChartEvents]) -> None:
        self._events = events_list

    def events(self, idx: int) -> ChartEvents:
        return self._events[idx]


class TestJudgeServer(unittest.TestCase):
    def _build_packet(self, out_dir: Path, *, n_pairs: int = 7) -> tuple[Path, Path]:
        corpus = _MiniCorpus(
            [
                _make_ev("SECRET_Q", 1),
                _make_ev("SECRET_A", 3),
                _make_ev("SECRET_B", 5),
            ]
        )
        specs = [
            PassageSpec("SECRET_Q", 0, "iidx_dp", 0.0, 8.0, 0.0, 3200.0, 0, 16, 32, song_group_id="SG_Q"),
            PassageSpec("SECRET_A", 1, "iidx_dp", 0.0, 8.0, 0.0, 3200.0, 0, 16, 32, song_group_id="SG_A"),
            PassageSpec("SECRET_B", 2, "iidx_dp", 0.0, 8.0, 0.0, 3200.0, 0, 16, 32, song_group_id="SG_B"),
        ]
        pairs = [DisagreementPair(0, 1, 2, 0.9, 0.4, 0.3, 0.85) for _ in range(n_pairs)]
        return write_tier3_packet(
            corpus,
            specs,
            pairs,
            system_a_name="SECRET_SYSTEM_A",
            system_b_name="SECRET_SYSTEM_B",
            out_dir=out_dir,
            seed=19,
            chart_meta_by_id={
                "SECRET_Q": {"title": "HIDDEN_SONG_Q", "level": 12},
                "SECRET_A": {"title": "HIDDEN_SONG_A", "level": 12},
                "SECRET_B": {"title": "HIDDEN_SONG_B", "level": 12},
            },
        )

    def _start_server(self, packet_dir: Path):
        server, state = create_judge_server(packet_dir, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread, f"http://127.0.0.1:{port}"

    def _stop_server(self, server, thread) -> None:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    def _post(self, base_url: str, payload: dict | str):
        raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/vote",
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(req)

    def _vote_payload(self, packet: dict, item_id: str, choice: str | None, **extra) -> dict:
        return {
            "schema_version": 2,
            "packet_id": packet["packet_id"],
            "packet_fingerprint": packet["packet_fingerprint"],
            "public_item_id": item_id,
            "choice": choice,
            "tags": [],
            "note": "",
            **extra,
        }

    def test_blind_server_never_opens_answer_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkt_dir = Path(tmp)
            self._build_packet(pkt_dir, n_pairs=2)
            self.assertTrue((pkt_dir / ANSWER_KEY_FILENAME).is_file())

            original_path_open = Path.open

            def guarded_path_open(self_path, *args, **kwargs):
                if Path(self_path).name == ANSWER_KEY_FILENAME or "answer_key" in Path(self_path).name:
                    raise AssertionError(f"Blind server attempted to open answer key: {self_path}")
                return original_path_open(self_path, *args, **kwargs)

            original_builtin_open = builtins.open

            def guarded_open(file, *args, **kwargs):
                if "answer_key" in str(file):
                    raise AssertionError(f"Blind server attempted to open answer key: {file}")
                return original_builtin_open(file, *args, **kwargs)

            with mock.patch.object(Path, "open", guarded_path_open), mock.patch(
                "builtins.open", guarded_open
            ):
                server, thread, base_url = self._start_server(pkt_dir)
                try:
                    with urllib.request.urlopen(f"{base_url}/") as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertIn("IIDX DP Tier 3 Blind A/B Judge", resp.read().decode("utf-8"))

                    with urllib.request.urlopen(f"{base_url}/api/packet") as resp:
                        packet = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(len(packet["items"]), 2)

                    for blocked in ("/blind_ab_answer_key.json", "/../blind_ab_answer_key.json", "/api/key"):
                        with self.assertRaises(urllib.error.HTTPError) as ctx:
                            urllib.request.urlopen(f"{base_url}{blocked}")
                        self.assertEqual(ctx.exception.code, 404)
                        ctx.exception.close()

                    payload = self._vote_payload(packet, "item_001", "left", tags=["holds", "shape"])
                    with self._post(base_url, payload) as resp:
                        self.assertEqual(resp.status, 200)
                        result = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(result["ok"])
                        self.assertEqual(result["answered"], 1)

                    with urllib.request.urlopen(f"{base_url}/api/votes") as resp:
                        resumed = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(resumed["answered"], 1)
                        self.assertEqual(resumed["votes"]["item_001"]["tags"], ["holds", "shape"])
                finally:
                    self._stop_server(server, thread)

                server2, thread2, base_url2 = self._start_server(pkt_dir)
                try:
                    with urllib.request.urlopen(f"{base_url2}/api/votes") as resp:
                        resumed = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(resumed["answered"], 1)
                        self.assertEqual(resumed["votes"]["item_001"]["choice"], "left")
                finally:
                    self._stop_server(server2, thread2)

    def test_vote_fingerprint_mismatch_returns_409(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkt_dir = Path(tmp)
            self._build_packet(pkt_dir, n_pairs=2)
            server, thread, base_url = self._start_server(pkt_dir)
            try:
                with urllib.request.urlopen(f"{base_url}/api/packet") as resp:
                    packet = json.loads(resp.read().decode("utf-8"))
                with self._post(base_url, self._vote_payload(packet, "item_001", "left")) as resp:
                    self.assertEqual(resp.status, 200)
                    resp.read()
                votes_path = pkt_dir / VOTES_FILENAME
                before = votes_path.read_bytes()

                stale = self._vote_payload(packet, "item_001", "right")
                stale["packet_fingerprint"] = "0" * 64
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    self._post(base_url, stale)
                self.assertEqual(ctx.exception.code, 409)
                ctx.exception.close()
                self.assertEqual(votes_path.read_bytes(), before)

                # Invalid JSON / choice / item / tags must be 400, not 409.
                invalid_payloads = [
                    "{not json",
                    self._vote_payload(packet, "item_999", "left"),
                    self._vote_payload(packet, "item_001", "bogus"),
                    self._vote_payload(packet, "item_001", "left", tags=["not_a_tag"]),
                    self._vote_payload(packet, "item_001", "left", tags="holds"),
                ]
                for bad in invalid_payloads:
                    with self.assertRaises(urllib.error.HTTPError) as bad_ctx:
                        self._post(base_url, bad)
                    self.assertEqual(bad_ctx.exception.code, 400)
                    bad_ctx.exception.close()
                self.assertEqual(votes_path.read_bytes(), before)
            finally:
                self._stop_server(server, thread)

    def test_public_packet_contains_no_identity_or_system_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkt_dir = Path(tmp)
            self._build_packet(pkt_dir, n_pairs=2)
            server, thread, base_url = self._start_server(pkt_dir)
            try:
                with urllib.request.urlopen(f"{base_url}/api/packet") as resp:
                    raw = resp.read().decode("utf-8")
                for forbidden in (
                    "SECRET_SYSTEM_A",
                    "SECRET_SYSTEM_B",
                    "SECRET_Q",
                    "SECRET_A",
                    "SECRET_B",
                    "HIDDEN_SONG_Q",
                    "HIDDEN_SONG_A",
                    "HIDDEN_SONG_B",
                ):
                    self.assertNotIn(forbidden, raw)
                packet = json.loads(raw)
                self.assertEqual(packet["schema_version"], 2)
                for item in packet["items"]:
                    self.assertRegex(item["public_item_id"], r"^item_\d{3}$")
            finally:
                self._stop_server(server, thread)

    def test_judge_ui_serializes_vote_saves_per_item(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkt_dir = Path(tmp)
            self._build_packet(pkt_dir, n_pairs=2)
            server, thread, base_url = self._start_server(pkt_dir)
            try:
                with urllib.request.urlopen(f"{base_url}/") as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                for token in (
                    "itemRevisions",
                    "itemInFlight",
                    "itemQueued",
                    "drainSaveQueue",
                    "while (itemQueued[id])",
                    "rev === itemRevisions[id]",
                    "state.savedVotes[id]",
                ):
                    self.assertIn(token, html)
            finally:
                self._stop_server(server, thread)

    def test_ties_and_neither_do_not_enter_sign_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkt_dir = Path(tmp)
            _, key_path = self._build_packet(pkt_dir, n_pairs=7)
            key_doc = json.loads(key_path.read_text(encoding="utf-8"))
            server, thread, base_url = self._start_server(pkt_dir)
            try:
                with urllib.request.urlopen(f"{base_url}/api/packet") as resp:
                    packet = json.loads(resp.read().decode("utf-8"))
                sys_a = key_doc["system_a"]
                outcomes = ["wins_a", "wins_a", "wins_a", "wins_b", "tie", "tie", "neither"]
                for key_item, outcome in zip(key_doc["items"], outcomes):
                    if outcome in ("tie", "neither"):
                        choice = outcome
                    elif outcome == "wins_a":
                        choice = "left" if key_item["left_system"] == sys_a else "right"
                    else:
                        choice = "left" if key_item["left_system"] != sys_a else "right"
                    with self._post(
                        base_url,
                        self._vote_payload(packet, key_item["public_item_id"], choice),
                    ) as resp:
                        self.assertEqual(resp.status, 200)
                        resp.read()
            finally:
                self._stop_server(server, thread)

            summary = score_tier3_packet(pkt_dir)
            self.assertEqual(summary["wins_a"], 3)
            self.assertEqual(summary["wins_b"], 1)
            self.assertEqual(summary["ties"], 2)
            self.assertEqual(summary["neither"], 1)
            self.assertEqual(summary["decisive_rate_a"], 0.75)
            self.assertEqual(summary["two_sided_sign_test_p"], 0.625)
            loaded = load_votes(pkt_dir / VOTES_FILENAME)
            self.assertEqual(len(loaded), 7)


if __name__ == "__main__":
    unittest.main()
