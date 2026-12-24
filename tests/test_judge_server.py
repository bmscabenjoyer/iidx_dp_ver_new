"""Offline synthetic unit tests for iidx_dp.judge_server."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from iidx_dp.corpus import RAW_DP_LANES, TAP, ChartEvents, time_at_beat
from iidx_dp.judge_server import create_judge_server
from iidx_dp.tier3_ab import (
    ANSWER_KEY_FILENAME,
    VOTES_FILENAME,
    DisagreementPair,
    load_votes,
    write_tier3_packet,
)
from iidx_dp.time_grid import PassageSpec


def _make_ev(chart_id: str, lane: int) -> ChartEvents:
    beats = np.arange(0.0, 16.0, 1.0, dtype=np.float64)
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
    def _build_packet(self, out_dir: Path) -> None:
        corpus = _MiniCorpus(
            [
                _make_ev("SECRET_Q", 1),
                _make_ev("SECRET_A", 3),
                _make_ev("SECRET_B", 5),
            ]
        )
        specs = [
            PassageSpec("SECRET_Q", 0, "iidx_dp", 0.0, 16.0, 0.0, 6400.0, 0, 16, 16, song_group_id="SG_Q"),
            PassageSpec("SECRET_A", 1, "iidx_dp", 0.0, 16.0, 0.0, 6400.0, 0, 16, 16, song_group_id="SG_A"),
            PassageSpec("SECRET_B", 2, "iidx_dp", 0.0, 16.0, 0.0, 6400.0, 0, 16, 16, song_group_id="SG_B"),
        ]
        pairs = [
            DisagreementPair(0, 1, 2, 0.9, 0.4, 0.3, 0.85),
            DisagreementPair(1, 0, 2, 0.8, 0.5, 0.2, 0.80),
        ]
        write_tier3_packet(
            corpus,
            specs,
            pairs,
            system_a_name="SECRET_SYSTEM_A",
            system_b_name="SECRET_SYSTEM_B",
            out_dir=out_dir,
            seed=19,
            chart_meta_by_id={
                "SECRET_Q": {"title": "HIDDEN_SONG_Q"},
                "SECRET_A": {"title": "HIDDEN_SONG_A"},
                "SECRET_B": {"title": "HIDDEN_SONG_B"},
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

    def test_blind_endpoints_vote_persistence_resumability_and_key_sealing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkt_dir = Path(tmp)
            self._build_packet(pkt_dir)
            self.assertTrue((pkt_dir / ANSWER_KEY_FILENAME).is_file())

            server, thread, base_url = self._start_server(pkt_dir)
            try:
                # 1. GET / serves HTML UI.
                with urllib.request.urlopen(f"{base_url}/") as resp:
                    self.assertEqual(resp.status, 200)
                    html_body = resp.read().decode("utf-8")
                    self.assertIn("IIDX DP Tier 3 Blind A/B Judge", html_body)

                # 2. GET /api/packet serves blind items with zero metadata leaks.
                with urllib.request.urlopen(f"{base_url}/api/packet") as resp:
                    self.assertEqual(resp.status, 200)
                    pkt_raw = resp.read().decode("utf-8")
                    for secret in ("SECRET_SYSTEM_A", "SECRET_SYSTEM_B", "SECRET_Q", "HIDDEN_SONG_Q"):
                        self.assertNotIn(secret, pkt_raw)
                    pkt = json.loads(pkt_raw)
                    self.assertEqual(len(pkt["items"]), 2)

                # 3. Answer key and unknown routes must return 404.
                for blocked in ("/blind_ab_answer_key.json", "/../blind_ab_answer_key.json", "/api/key"):
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(f"{base_url}{blocked}")
                    self.assertEqual(ctx.exception.code, 404)
                    ctx.exception.close()

                # 4. POST /api/vote persists atomically to votes.jsonl.
                payload = json.dumps(
                    {
                        "public_item_id": "item_001",
                        "choice": "left",
                        "tags": ["shape", "holds"],
                        "note": "Closer chord rhythm",
                        "mirrored_left": True,
                        "mirrored_right": False,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"{base_url}/api/vote",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    self.assertEqual(resp.status, 200)
                    res = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["answered"], 1)
                    self.assertEqual(res["total"], 2)

                # 5. Reject invalid item ID and invalid choice with 400.
                for bad in (
                    {"public_item_id": "item_999", "choice": "left"},
                    {"public_item_id": "item_001", "choice": "invalid"},
                ):
                    bad_req = urllib.request.Request(
                        f"{base_url}/api/vote",
                        data=json.dumps(bad).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(bad_req)
                    self.assertEqual(ctx.exception.code, 400)
                    ctx.exception.close()

                # 6. GET /api/export returns JSONL with saved record.
                with urllib.request.urlopen(f"{base_url}/api/export") as resp:
                    exported = resp.read().decode("utf-8")
                    self.assertIn("item_001", exported)
                    self.assertIn("Closer chord rhythm", exported)
            finally:
                self._stop_server(server, thread)

            # 7. Restart server to verify resumability from disk and clearing votes.
            server2, thread2, base_url2 = self._start_server(pkt_dir)
            try:
                with urllib.request.urlopen(f"{base_url2}/api/votes") as resp:
                    resumed = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(resumed["answered"], 1)
                    self.assertEqual(resumed["votes"]["item_001"]["choice"], "left")
                    self.assertEqual(resumed["votes"]["item_001"]["tags"], ["holds", "shape"])
                    self.assertTrue(resumed["votes"]["item_001"]["mirrored_left"])

                # Clear item_001 vote.
                clear_req = urllib.request.Request(
                    f"{base_url2}/api/vote",
                    data=json.dumps({"public_item_id": "item_001", "choice": None, "tags": [], "note": ""}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(clear_req) as resp:
                    cleared = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(cleared["answered"], 0)
                    self.assertIsNone(cleared["vote"])
                self.assertEqual(load_votes(pkt_dir / VOTES_FILENAME), {})
            finally:
                self._stop_server(server2, thread2)


if __name__ == "__main__":
    unittest.main()
