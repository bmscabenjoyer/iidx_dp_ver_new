"""Pure-stdlib local HTTP server for blind Tier 3 A/B passage judging.

Strictly blind by construction:
  - Reads ONLY `packet_blind.json` (never loads or serves `blind_ab_answer_key.json`).
  - Persists votes immediately and atomically to `votes.jsonl` inside the packet dir.
  - Binds to `127.0.0.1` by default with zero external web or Python dependencies.

Usage:
  python -m iidx_dp.judge_server --packet-dir runs/tier3_packet --port 8765
"""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from iidx_dp.tier3_ab import (
    BLIND_PACKET_FILENAME,
    DEFAULT_REASON_TAGS,
    VOTES_FILENAME,
    load_votes,
    packet_fingerprint,
    save_vote,
    validate_vote_payload,
)

_UI_HTML_PATH = Path(__file__).with_name("judge_ui.html")
_MAX_BODY_BYTES = 65_536


class BlindJudgeState:
    """Thread-safe server state backed by `packet_blind.json` and `votes.jsonl`."""

    def __init__(self, packet_dir: str | Path) -> None:
        self.packet_dir = Path(packet_dir).resolve()
        blind_path = self.packet_dir / BLIND_PACKET_FILENAME
        if not blind_path.is_file():
            raise FileNotFoundError(
                f"Missing {BLIND_PACKET_FILENAME} in {self.packet_dir}. "
                "Generate a packet first with `python -m iidx_dp.build_tier3_packet`."
            )
        self.packet_data: dict[str, Any] = json.loads(blind_path.read_text(encoding="utf-8"))
        stored_fp = self.packet_data.get("packet_fingerprint")
        if not isinstance(stored_fp, str) or packet_fingerprint(self.packet_data) != stored_fp:
            raise ValueError("Packet fingerprint mismatch")
        self.packet_fingerprint: str = stored_fp
        self.packet_id: str = str(self.packet_data.get("packet_id", self.packet_dir.name))
        self.packet_bytes: bytes = json.dumps(self.packet_data, ensure_ascii=False).encode("utf-8")
        self.votes_path: Path = self.packet_dir / VOTES_FILENAME
        self.valid_item_ids: frozenset[str] = frozenset(
            str(item["public_item_id"]) for item in self.packet_data.get("items", [])
        )
        raw_tags = self.packet_data.get("reason_tags") or list(DEFAULT_REASON_TAGS)
        self.allowed_tag_ids: frozenset[str] = frozenset(str(t["id"]) for t in raw_tags)
        self.ui_html_bytes: bytes = _UI_HTML_PATH.read_bytes()
        self.lock = threading.Lock()

    def get_votes_payload(self) -> dict[str, Any]:
        with self.lock:
            votes = load_votes(
                self.votes_path,
                packet_fingerprint=self.packet_fingerprint,
                packet_id=self.packet_id,
            )
        answered = sum(1 for v in votes.values() if v.get("choice") is not None)
        return {
            "packet_id": self.packet_id,
            "packet_fingerprint": self.packet_fingerprint,
            "total": len(self.valid_item_ids),
            "answered": answered,
            "votes": votes,
        }

    def record_vote(self, payload: dict[str, Any]) -> dict[str, Any]:
        record = validate_vote_payload(
            payload,
            packet_id=self.packet_id,
            packet_fingerprint=self.packet_fingerprint,
            valid_item_ids=self.valid_item_ids,
            allowed_tag_ids=self.allowed_tag_ids,
        )
        with self.lock:
            votes = save_vote(
                self.votes_path,
                record,
                packet_fingerprint=self.packet_fingerprint,
                packet_id=self.packet_id,
            )
        answered = sum(1 for v in votes.values() if v.get("choice") is not None)
        return {
            "ok": True,
            "vote": votes.get(record["public_item_id"]),
            "answered": answered,
            "total": len(self.valid_item_ids),
        }

    def export_votes_bytes(self) -> bytes:
        with self.lock:
            if not self.votes_path.is_file():
                return b""
            return self.votes_path.read_bytes()


def _is_fingerprint_mismatch(exc: ValueError) -> bool:
    return "fingerprint mismatch" in str(exc).lower()


def _make_handler(state: BlindJudgeState) -> type[BaseHTTPRequestHandler]:
    class BlindJudgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_bytes(HTTPStatus.OK, state.ui_html_bytes, "text/html; charset=utf-8")
                return
            if path == "/api/packet":
                self._send_bytes(HTTPStatus.OK, state.packet_bytes, "application/json; charset=utf-8")
                return
            if path == "/api/votes":
                try:
                    payload = state.get_votes_payload()
                except ValueError as exc:
                    status = HTTPStatus.CONFLICT if _is_fingerprint_mismatch(exc) else HTTPStatus.BAD_REQUEST
                    self._send_json(status, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return
            if path == "/api/export":
                try:
                    exported = state.export_votes_bytes()
                except ValueError as exc:
                    status = HTTPStatus.CONFLICT if _is_fingerprint_mismatch(exc) else HTTPStatus.BAD_REQUEST
                    self._send_json(status, {"error": str(exc)})
                    return
                packet_id = state.packet_id.replace('"', "")
                self._send_bytes(
                    HTTPStatus.OK,
                    exported,
                    "application/x-ndjson; charset=utf-8",
                    extra_headers={"Content-Disposition": f'attachment; filename="{packet_id}_votes.jsonl"'},
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path != "/api/vote":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return
            if content_len <= 0 or content_len > _MAX_BODY_BYTES:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid request body size"})
                return

            raw_body = self.rfile.read(content_len)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            try:
                if not isinstance(payload, dict):
                    raise ValueError("Vote payload must be a JSON object")
                result = state.record_vote(payload)
            except ValueError as exc:
                status = HTTPStatus.CONFLICT if _is_fingerprint_mismatch(exc) else HTTPStatus.BAD_REQUEST
                self._send_json(status, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)

    return BlindJudgeHandler


def create_judge_server(
    packet_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, BlindJudgeState]:
    """Instantiate a local `ThreadingHTTPServer` for a blind Tier 3 packet directory."""
    state = BlindJudgeState(packet_dir)
    server = ThreadingHTTPServer((host, port), _make_handler(state))
    return server, state


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run local blind Tier 3 A/B judging web UI.")
    p.add_argument("--packet-dir", required=True, help="Directory containing packet_blind.json.")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p.add_argument("--open", action="store_true", help="Open the judging UI in the default browser.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    server, state = create_judge_server(args.packet_dir, host=args.host, port=args.port)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    progress = state.get_votes_payload()

    print(f"Blind Tier 3 A/B Judge UI: {url}", flush=True)
    print(
        f"Packet: {progress['packet_id']} | Progress: {progress['answered']}/{progress['total']} judged "
        f"| Votes file: {state.votes_path}",
        flush=True,
    )
    print(f"When finished, score with: python -m iidx_dp.tier3_ab score {state.packet_dir} --markdown", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped judge server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
