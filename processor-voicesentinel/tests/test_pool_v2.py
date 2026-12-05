"""Pool v2 processor tests. Run from processor-voicesentinel/: python -m unittest discover tests"""
import asyncio
import base64
import hashlib
import hmac
import io
import ipaddress
import json
import os
import struct
import tempfile
import unittest
import wave
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
# Copied verbatim from the Worker build (pandascript-api), so both sides sign the same bytes.
VECTOR = json.loads((FIXTURES / "ticket_vector.json").read_text())
LICENSE = VECTOR["licenseKey"]
FP = hashlib.sha256(LICENSE.encode("utf-8")).hexdigest()
PID = VECTOR["pid"]
KEY_HEX = VECTOR["keyHex"]
MASTER = VECTOR["masterSecret"].encode("utf-8")
VALID_AT = json.loads(VECTOR["payloadJson"])["iat"] + 300
V1_SERVER_KEY = "test-pool-key"

_config_dir = tempfile.mkdtemp()
os.environ["CONFIG_PATH"] = os.path.join(_config_dir, "config.json")
Path(os.environ["CONFIG_PATH"]).write_text(json.dumps({
    "server": {"host": "127.0.0.1", "port": 28472, "server_key": V1_SERVER_KEY},
    "transcription": {"model": "Systran/faster-whisper-tiny"},
    "license_enforcement": {"enabled": False},
    "pool_server_load": {"server_id": PID},
    "pool_v2": {"ticket_key": KEY_HEX, "trusted_proxies": ["127.0.0.1"]},
    "console": {"live_display": False},
}))

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from app import pool_v2  # noqa: E402
from app.pool_v2 import (  # noqa: E402
    ClientE2eMetrics,
    FrameError,
    StageMetrics,
    UtteranceAssembler,
    client_ip,
    parse_audio_frame,
    parse_client_metrics,
    ticket_key_for_processor,
    verify_ticket,
)
import app.main as main  # noqa: E402
from app.cdn_load import CdnLoadMonitor  # noqa: E402


def b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def make_ticket(pid=PID, fp=FP, pool="dedicated", iat=None, exp=None, key=None, now=None):
    now = VALID_AT if now is None else int(now)
    iat = now - 10 if iat is None else iat
    exp = iat + 600 if exp is None else exp
    payload = b64url(json.dumps(
        {"v": 1, "fp": fp, "pid": pid, "pool": pool, "iat": iat, "exp": exp}, separators=(",", ":")).encode())
    key = ticket_key_for_processor(MASTER, pid, VECTOR["keyVersion"]) if key is None else key
    return f"v1.{payload}.{b64url(hmac.new(key, payload.encode('ascii'), hashlib.sha256).digest())}"


def frame(utterance_id="u1", seq=0, final=False, pcm=b"\x01\x00" * 160, header=None, version=1):
    head = json.dumps(header if header is not None else {
        "player": "Steve", "session_id": "s1", "utterance_id": utterance_id,
        "detected_language": "en", "seq": seq}).encode()
    return struct.pack(">BBH", version, 1 if final else 0, len(head)) + head + pcm


class TicketTests(unittest.TestCase):
    key = bytes.fromhex(KEY_HEX)
    now = VALID_AT

    def verify(self, ticket, fp=FP, key=None, pid=PID, now=None):
        return verify_ticket(ticket, self.key if key is None else key, pid, fp, self.now if now is None else now)

    def test_contract_vector(self):
        self.assertEqual(ticket_key_for_processor(MASTER, PID, 1).hex(), KEY_HEX)
        self.assertEqual(ticket_key_for_processor(MASTER, PID, 2).hex(), VECTOR["keyHexVersion2"])
        self.assertEqual(hashlib.sha256(LICENSE.encode()).hexdigest(), FP)
        result = self.verify(VECTOR["ticket"])
        self.assertTrue(result.ok, result.reason)
        self.assertEqual((result.pool, result.pid), ("dedicated", PID))
        payload_part = VECTOR["ticket"].split(".")[1]
        self.assertEqual(base64.urlsafe_b64decode(payload_part + "==").decode(), VECTOR["payloadJson"])

    def test_rotated_key_refuses_tickets_signed_with_the_old_one(self):
        rotated = bytes.fromhex(VECTOR["keyHexVersion2"])
        self.assertEqual(self.verify(VECTOR["ticket"], key=rotated).reason, "ticket_invalid")
        new_ticket = make_ticket(key=ticket_key_for_processor(MASTER, PID, 2))
        self.assertTrue(self.verify(new_ticket, key=rotated).ok)

    def test_ticket_for_another_processor(self):
        self.assertEqual(self.verify(make_ticket(pid=PID + 1)).reason, "ticket_wrong_processor")

    def test_expired(self):
        self.assertEqual(self.verify(make_ticket(iat=self.now - 700, exp=self.now - 100)).reason, "ticket_expired")
        self.assertEqual(self.verify(make_ticket(iat=self.now - 600, exp=self.now)).reason, "ticket_expired")

    def test_lifetime_longer_than_an_hour_is_refused(self):
        self.assertEqual(self.verify(make_ticket(iat=self.now, exp=self.now + 7200)).reason, "ticket_invalid")

    def test_tampered_payload(self):
        _, payload, sig = VECTOR["ticket"].split(".")
        forged = json.loads(base64.urlsafe_b64decode(payload + "==")) | {"pool": "standard"}
        forged_part = b64url(json.dumps(forged, separators=(",", ":")).encode())
        self.assertEqual(self.verify(f"v1.{forged_part}.{sig}").reason, "ticket_invalid")

    def test_tampered_signature(self):
        prefix, payload, sig = VECTOR["ticket"].split(".")
        flipped = sig[:-2] + ("A" if sig[-2] != "A" else "B") + sig[-1]
        self.assertEqual(self.verify(f"{prefix}.{payload}.{flipped}").reason, "ticket_invalid")

    def test_license_does_not_match_fp(self):
        other_fp = hashlib.sha256(b"someone-else").hexdigest()
        self.assertEqual(self.verify(VECTOR["ticket"], fp=other_fp).reason, "ticket_invalid")
        self.assertEqual(self.verify(VECTOR["ticket"], fp="").reason, "ticket_invalid")

    def test_non_ascii_or_newline_in_a_part_is_invalid_not_an_exception(self):
        _, payload, sig = VECTOR["ticket"].split(".")
        for bad in [f"v1.{payload}é.{sig}", f"v1.é.{sig}", f"v1.{payload}\n.{sig}", f"v1.{payload}.{sig}\n", f"v1.{payload}.{sig}é"]:
            with self.subTest(ticket=bad[-12:]):
                self.assertEqual(self.verify(bad).reason, "ticket_invalid")

    def test_no_ticket_key_configured(self):
        self.assertEqual(verify_ticket(VECTOR["ticket"], None, PID, FP, self.now).reason, "ticket_invalid")
        self.assertEqual(verify_ticket(VECTOR["ticket"], b"", PID, FP, self.now).reason, "ticket_invalid")

    def test_malformed(self):
        good_payload = VECTOR["ticket"].split(".")[1]

        def signed(payload_part):
            return f"v1.{payload_part}.{b64url(hmac.new(self.key, payload_part.encode(), hashlib.sha256).digest())}"

        for bad in [None, 42, "", "v1", "v1.a", "v1.a.b.c", "v2." + VECTOR["ticket"][3:],
                    f"v1.{good_payload}.!!!", f"v1.{good_payload}+.x", "x" * 5000,
                    signed(b64url(b"not json")), signed(b64url(b"[1,2]")),
                    signed(b64url(json.dumps({"v": 2, "fp": FP, "pid": PID, "pool": "p", "iat": 1, "exp": self.now + 60}).encode())),
                    signed(b64url(json.dumps({"v": 1, "fp": FP, "pid": True, "pool": "p", "iat": 1, "exp": self.now + 60}).encode())),
                    signed(b64url(json.dumps({"v": 1, "fp": FP, "pid": PID, "pool": "p", "iat": 1}).encode())),
                    signed(b64url(json.dumps({"v": 1, "fp": FP.upper(), "pid": PID, "pool": "p", "iat": self.now, "exp": self.now + 60}).encode()))]:
            with self.subTest(ticket=bad if not isinstance(bad, str) else bad[:40]):
                self.assertEqual(self.verify(bad).reason, "ticket_invalid")


class FrameTests(unittest.TestCase):
    def test_valid(self):
        parsed = parse_audio_frame(frame(seq=3, final=True, pcm=b"\x02\x00\x03\x00"))
        self.assertTrue(parsed.is_final)
        self.assertEqual((parsed.utterance_id, parsed.seq, parsed.pcm), ("u1", 3, b"\x02\x00\x03\x00"))
        self.assertEqual(parsed.header["player"], "Steve")

    def test_rejects(self):
        good = frame()
        cases = {
            "too short": good[:3],
            "truncated header": good[:10],
            "wrong version": frame(version=2),
            "zero header": struct.pack(">BBH", 1, 0, 0) + b"\x00\x00",
            "oversize header": struct.pack(">BBH", 1, 0, 5000) + b"{" * 5000,
            "header length past end": struct.pack(">BBH", 1, 0, 200) + b"{}",
            "not json": struct.pack(">BBH", 1, 0, 3) + b"abc",
            "header not object": struct.pack(">BBH", 1, 0, 2) + b"[]",
            "odd pcm": frame(pcm=b"\x01"),
            "no utterance id": frame(header={"seq": 0}),
            "bool seq": frame(header={"utterance_id": "u", "seq": True}),
            "negative seq": frame(header={"utterance_id": "u", "seq": -1}),
            "empty non-final": frame(pcm=b""),
        }
        for name, data in cases.items():
            with self.subTest(name):
                with self.assertRaises(FrameError):
                    parse_audio_frame(data)


class AssemblerTests(unittest.TestCase):
    def test_joins_in_seq_order_and_ignores_duplicates(self):
        a = UtteranceAssembler(max_pcm_bytes=10_000)
        self.assertIsNone(a.add(parse_audio_frame(frame(seq=1, pcm=b"BB"))))
        self.assertIsNone(a.add(parse_audio_frame(frame(seq=0, pcm=b"AA"))))
        self.assertIsNone(a.add(parse_audio_frame(frame(seq=1, pcm=b"XX"))))
        self.assertIsNone(a.add(parse_audio_frame(frame("u2", seq=0, pcm=b"ZZ"))))
        self.assertEqual(a.add(parse_audio_frame(frame(seq=2, final=True, pcm=b"CC"))), b"AABBCC")
        self.assertEqual(a.add(parse_audio_frame(frame("u2", seq=1, final=True, pcm=b""))), b"ZZ")

    def test_keeps_only_the_newest_audio_past_the_cap(self):
        a = UtteranceAssembler(max_pcm_bytes=4)
        a.add(parse_audio_frame(frame(seq=0, pcm=b"1111")))
        a.add(parse_audio_frame(frame(seq=1, pcm=b"22")))
        self.assertEqual(a.add(parse_audio_frame(frame(seq=2, final=True, pcm=b"33"))), b"2233")
        self.assertEqual(a.add(parse_audio_frame(frame("big", seq=0, final=True, pcm=b"abcdefgh"))), b"efgh")

    def test_open_utterances_are_bounded_and_expire(self):
        a = UtteranceAssembler(max_pcm_bytes=1000)
        for i in range(pool_v2.MAX_OPEN_UTTERANCES_PER_CLIENT + 5):
            a.add(parse_audio_frame(frame(f"u{i}", pcm=b"..")), now=100.0 + i * 0.001)
        self.assertEqual(len(a._open), pool_v2.MAX_OPEN_UTTERANCES_PER_CLIENT)
        self.assertNotIn("u0", a._open)
        a.add(parse_audio_frame(frame("late", pcm=b"..")), now=100.0 + pool_v2.OPEN_UTTERANCE_TTL_SECONDS + 1)
        self.assertEqual(list(a._open), ["late"])
        reasons = [(d["utterance_id"], d["reason"]) for d in a.take_dropped()]
        self.assertEqual(reasons[:5], [(f"u{i}", "too_many_open_utterances") for i in range(5)])
        self.assertEqual({r for _, r in reasons[5:]}, {"expired"})
        self.assertEqual(a.take_dropped(), [])

    def test_frames_per_utterance_are_capped(self):
        a = UtteranceAssembler(max_pcm_bytes=10_000_000)
        for seq in range(pool_v2.MAX_FRAMES_PER_UTTERANCE):
            a.add(parse_audio_frame(frame(seq=seq, pcm=b"..")))
        self.assertIsNone(a.add(parse_audio_frame(frame(seq=pool_v2.MAX_FRAMES_PER_UTTERANCE, pcm=b".."))))
        self.assertEqual(a._open, {})
        self.assertEqual(a.take_dropped(), [
            {"utterance_id": "u1", "reason": "too_many_frames", "player": "Steve", "session_id": "s1"}])

    def test_total_open_bytes_per_client_are_capped(self):
        a = UtteranceAssembler(max_pcm_bytes=100)
        a.add(parse_audio_frame(frame("old", pcm=b"." * 100)), now=1.0)
        a.add(parse_audio_frame(frame("mid", pcm=b"." * 100)), now=2.0)
        a.add(parse_audio_frame(frame("new", pcm=b"." * 60)), now=3.0)
        self.assertEqual(sorted(a._open), ["mid", "new"])
        self.assertEqual([d["reason"] for d in a.take_dropped()], ["client_audio_cap"])
        self.assertEqual(sum(e["bytes"] for e in a._open.values()), 160)


class MetricsTests(unittest.TestCase):
    def test_stage_percentiles_and_window(self):
        m = StageMetrics()
        m.record(9999, 9999, 9999, now=1000.0 - pool_v2.METRICS_WINDOW_SECONDS - 1)
        for i in range(1, 101):
            m.record(i, i * 2, i * 3, now=1000.0)
        snap = m.snapshot(now=1000.0)
        self.assertEqual(snap["samples"], 100)
        self.assertEqual((snap["queueMsP50"], snap["queueMsP95"]), (50, 95))
        self.assertEqual((snap["sttMsP50"], snap["totalMsP95"]), (100, 285))
        self.assertEqual(StageMetrics().snapshot()["samples"], 0)

    def test_client_metrics(self):
        self.assertEqual(parse_client_metrics({"e2e_ms": {"p50": 400, "p95": 900.5, "samples": 10}}),
                         {"p50": 400.0, "p95": 900.5, "samples": 10})
        for bad in [{}, {"e2e_ms": []}, {"e2e_ms": {"p50": 1, "p95": 2}},
                    {"e2e_ms": {"p50": -1, "p95": 2, "samples": 1}},
                    {"e2e_ms": {"p50": float("nan"), "p95": 2, "samples": 1}},
                    {"e2e_ms": {"p50": 1, "p95": 10**9, "samples": 1}},
                    {"e2e_ms": {"p50": True, "p95": 2, "samples": 1}}]:
            self.assertIsNone(parse_client_metrics(bad))
        agg = ClientE2eMetrics()
        agg.record("a", {"p50": 100, "p95": 200, "samples": 30}, now=10.0)
        agg.record("b", {"p50": 500, "p95": 1000, "samples": 10}, now=10.0)
        agg.record("old", {"p50": 9, "p95": 9, "samples": 999}, now=10.0 - pool_v2.METRICS_WINDOW_SECONDS - 1)
        self.assertEqual(agg.snapshot(now=10.0), {"p50": 200, "p95": 400, "samples": 40})


class ClientIpTests(unittest.TestCase):
    trusted = [ipaddress.ip_network("127.0.0.1/32"), ipaddress.ip_network("10.0.0.0/8")]

    def test_forwarded_for_only_from_trusted_peer(self):
        self.assertEqual(client_ip("127.0.0.1", "1.2.3.4, 5.6.7.8", self.trusted), "5.6.7.8")
        self.assertEqual(client_ip("10.1.2.3", "9.9.9.9", self.trusted), "9.9.9.9")
        self.assertEqual(client_ip("8.8.8.8", "1.2.3.4", self.trusted), "8.8.8.8")
        self.assertEqual(client_ip("127.0.0.1", "garbage", self.trusted), "127.0.0.1")
        self.assertEqual(client_ip("127.0.0.1", "1.2.3.4", []), "127.0.0.1")
        self.assertEqual(client_ip("127.0.0.1", None, self.trusted), "127.0.0.1")

    def test_connection_ip_reads_every_forwarded_for_line(self):
        from types import SimpleNamespace
        from starlette.datastructures import Headers
        conn = SimpleNamespace(
            client=SimpleNamespace(host="127.0.0.1"),
            headers=Headers(raw=[(b"x-forwarded-for", b"6.6.6.6"), (b"x-forwarded-for", b"1.2.3.4, 9.9.9.9")]))
        self.assertEqual(main._connection_ip(conn), "9.9.9.9")
        conn.headers = Headers(raw=[])
        self.assertEqual(main._connection_ip(conn), "127.0.0.1")


class FakeSocket:
    def __init__(self):
        self.sent = []
        self.closed = None

    async def send_json(self, message):
        self.sent.append(message)

    async def close(self, code=1000):
        self.closed = code


def fresh_manager():
    manager = main.WebSocketManager()
    manager.config = main.config
    return manager


class WebSocketAuthTests(unittest.TestCase):
    """Drives the real /ws endpoint without the lifespan (no model is loaded)."""

    def setUp(self):
        main._auth_failures.clear()
        self.manager = fresh_manager()
        self.manager._processing_queue = asyncio.Queue(maxsize=10)
        self._old_manager = main.ws_manager
        main.ws_manager = self.manager
        self.client = TestClient(main.app)
        self.real_time = pool_v2.time.time

    def tearDown(self):
        main.ws_manager = self._old_manager
        pool_v2.time.time = self.real_time

    def auth(self, ws, **fields):
        ws.send_json({"type": "auth", "license_key": LICENSE, "client_version": "3.12.0", **fields})
        return ws.receive_json()

    def test_ticket_client_authenticates_without_server_key(self):
        with self.client.websocket_connect("/ws/c1") as ws:
            reply = self.auth(ws, ticket=make_ticket(now=pool_v2.time.time()), protocol=2)
            self.assertEqual(reply["type"], "auth_success")
            self.assertEqual(reply["protocol"], 2)
            self.assertEqual(set(reply["capabilities"]), {"binary_audio_v1", "reassign", "client_metrics"})
            self.assertTrue(self.manager.is_ticket_client("c1"))
            self.assertEqual(self.manager.connected_fingerprints(), [FP])

    def test_ticket_failures_close_with_1008(self):
        now = pool_v2.time.time()
        cases = {
            "ticket_wrong_processor": make_ticket(pid=PID + 1, now=now),
            "ticket_expired": make_ticket(iat=int(now) - 700, exp=int(now) - 10),
            "ticket_invalid": make_ticket(fp=hashlib.sha256(b"other").hexdigest(), now=now),
        }
        for reason, ticket in cases.items():
            with self.subTest(reason):
                with self.client.websocket_connect(f"/ws/{reason}") as ws:
                    self.assertEqual(self.auth(ws, ticket=ticket), {"type": "auth_failed", "reason": reason})
                    with self.assertRaises(WebSocketDisconnect) as closed:
                        ws.receive_json()
                    self.assertEqual(closed.exception.code, 1008)
                self.assertNotIn(reason, self.manager.active_connections)

    def test_non_ascii_ticket_is_refused_audited_and_counted(self):
        audits = []
        real_emit = main.pool_audit_emit
        main.pool_audit_emit = lambda cfg, event, cid, fp, **kw: audits.append((event, kw.get("reason")))
        try:
            with self.client.websocket_connect("/ws/nonascii") as ws:
                _, payload, sig = VECTOR["ticket"].split(".")
                reply = self.auth(ws, ticket=f"v1.{payload}é.{sig}")
                self.assertEqual(reply, {"type": "auth_failed", "reason": "ticket_invalid"})
                with self.assertRaises(WebSocketDisconnect) as closed:
                    ws.receive_json()
                self.assertEqual(closed.exception.code, 1008)
        finally:
            main.pool_audit_emit = real_emit
        self.assertIn(("auth_failed", "ticket_invalid"), audits)
        self.assertEqual(sum(main._auth_failures_recent(ip) for ip in list(main._auth_failures)), 1)

    def test_ticket_auth_off_without_ticket_key(self):
        old = main.pool_v2
        main.pool_v2 = {**old, "ticket_key": None}
        try:
            with self.client.websocket_connect("/ws/nokey") as ws:
                reply = self.auth(ws, ticket=make_ticket(now=pool_v2.time.time()))
                self.assertEqual(reply, {"type": "auth_failed", "reason": "ticket_invalid"})
        finally:
            main.pool_v2 = old

    def test_ticket_with_a_valid_server_key_still_needs_a_valid_ticket(self):
        with self.client.websocket_connect("/ws/mixed") as ws:
            reply = self.auth(ws, ticket="v1.x.y", server_key=V1_SERVER_KEY)
            self.assertEqual(reply["reason"], "ticket_invalid")

    def test_v1_client_unchanged(self):
        with self.client.websocket_connect("/ws/old") as ws:
            reply = self.auth(ws, server_key=V1_SERVER_KEY)
            self.assertEqual(reply["type"], "auth_success")
            self.assertFalse(self.manager.is_ticket_client("old"))
        with self.client.websocket_connect("/ws/oldbad") as ws:
            self.assertEqual(self.auth(ws, server_key="wrong")["reason"], "Invalid server key")

    def test_server_key_refused_in_ticket_only_pools(self):
        old_monitor = main.cdn_load_monitor
        try:
            for pool, refused in [("standard", True), ("dedicated", True), ("legacy-default", False), ("legacy-hv", False)]:
                with self.subTest(pool):
                    main.cdn_load_monitor = CdnLoadMonitor(self.manager, main.config)
                    asyncio.run(main.cdn_load_monitor.apply_directory_response({"pool": pool}))
                    with self.client.websocket_connect(f"/ws/v1-{pool}") as ws:
                        reply = self.auth(ws, server_key=V1_SERVER_KEY)
                        if refused:
                            self.assertEqual(reply, {"type": "auth_failed", "reason": "ticket_required"})
                            with self.assertRaises(WebSocketDisconnect) as closed:
                                ws.receive_json()
                            self.assertEqual(closed.exception.code, 1008)
                        else:
                            self.assertEqual(reply["type"], "auth_success")
                    with self.client.websocket_connect(f"/ws/t-{pool}") as ws:
                        self.assertEqual(self.auth(ws, ticket=make_ticket(now=pool_v2.time.time()))["type"], "auth_success")
        finally:
            main.cdn_load_monitor = old_monitor

    def test_config_pool_decides_before_the_worker_answers(self):
        load = main.config["pool_server_load"]
        old_monitor = main.cdn_load_monitor
        main.cdn_load_monitor = None
        try:
            load["pool"] = "dedicated"
            with self.client.websocket_connect("/ws/v1-config") as ws:
                self.assertEqual(self.auth(ws, server_key=V1_SERVER_KEY)["reason"], "ticket_required")
        finally:
            load.pop("pool", None)
            main.cdn_load_monitor = old_monitor

    def test_dropped_utterances_are_reported_to_the_plugin(self):
        with self.client.websocket_connect("/ws/many") as ws:
            self.auth(ws, ticket=make_ticket(now=pool_v2.time.time()))
            for i in range(pool_v2.MAX_OPEN_UTTERANCES_PER_CLIENT + 1):
                ws.send_bytes(frame(f"u{i}", header={"player": f"P{i}", "session_id": f"s{i}",
                                                     "utterance_id": f"u{i}", "seq": 0}))
            self.assertEqual(ws.receive_json(), {
                "type": "processing_error", "reason": "too_many_open_utterances",
                "utterance_id": "u0", "player": "P0", "session_id": "s0"})

    def test_binary_frame_before_auth_is_refused(self):
        with self.client.websocket_connect("/ws/early") as ws:
            ws.send_bytes(frame(final=True))
            with self.assertRaises(WebSocketDisconnect) as closed:
                ws.receive_json()
            self.assertEqual(closed.exception.code, 1008)
        self.assertEqual(self.manager._processing_queue.qsize(), 0)

    def test_binary_audio_and_session_config_reach_the_queue(self):
        pcm = struct.pack("<1600h", *range(1600))
        with self.client.websocket_connect("/ws/bin") as ws:
            self.auth(ws, ticket=make_ticket(now=pool_v2.time.time()))
            ws.send_json({"type": "session_config", "profanity_words": ["banana"],
                          "language_word_lists": {"en": {"PROFANITY": ["potato"]}},
                          "partial_match": False, "case_sensitive": True})
            ws.send_bytes(frame(seq=1, pcm=pcm[1600:]))
            ws.send_bytes(frame(seq=0, pcm=pcm[:1600]))
            ws.send_bytes(frame(seq=2, final=True, pcm=b""))
            ws.send_bytes(b"\x01\x00")
            self.assertEqual(ws.receive_json(), {"type": "error", "reason": "bad_frame"})
            ws.send_json({"type": "client_metrics", "e2e_ms": {"p50": 300, "p95": 700, "samples": 5}})
            ws.send_json({"type": "ping", "timestamp": 1})
            self.assertEqual(ws.receive_json()["type"], "pong")
            self.assertEqual(self.manager.client_e2e.snapshot()["samples"], 5)
        job = self.manager._processing_queue.get_nowait()
        with wave.open(io.BytesIO(job["final_audio"])) as wf:
            self.assertEqual((wf.getframerate(), wf.getnchannels(), wf.getsampwidth()), (16000, 1, 2))
            self.assertEqual(wf.readframes(wf.getnframes()), pcm)
        self.assertEqual(job["profanity_words"], ["banana"])
        self.assertEqual(job["language_word_lists"], {"en": {"PROFANITY": ["potato"]}})
        self.assertEqual((job["partial_match"], job["case_sensitive"]), (False, True))
        self.assertEqual((job["player_name"], job["session_id"], job["language_hint"]), ("Steve", "s1", "en"))
        self.assertIn("received_at", job)

    def test_per_client_queue_cap_applies_to_binary_audio(self):
        self.manager._per_client_queue_max = 1
        pcm = b"\x01\x00" * 1600
        with self.client.websocket_connect("/ws/cap") as ws:
            self.auth(ws, ticket=make_ticket(now=pool_v2.time.time()))
            ws.send_bytes(frame("a", final=True, pcm=pcm))
            ws.send_bytes(frame("b", final=True, pcm=pcm))
            self.assertEqual(ws.receive_json()["reason"], "queue_full")
        self.assertEqual(self.manager._processing_queue.qsize(), 1)


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.manager = fresh_manager()
        self.sockets = {}
        for cid, fp, ticket in [("t1", "a" * 64, True), ("t2", "b" * 64, True), ("old", "a" * 64, False)]:
            self.sockets[cid] = FakeSocket()
            self.manager.register(cid, self.sockets[cid])
            self.manager.set_client_license(cid, fp, "")
            if ticket:
                self.manager.mark_ticket_client(cid, fp, "standard")
        self.monitor = CdnLoadMonitor(self.manager, main.config)

    def run_async(self, coro):
        return asyncio.run(coro)

    def test_move_reaches_only_ticket_clients_with_that_fp(self):
        self.run_async(self.monitor.apply_directory_response(
            {"ok": True, "state": "active", "commands": [{"type": "reassign", "fps": ["a" * 64], "reason": "move"}]}))
        self.assertEqual(self.sockets["t1"].sent, [{"type": "reassign", "reason": "move", "delay_ms": 2000}])
        self.assertEqual(self.sockets["t2"].sent, [])
        self.assertEqual(self.sockets["old"].sent, [])

    def test_commands_are_acked_and_a_resent_one_is_not_run_twice(self):
        move = {"type": "reassign", "fps": ["a" * 64], "reason": "move", "id": 41}
        self.run_async(self.monitor.apply_directory_response({"state": "active", "commands": [move, {"type": "explode", "id": 42}]}))
        self.assertEqual(len(self.sockets["t1"].sent), 1)
        self.assertEqual(self.monitor._pending_acks, [41, 42])
        self.run_async(self.monitor.apply_directory_response({"state": "active", "commands": [move]}))
        self.assertEqual(len(self.sockets["t1"].sent), 1)
        self.assertEqual(self.monitor._pending_acks, [41, 42, 41])

    def test_tick_sends_acks_and_keeps_them_when_the_report_fails(self):
        import app.cdn_load as cdn_load
        sent, replies = [], []

        def fake_http(method, url, bearer, body=None, timeout=10.0, extra_headers=None):
            sent.append(json.loads(body)["ackCommandIds"])
            return replies.pop(0)

        cfg = {**main.config, "pool_server": True, "pool_server_load": {
            "directory_load_url": "https://example.invalid/load", "report_key": "k",
            "server_id": PID, "server_ip": "ws://x:1", "pool": "dedicated"}}
        self.manager._processing_queue = asyncio.Queue()
        monitor = CdnLoadMonitor(self.manager, cfg)
        real = cdn_load._http_json
        cdn_load._http_json = fake_http
        try:
            replies.extend([
                (200, {"state": "active", "pool": "dedicated", "commands": [{"type": "reassign", "fps": [], "id": 7}]}),
                (502, None),
                (200, {"state": "active", "pool": "dedicated", "commands": []}),
                (200, {"state": "active", "pool": "dedicated", "commands": []}),
            ])
            for _ in range(4):
                self.run_async(monitor._tick())
        finally:
            cdn_load._http_json = real
        self.assertEqual(sent, [[], [7], [7], []])

    def test_moving_into_a_ticket_only_pool_closes_server_key_clients(self):
        self.run_async(self.monitor.apply_directory_response({"ok": True, "state": "active", "pool": "dedicated"}))
        self.assertEqual(self.sockets["old"].closed, 1008)
        self.assertNotIn("old", self.manager.active_connections)
        self.assertEqual({c for c in ("t1", "t2") if c in self.manager.active_connections}, {"t1", "t2"})
        self.assertIsNone(self.sockets["t1"].closed)

    def test_unknown_and_malformed_commands_are_ignored(self):
        self.run_async(self.monitor.apply_directory_response(
            {"commands": [{"type": "explode"}, "x", {"type": "reassign", "fps": "a" * 64}]}))
        self.assertTrue(all(not s.sent for s in self.sockets.values()))

    def test_drain_tells_everyone_once_a_minute(self):
        draining = {"ok": True, "state": "draining", "commands": []}
        self.run_async(self.monitor.apply_directory_response(draining))
        self.assertEqual(self.sockets["t1"].sent, [{"type": "reassign", "reason": "drain", "delay_ms": 30000}])
        self.assertEqual(self.sockets["old"].sent[0]["type"], "rebalance")
        self.assertEqual(self.sockets["old"].sent[0]["reason"], "drain")
        self.run_async(self.monitor.apply_directory_response(draining))
        self.assertEqual(len(self.sockets["t1"].sent), 1)
        self.assertEqual(len(self.sockets["old"].sent), 1)

    def test_rebalance_sends_reassign_to_ticket_clients_and_rebalance_to_v1(self):
        payload = {"reason": "load", "serverLoad": 90, "bestOtherLoad": 10}
        self.run_async(self.monitor._signal_move("t1", "rebalance", 5000, payload))
        self.run_async(self.monitor._signal_move("old", "rebalance", 5000, payload))
        self.assertEqual(self.sockets["t1"].sent, [{"type": "reassign", "reason": "rebalance", "delay_ms": 5000}])
        self.assertEqual(self.sockets["old"].sent, [{"type": "rebalance", **payload}])

    def test_own_balancing_only_in_legacy_default(self):
        cases = [
            ({"state": "active", "pool": "legacy-default"}, True),
            ({"state": "active", "pool": "standard"}, False),
            ({"state": "active", "pool": "dedicated"}, False),
            ({"state": "active", "pool": "legacy-hv"}, False),
        ]
        for response, expected in cases:
            monitor = CdnLoadMonitor(self.manager, main.config)
            self.run_async(monitor.apply_directory_response(response))
            self.assertEqual(monitor.runs_own_balancing(), expected, response["pool"])

    def test_old_worker_without_pool_falls_back_to_config_pool(self):
        for config_pool, expected in [("default", True), ("high_volume", False)]:
            cfg = {**main.config, "pool_server": True, "pool_server_load": {
                "directory_load_url": "https://example.invalid/load", "report_key": "k",
                "server_id": PID, "server_ip": "ws://x:1", "pool": config_pool}}
            monitor = CdnLoadMonitor(self.manager, cfg)
            self.run_async(monitor.apply_directory_response({"ok": True}))
            self.assertEqual(monitor.runs_own_balancing(), expected, config_pool)

    def test_tick_skips_rebalance_outside_legacy_default(self):
        """A busy processor in the standard pool must not fetch peers or signal clients."""
        import app.cdn_load as cdn_load
        calls = []

        def fake_http(method, url, bearer, body=None, timeout=10.0, extra_headers=None):
            calls.append(method)
            if method == "POST":
                return 200, {"ok": True, "state": "active", "commands": [], "pool": self.pool}
            return 200, {"servers": [{"serverId": 9, "serverIp": "ws://peer:1", "serverLoad": 1}],
                         "highVolumeServers": []}

        cfg = {**main.config, "pool_server": True, "pool_server_load": {
            "directory_load_url": "https://example.invalid/load", "report_key": "k",
            "server_id": PID, "server_ip": "ws://x:1", "pool": "default"}}
        self.manager._processing_queue = asyncio.Queue()
        for _ in range(500):
            self.manager._processing_queue.put_nowait(object())
        real = cdn_load._http_json
        cdn_load._http_json = fake_http
        try:
            for pool, expect_fetch in [("standard", False), ("legacy-default", True)]:
                self.pool = pool
                calls.clear()
                monitor = CdnLoadMonitor(self.manager, cfg)
                self.run_async(monitor._tick())
                self.assertEqual("GET" in calls, expect_fetch, pool)
        finally:
            cdn_load._http_json = real

    def test_report_carries_v2_fields(self):
        sent = {}

        def fake_http(method, url, bearer, body=None, timeout=10.0, extra_headers=None):
            sent.clear()
            sent.update(json.loads(body))
            sent["_raw"], sent["_headers"] = body, extra_headers
            return 200, {"ok": True, "state": "active", "commands": []}

        import app.cdn_load as cdn_load
        real = cdn_load._http_json
        cdn_load._http_json = fake_http
        cfg = {**main.config, "pool_server": True, "pool_server_load": {
            "directory_load_url": "https://example.invalid/load", "report_key": "k",
            "server_id": PID, "server_ip": "ws://x:1"}}
        self.manager._processing_queue = asyncio.Queue()
        try:
            body = self.run_async(cdn_load.post_load_report(self.manager, cfg))
        finally:
            cdn_load._http_json = real
        self.assertEqual(body["state"], "active")
        self.assertEqual(sent["fingerprints"], ["a" * 64, "b" * 64])
        self.assertEqual(sent["v2Clients"], 2)
        self.assertIn("queueMsP95", sent["stages"])
        self.assertEqual(sent["clientE2e"]["samples"], 0)
        self.assertIs(sent["ticketAuth"], True)
        self.assertLess(abs(sent["timestamp"] - pool_v2.time.time()), 5)
        # X-VS-Signature: hex HMAC-SHA256(this processor's ticket key, the exact bytes sent).
        expected = hmac.new(bytes.fromhex(KEY_HEX), sent["_raw"], hashlib.sha256).hexdigest()
        self.assertEqual(sent["_headers"], {"X-VS-Signature": expected})

        cdn_load._http_json = fake_http
        try:
            self.run_async(cdn_load.post_load_report(self.manager, {**cfg, "pool_v2": {"ticket_key": ""}}))
        finally:
            cdn_load._http_json = real
        self.assertIs(sent["ticketAuth"], False)
        self.assertEqual(sent["_headers"], {})


class HttpJsonTests(unittest.TestCase):
    def test_sends_pre_encoded_bytes_unchanged_with_extra_headers(self):
        import app.cdn_load as cdn_load
        captured = {}

        class Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b'{"ok":true}'

        def fake_urlopen(req, timeout):
            captured["data"], captured["headers"] = req.data, dict(req.header_items())
            return Resp()

        real = cdn_load.urllib.request.urlopen
        cdn_load.urllib.request.urlopen = fake_urlopen
        try:
            raw = b'{"a":1,"b":"x"}'
            status, body = cdn_load._http_json("POST", "https://example.invalid/load", "k", raw, 10.0, {"X-VS-Signature": "ab"})
        finally:
            cdn_load.urllib.request.urlopen = real
        self.assertEqual((status, body), (200, {"ok": True}))
        self.assertEqual(captured["data"], raw)
        self.assertEqual(captured["headers"]["X-vs-signature"], "ab")
        self.assertEqual(captured["headers"]["Content-type"], "application/json")


class ConfigTests(unittest.TestCase):
    def test_validator(self):
        from app.config_validator import ConfigValidator
        base = {"server": {"port": 1, "server_key": "k"}, "transcription": {"model": "m"}}

        def errors(pool_v2_block, server_id=PID):
            cfg = {**base, "pool_server_load": {"server_id": server_id}, "pool_v2": pool_v2_block}
            return ConfigValidator().validate(cfg)[1]

        self.assertEqual(errors({"ticket_key": KEY_HEX, "trusted_proxies": ["127.0.0.1", "10.0.0.0/8"]}), [])
        self.assertEqual(errors({"ticket_key": ""}, server_id=0), [])
        self.assertTrue(errors({"ticket_key": "abc"}))
        self.assertTrue(errors({"ticket_key": KEY_HEX}, server_id=0))
        self.assertTrue(errors({"trusted_proxies": ["not-an-ip"]}))
        self.assertTrue(errors({"trusted_proxies": "127.0.0.1"}))


if __name__ == "__main__":
    unittest.main()
