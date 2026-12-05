"""Pool v2: ticket auth, binary audio frames and latency metrics.

The Worker (pandascript-api) hands each plugin a ticket for one processor. The processor
checks it locally instead of the shared pool key and the per-connection license call.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import io
import ipaddress
import json
import math
import re
import struct
import time
import wave
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

TICKET_PREFIX = "v1"
# The Worker issues tickets for 10 minutes; anything promising longer is not one of ours.
TICKET_MAX_LIFETIME_SECONDS = 3600

FRAME_VERSION = 1
FRAME_FLAG_FINAL = 0x01
FRAME_HEADER_MAX_BYTES = 4096
FRAME_MAX_SEQ = 100_000
PCM_SAMPLE_RATE = 16000
PCM_BYTES_PER_MS = PCM_SAMPLE_RATE * 2 / 1000.0

# Open (not yet final) utterances one client may hold, and how long an unfinished one lives.
# One socket carries a whole Minecraft server, with one open utterance per player speaking
# right now, so this is sized for a busy server; the byte cap below is the memory bound.
MAX_OPEN_UTTERANCES_PER_CLIENT = 32
OPEN_UTTERANCE_TTL_SECONDS = 60.0
# 30 s of audio in 20 ms frames. Tiny frames would otherwise cost far more memory than audio.
MAX_FRAMES_PER_UTTERANCE = 1500
# All open utterances of one client together, as a multiple of one utterance's cap.
CLIENT_OPEN_BYTES_FACTOR = 4

METRICS_WINDOW_SECONDS = 600.0
METRICS_MAX_SAMPLES = 20000
CLIENT_METRIC_MAX_MS = 600_000
CLIENT_METRIC_MAX_SAMPLES = 1_000_000

_B64URL = re.compile(r"^[A-Za-z0-9_-]+$")
_FP = re.compile(r"^[0-9a-f]{64}$")


def pool_v2_settings(config: dict) -> dict[str, Any]:
    """ticket_key: bytes, or None when ticket auth is off. trusted_proxies: list of networks."""
    block = config.get("pool_v2")
    if not isinstance(block, dict):
        block = {}
    key_hex = block.get("ticket_key")
    ticket_key = None
    if isinstance(key_hex, str) and key_hex.strip():
        ticket_key = bytes.fromhex(key_hex.strip())
    proxies = []
    for raw in block.get("trusted_proxies") or []:
        proxies.append(ipaddress.ip_network(str(raw).strip(), strict=False))
    return {"ticket_key": ticket_key, "trusted_proxies": proxies}


def ticket_key_for_processor(master_secret: bytes, processor_id: int, key_version: int) -> bytes:
    """key_pid = HMAC-SHA256(master, "vs-ticket:<pid>:<version>"). Only the Worker holds the
    master; the dashboard shows each processor its key, and rotating it bumps the version."""
    return hmac.new(master_secret, f"vs-ticket:{processor_id}:{key_version}".encode("ascii"), hashlib.sha256).digest()


def _b64url_decode(part: str) -> bytes:
    if not part or not _B64URL.fullmatch(part):
        raise ValueError("not base64url")
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


@dataclass(frozen=True)
class TicketResult:
    ok: bool
    reason: str = ""
    pool: str = ""
    pid: int = 0
    exp: int = 0


def _parse_ticket_payload(payload_part: str) -> Optional[dict]:
    try:
        payload = json.loads(_b64url_decode(payload_part).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, binascii.Error):
        return None
    return payload if isinstance(payload, dict) else None


def _int_field(payload: dict, name: str) -> Optional[int]:
    value = payload.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_ticket(
    ticket: Any,
    ticket_key: Optional[bytes],
    own_processor_id: int,
    license_fingerprint: str,
    now: Optional[float] = None,
) -> TicketResult:
    """Fail closed: anything other than a well-formed, correctly signed, unexpired ticket for
    this processor and this license is refused with ticket_invalid / ticket_expired /
    ticket_wrong_processor."""
    if not ticket_key:
        return TicketResult(False, "ticket_invalid")
    if not isinstance(ticket, str) or len(ticket) > 2048:
        return TicketResult(False, "ticket_invalid")
    parts = ticket.split(".")
    if len(parts) != 3 or parts[0] != TICKET_PREFIX:
        return TicketResult(False, "ticket_invalid")
    _, payload_part, sig_part = parts
    # Checked before the HMAC: a non-ASCII payload would otherwise raise on .encode("ascii")
    # and drop the socket without an audit entry or a counted failure.
    if not _B64URL.fullmatch(payload_part):
        return TicketResult(False, "ticket_invalid")
    try:
        sig = _b64url_decode(sig_part)
    except (ValueError, binascii.Error):
        return TicketResult(False, "ticket_invalid")
    expected = hmac.new(ticket_key, payload_part.encode("ascii"), hashlib.sha256).digest()
    if not hmac.compare_digest(expected, sig):
        # A ticket signed for another processor fails here too; say so when the (unverified)
        # payload names another pid, so the plugin knows to ask for a new assignment.
        payload = _parse_ticket_payload(payload_part)
        pid = _int_field(payload, "pid") if payload else None
        if pid is not None and pid != own_processor_id:
            return TicketResult(False, "ticket_wrong_processor")
        return TicketResult(False, "ticket_invalid")

    payload = _parse_ticket_payload(payload_part)
    if payload is None or payload.get("v") != 1:
        return TicketResult(False, "ticket_invalid")
    pid = _int_field(payload, "pid")
    iat = _int_field(payload, "iat")
    exp = _int_field(payload, "exp")
    fp = payload.get("fp")
    pool = payload.get("pool")
    if pid is None or iat is None or exp is None or not isinstance(fp, str) or not isinstance(pool, str):
        return TicketResult(False, "ticket_invalid")
    current = time.time() if now is None else now
    if exp <= current:
        return TicketResult(False, "ticket_expired")
    if exp - current > TICKET_MAX_LIFETIME_SECONDS or exp <= iat:
        return TicketResult(False, "ticket_invalid")
    if pid != own_processor_id:
        return TicketResult(False, "ticket_wrong_processor")
    if not _FP.match(fp) or not license_fingerprint or not hmac.compare_digest(fp, license_fingerprint):
        return TicketResult(False, "ticket_invalid")
    return TicketResult(True, pool=pool, pid=pid, exp=exp)


class FrameError(ValueError):
    pass


@dataclass(frozen=True)
class AudioFrame:
    is_final: bool
    header: dict
    pcm: bytes
    utterance_id: str
    seq: int


def parse_audio_frame(data: bytes) -> AudioFrame:
    """byte 0 version, byte 1 flags (bit0 final), bytes 2-3 header length (BE), JSON header,
    then PCM s16le mono 16 kHz."""
    if len(data) < 4:
        raise FrameError("frame too short")
    version, flags, header_len = struct.unpack(">BBH", data[:4])
    if version != FRAME_VERSION:
        raise FrameError(f"unsupported frame version {version}")
    if header_len == 0 or header_len > FRAME_HEADER_MAX_BYTES:
        raise FrameError("bad header length")
    if 4 + header_len > len(data):
        raise FrameError("truncated header")
    try:
        header = json.loads(data[4:4 + header_len].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise FrameError("header is not JSON")
    if not isinstance(header, dict):
        raise FrameError("header is not an object")
    pcm = data[4 + header_len:]
    if len(pcm) % 2:
        raise FrameError("odd PCM length")
    is_final = bool(flags & FRAME_FLAG_FINAL)
    if not pcm and not is_final:
        raise FrameError("empty frame")
    utterance_id = header.get("utterance_id")
    if not isinstance(utterance_id, str) or not utterance_id or len(utterance_id) > 128:
        raise FrameError("missing utterance_id")
    seq = header.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0 or seq > FRAME_MAX_SEQ:
        raise FrameError("bad seq")
    return AudioFrame(is_final, header, pcm, utterance_id, seq)


def pcm_to_wav(pcm: bytes, sample_rate: int = PCM_SAMPLE_RATE) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return out.getvalue()


class UtteranceAssembler:
    """Collects one client's binary frames per utterance and joins them in seq order.

    Utterances it has to give up (too many open, too many bytes, too many frames, expired)
    are listed by take_dropped() so the caller can tell the plugin."""

    def __init__(self, max_pcm_bytes: int):
        self.max_pcm_bytes = max_pcm_bytes
        self.max_open_bytes = CLIENT_OPEN_BYTES_FACTOR * max_pcm_bytes
        self._open: dict[str, dict] = {}
        self._dropped: list[dict] = []

    def add(self, frame: AudioFrame, now: Optional[float] = None) -> Optional[bytes]:
        """Returns the whole utterance's PCM when the frame is final, else None. Audio past
        max_pcm_bytes is cut from the start, as the JSON path does."""
        current = time.monotonic() if now is None else now
        self._expire(current)
        entry = self._open.get(frame.utterance_id)
        if entry is None:
            if len(self._open) >= MAX_OPEN_UTTERANCES_PER_CLIENT:
                self._drop(self._oldest(), "too_many_open_utterances")
            entry = {"started": current, "frames": {}, "bytes": 0, "header": frame.header}
            self._open[frame.utterance_id] = entry
        if frame.seq not in entry["frames"]:
            if len(entry["frames"]) >= MAX_FRAMES_PER_UTTERANCE:
                self._drop(frame.utterance_id, "too_many_frames")
                return None
            entry["frames"][frame.seq] = frame.pcm
            entry["bytes"] += len(frame.pcm)
            self._trim(entry)
            self._cap_open_bytes(frame.utterance_id)
        if not frame.is_final:
            return None
        del self._open[frame.utterance_id]
        return b"".join(entry["frames"][seq] for seq in sorted(entry["frames"]))

    def take_dropped(self) -> list[dict]:
        """[{utterance_id, reason, player, session_id}] given up since the last call."""
        dropped, self._dropped = self._dropped, []
        return dropped

    def _oldest(self, exclude: Optional[str] = None) -> Optional[str]:
        candidates = [uid for uid in self._open if uid != exclude]
        return min(candidates, key=lambda uid: self._open[uid]["started"]) if candidates else None

    def _drop(self, utterance_id: Optional[str], reason: str) -> None:
        entry = self._open.pop(utterance_id, None) if utterance_id is not None else None
        if entry is None:
            return
        header = entry["header"]
        self._dropped.append({
            "utterance_id": utterance_id,
            "reason": reason,
            "player": header.get("player") if isinstance(header.get("player"), str) else None,
            "session_id": header.get("session_id") if isinstance(header.get("session_id"), str) else None,
        })

    def _cap_open_bytes(self, keep: str) -> None:
        while sum(e["bytes"] for e in self._open.values()) > self.max_open_bytes:
            oldest = self._oldest(exclude=keep)
            if oldest is None:
                return
            self._drop(oldest, "client_audio_cap")

    def _trim(self, entry: dict) -> None:
        frames = entry["frames"]
        while entry["bytes"] > self.max_pcm_bytes and len(frames) > 1:
            first = min(frames)
            entry["bytes"] -= len(frames.pop(first))
        if entry["bytes"] > self.max_pcm_bytes:
            only = next(iter(frames))
            frames[only] = frames[only][-self.max_pcm_bytes:]
            entry["bytes"] = len(frames[only])

    def _expire(self, now: float) -> None:
        for uid in [u for u, e in self._open.items() if now - e["started"] > OPEN_UTTERANCE_TTL_SECONDS]:
            self._drop(uid, "expired")


def _percentile(sorted_values: list[float], pct: float) -> int:
    if not sorted_values:
        return 0
    index = max(0, min(len(sorted_values) - 1, math.ceil(pct / 100.0 * len(sorted_values)) - 1))
    return int(round(sorted_values[index]))


class StageMetrics:
    """Per final utterance: queue wait, STT time and total time on this processor."""

    def __init__(self):
        self._samples: deque = deque(maxlen=METRICS_MAX_SAMPLES)

    def record(self, queue_ms: float, stt_ms: float, total_ms: float, now: Optional[float] = None) -> None:
        self._samples.append((time.monotonic() if now is None else now, queue_ms, stt_ms, total_ms))

    def snapshot(self, now: Optional[float] = None) -> dict[str, int]:
        current = time.monotonic() if now is None else now
        while self._samples and current - self._samples[0][0] > METRICS_WINDOW_SECONDS:
            self._samples.popleft()
        rows = list(self._samples)
        queue = sorted(r[1] for r in rows)
        stt = sorted(r[2] for r in rows)
        total = sorted(r[3] for r in rows)
        return {
            "queueMsP50": _percentile(queue, 50),
            "queueMsP95": _percentile(queue, 95),
            "sttMsP50": _percentile(stt, 50),
            "sttMsP95": _percentile(stt, 95),
            "totalMsP50": _percentile(total, 50),
            "totalMsP95": _percentile(total, 95),
            "samples": len(rows),
        }


def parse_client_metrics(data: dict) -> Optional[dict[str, float]]:
    e2e = data.get("e2e_ms")
    if not isinstance(e2e, dict):
        return None
    values = {}
    for name, limit in (("p50", CLIENT_METRIC_MAX_MS), ("p95", CLIENT_METRIC_MAX_MS), ("samples", CLIENT_METRIC_MAX_SAMPLES)):
        value = e2e.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(value) or value < 0 or value > limit:
            return None
        values[name] = float(value)
    values["samples"] = int(values["samples"])
    return values


class ClientE2eMetrics:
    """Latest report per client. Percentiles from different clients can't be merged exactly,
    so the report gives the sample-weighted mean of their p50s and p95s."""

    def __init__(self):
        self._latest: dict[str, tuple[float, dict]] = {}

    def record(self, client_id: str, values: dict, now: Optional[float] = None) -> None:
        self._latest[client_id] = (time.monotonic() if now is None else now, values)

    def snapshot(self, now: Optional[float] = None) -> dict[str, int]:
        current = time.monotonic() if now is None else now
        for cid in [c for c, (ts, _) in self._latest.items() if current - ts > METRICS_WINDOW_SECONDS]:
            del self._latest[cid]
        rows = [v for _, v in self._latest.values() if v["samples"] > 0]
        samples = sum(v["samples"] for v in rows)
        if samples == 0:
            return {"p50": 0, "p95": 0, "samples": 0}
        return {
            "p50": int(round(sum(v["p50"] * v["samples"] for v in rows) / samples)),
            "p95": int(round(sum(v["p95"] * v["samples"] for v in rows) / samples)),
            "samples": samples,
        }


def client_ip(peer_host: str, forwarded_for: Optional[str], trusted_proxies: list) -> str:
    """The X-Forwarded-For last hop counts only when the TCP peer is a trusted proxy."""
    if not peer_host or not forwarded_for or not trusted_proxies:
        return peer_host
    try:
        peer = ipaddress.ip_address(peer_host)
    except ValueError:
        return peer_host
    if not any(peer in net for net in trusted_proxies):
        return peer_host
    last_hop = forwarded_for.split(",")[-1].strip()
    try:
        return str(ipaddress.ip_address(last_hop))
    except ValueError:
        return peer_host
