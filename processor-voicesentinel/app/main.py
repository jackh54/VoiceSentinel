#!/usr/bin/env python3

import os
import json
import logging
import asyncio
import time
import base64
import hashlib
import hmac
import re
import uuid
from functools import lru_cache
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional, Tuple

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from app.transcriber import create_transcriber
from app.profanity import ProfanityFilter
from app.config_loader import load_config
from app.storage import init_storage, get_storage, storage_key
from app.llm_profanity import LLMProfanityDetector
from app.console_status import ConsoleStatus
from app.pool_audit import setup_pool_audit, pool_audit_emit, pool_transcript_append, prune_pool_transcripts
from app.license_verify import (
    LicenseVerifier,
    client_handshake_signature,
    classify_client_integrity,
)
from app.report_buffer import (
    report_buffer_append_async,
    query_report_evidence,
    query_report_audio,
    sanitize_player_query,
    sanitize_seconds_seconds,
    check_evidence_rate_limits,
)
from app.network_report import (
    MAX_IN_FLIGHT as NETWORK_REPORTS_MAX_IN_FLIGHT,
    is_uuid,
    network_report_settings,
    note_dropped_report,
    post_network_report,
    report_tier,
    shutdown_network_reports,
)
from app.cdn_load import CdnLoadMonitor, cdn_load_enabled, cdn_load_settings, requires_ticket
from app.pool_v2 import (
    ClientE2eMetrics,
    FrameError,
    PCM_BYTES_PER_MS,
    StageMetrics,
    UtteranceAssembler,
    client_ip as resolve_client_ip,
    parse_audio_frame,
    parse_client_metrics,
    pcm_to_wav,
    pool_v2_settings,
    verify_ticket,
)

import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stderr)]
)

os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
logging.getLogger("huggingface_hub").setLevel(logging.INFO)
logging.getLogger("huggingface_hub.file_download").setLevel(logging.INFO)

logger = logging.getLogger(__name__)

VERSION = "3.4.0"


def effective_server_key(cfg: dict) -> str:
    """Auth key from processor config (config.json on the host — not committed to git)."""
    raw = (cfg.get("server") or {}).get("server_key", "")
    return raw.strip() if isinstance(raw, str) else ""


def license_from_auth_payload(data: dict) -> tuple[str, str]:
    license_plain = ""
    lk = data.get("license_key")
    if isinstance(lk, str) and lk.strip():
        license_plain = lk.strip()
    elif lk is not None and lk != "" and not isinstance(lk, str):
        license_plain = str(lk).strip()
    lic_b64 = data.get("license_key_b64") or data.get("licenseKeyB64") or ""
    if not license_plain and lic_b64:
        if not isinstance(lic_b64, str):
            lic_b64 = str(lic_b64)
        try:
            license_plain = base64.b64decode(lic_b64).decode("utf-8").strip()
        except Exception:
            pass
    fingerprint = ""
    if license_plain:
        fingerprint = hashlib.sha256(license_plain.encode("utf-8")).hexdigest()
    return fingerprint, license_plain


def _normalize_language_code(code) -> str:
    if code is None:
        return ""
    if not isinstance(code, str):
        code = str(code)
    s = code.strip().lower()
    if not s or s == "unknown":
        return ""
    if "-" in s:
        s = s.split("-", 1)[0]
    return s


def _coerce_word_list(value) -> list:
    if isinstance(value, list):
        return list(value)
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _language_entry_lists(inner: dict) -> Tuple[list, list]:
    if not isinstance(inner, dict):
        return [], []
    prof = inner.get("PROFANITY") or inner.get("profanity") or []
    mute = inner.get("MUTE") or inner.get("mute") or []
    return _coerce_word_list(prof), _coerce_word_list(mute)


def _wav_bytes_per_ms(config: dict) -> float:
    audio = config.get("audio", {})
    sample_rate = int(audio.get("sample_rate", 16000))
    channels = int(audio.get("channels", 1))
    return (sample_rate * channels * 2) / 1000.0


def _estimate_duration_ms(audio_data: bytes, config: dict) -> float:
    bpm = _wav_bytes_per_ms(config)
    if bpm <= 0:
        return 0.0
    return max(0.0, (len(audio_data) - 44) / bpm)


def _resolve_per_language_lists(
    language_word_lists: dict,
    whisper_lang,
    client_hint_lang,
) -> Tuple[list, list, Optional[str]]:
    """
    Pick PROFANITY/MUTE lists from language_word_lists using Whisper language first,
    then the client's configured default (detected_language hint). Keys are matched
    case-insensitively and BCP-47 prefixes (e.g. en-US -> en).
    """
    if not language_word_lists or not isinstance(language_word_lists, dict):
        return [], [], None
    norm_to_actual: dict[str, str] = {}
    for k in language_word_lists:
        nk = _normalize_language_code(k)
        if nk and nk not in norm_to_actual:
            norm_to_actual[nk] = k
    for candidate in (whisper_lang, client_hint_lang):
        nk = _normalize_language_code(candidate)
        if nk and nk in norm_to_actual:
            actual = norm_to_actual[nk]
            inner = language_word_lists.get(actual) or {}
            prof, mute = _language_entry_lists(inner)
            return prof, mute, actual
    return [], [], None


def _parse_positive_int(value, default: int = 1) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return max(1, default)
    return max(1, parsed)


def _word_set(words) -> frozenset:
    return frozenset(w for w in words if isinstance(w, str))


@lru_cache(maxsize=256)
def _profanity_filter(words: frozenset, case_sensitive: bool, partial_match: bool) -> ProfanityFilter:
    # Compiling one regex per word on every clip was the main per-clip moderation cost;
    # each server's lists rarely change, so the compiled filter is reused.
    return ProfanityFilter(words=list(words), case_sensitive=case_sensitive, partial_match=partial_match)


class WebSocketManager:
    def __init__(self):
        self.active_connections = {}
        self._license_fingerprints = {}
        self._license_plain = {}
        self._auth_server_keys = {}
        # Clients whose license was verified for this connection -> their share_transcripts opt-in.
        self._network_reporting = {}
        self._network_tasks = set()
        self.transcriber = None
        self.llm_detector = None
        self.config = {}
        self.audio_buffers = {}
        self.buffer_metadata = {}
        self.client_word_lists = {}
        self.console_status = None
        self._processing_queue = None
        self._worker_tasks = []
        self._stt_semaphore = None
        self._console_update_task = None
        self._queued_per_client = Counter()
        self._per_client_queue_max = 100
        self._max_job_age_seconds = 20.0
        # Pool v2: clients that authenticated with a Worker ticket ({"fp", "pool"}).
        self._ticket_clients = {}
        self._session_settings = {}
        self._assemblers = {}
        self._last_reassign_at = {}
        self.stage_metrics = StageMetrics()
        self.client_e2e = ClientE2eMetrics()

    def note_enqueue(self, client_id: str) -> None:
        """Track recent queue submissions for high-volume client detection."""
        now = time.time()
        events = getattr(self, "_enqueue_events", None)
        if events is None:
            events = deque()
            self._enqueue_events = events
        events.append((now, client_id))
        cutoff = now - 120.0
        while events and events[0][0] < cutoff:
            events.popleft()

    def recent_enqueue_counts(self, window_seconds: float = 120.0) -> dict[str, int]:
        now = time.time()
        cutoff = now - window_seconds
        events = getattr(self, "_enqueue_events", None)
        if not events:
            return {}
        counts: dict[str, int] = {}
        for ts, client_id in events:
            if ts < cutoff:
                continue
            counts[client_id] = counts.get(client_id, 0) + 1
        return counts

    async def send_rebalance(self, client_id: str, payload: dict) -> bool:
        websocket = self.active_connections.get(client_id)
        if websocket is None:
            return False
        message = {"type": "rebalance", **payload}
        try:
            await websocket.send_json(message)
            return True
        except Exception as e:
            logger.warning("Rebalance send failed for %s: %s", client_id, e)
            self.disconnect(client_id, websocket)
            return False

    def mark_ticket_client(self, client_id: str, fingerprint: str, pool: str) -> None:
        self._ticket_clients[client_id] = {"fp": fingerprint, "pool": pool}

    def is_ticket_client(self, client_id: str) -> bool:
        return client_id in self._ticket_clients

    def ticket_client_ids(self) -> list[str]:
        return [cid for cid in self._ticket_clients if cid in self.active_connections]

    def ticket_client_ids_for_fps(self, fps) -> list[str]:
        wanted = set(fps)
        return [cid for cid in self.ticket_client_ids() if self._ticket_clients[cid]["fp"] in wanted]

    def connected_fingerprints(self) -> list[str]:
        return sorted({fp for cid in self.active_connections if (fp := self.get_license_fingerprint(cid))})

    def last_reassign_at(self, client_id: str) -> float:
        return self._last_reassign_at.get(client_id, 0.0)

    async def send_reassign(self, client_id: str, reason: str, delay_ms: int) -> bool:
        """Tell a ticket client to ask the Worker for a new assignment. v1 clients never get
        this; they get send_rebalance instead."""
        if not self.is_ticket_client(client_id):
            return False
        websocket = self.active_connections.get(client_id)
        if websocket is None:
            return False
        try:
            await websocket.send_json({"type": "reassign", "reason": reason, "delay_ms": max(0, min(30000, int(delay_ms)))})
        except Exception as e:
            logger.warning("Reassign send failed for %s: %s", client_id, e)
            self.disconnect(client_id, websocket)
            return False
        self._last_reassign_at[client_id] = time.monotonic()
        return True

    def set_session_settings(self, client_id: str, partial_match: bool, case_sensitive: bool) -> None:
        self._session_settings[client_id] = {"partial_match": partial_match, "case_sensitive": case_sensitive}

    def session_settings(self, client_id: str) -> dict:
        return self._session_settings.get(client_id, {"partial_match": True, "case_sensitive": False})

    async def process_audio_frame(self, client_id: str, data: bytes, received_at: float) -> None:
        """Binary audio (v2): frames of one utterance are joined in seq order and the final
        one enters the same queue, caps and stale-drop as a JSON final chunk."""
        try:
            frame = parse_audio_frame(data)
        except FrameError as e:
            logger.warning("Bad audio frame from %s: %s", client_id, e)
            await self.send_message(client_id, {"type": "error", "reason": "bad_frame"})
            return
        assembler = self._assemblers.get(client_id)
        if assembler is None:
            max_ms = self.config.get("audio", {}).get("max_audio_length_ms", 30000)
            assembler = UtteranceAssembler(int(max_ms * PCM_BYTES_PER_MS))
            self._assemblers[client_id] = assembler
        pcm = assembler.add(frame)
        for dropped in assembler.take_dropped():
            await self.send_message(client_id, {
                "type": "processing_error",
                "reason": dropped["reason"],
                "utterance_id": dropped["utterance_id"],
                "player": dropped["player"] or client_id,
                "session_id": dropped["session_id"] or client_id,
            })
        if pcm is None:
            return
        header = frame.header
        player_name = header.get("player") if isinstance(header.get("player"), str) else client_id
        session_id = header.get("session_id") if isinstance(header.get("session_id"), str) else client_id
        language_hint = header.get("detected_language")
        if language_hint is not None and not isinstance(language_hint, str):
            language_hint = str(language_hint)
        profanity_words, language_word_lists = self.resolve_client_word_lists(client_id, None, None)
        settings = self.session_settings(client_id)
        await self._enqueue_final(
            client_id,
            pcm_to_wav(pcm),
            profanity_words,
            player_name,
            session_id,
            language_word_lists,
            settings["partial_match"],
            settings["case_sensitive"],
            language_hint,
            received_at,
        )

    async def initialize(self, config):
        self.config = config
        self.console_status = ConsoleStatus(config, version=VERSION)
        processing_config = config.get("processing", {}) or {}
        queue_max = _parse_positive_int(processing_config.get("queue_max_size", 500), 500)
        self._processing_queue = asyncio.Queue(maxsize=queue_max)
        worker_count = _parse_positive_int(processing_config.get("worker_count", 1), 1)
        stt_concurrency_raw = processing_config.get("stt_concurrency")
        if stt_concurrency_raw is None:
            stt_concurrency = worker_count
        else:
            stt_concurrency = _parse_positive_int(stt_concurrency_raw, worker_count)
        if worker_count < stt_concurrency:
            logger.info(
                "Increasing processing.worker_count from %s to %s to match stt_concurrency",
                worker_count,
                stt_concurrency,
            )
            worker_count = stt_concurrency
        self._stt_semaphore = asyncio.Semaphore(stt_concurrency)
        # One Minecraft server must not fill the shared queue and starve the others.
        self._per_client_queue_max = _parse_positive_int(
            processing_config.get("per_client_queue_max", 100), 100)
        # A mute decision for speech this old is useless, so skip the work.
        self._max_job_age_seconds = float(_parse_positive_int(
            processing_config.get("max_job_age_seconds", 20), 20))
        self._worker_count = worker_count
        self._stt_concurrency = stt_concurrency
        self._worker_tasks = [
            asyncio.create_task(self._processing_worker())
            for _ in range(worker_count)
        ]
        logger.info(
            "Processing queue max=%s workers=%s stt_concurrency=%s",
            queue_max,
            worker_count,
            stt_concurrency,
        )
        transcription_config = config.get("transcription", {})
        
        self.transcriber = create_transcriber(
            "faster-whisper",
            model_name=transcription_config.get("model", "Systran/faster-whisper-large-v3"),
            language=transcription_config.get("language", "auto"),
            config=config
        )
        
        self.llm_detector = LLMProfanityDetector(config)
        
        recordings_config = config.get("recordings", {})
        save_mode = recordings_config.get("save_mode", "none")
        if save_mode != "none":
            save_path = recordings_config.get("save_path", "recordings/")
            get_storage().ensure_prefix(save_path)
            self._cleanup_old_recordings(save_path, recordings_config.get("retention_days", 7))
    
    def register(self, client_id: str, websocket: WebSocket) -> bool:
        """Bind an authenticated socket to its client id. Refuses an id that another socket
        already holds, so nobody can take over a live connection by reusing its id."""
        if client_id in self.active_connections:
            return False
        self.active_connections[client_id] = websocket
        return True

    def set_client_license(self, client_id: str, fingerprint: str, license_plain: str) -> None:
        self._license_fingerprints[client_id] = fingerprint or ""
        self._license_plain[client_id] = license_plain or ""

    def set_network_reporting(self, client_id: str, share_transcripts: bool) -> None:
        self._network_reporting[client_id] = share_transcripts

    def set_auth_server_key(self, client_id: str, server_key: str) -> None:
        self._auth_server_keys[client_id] = server_key if isinstance(server_key, str) else ""

    def get_auth_server_key(self, client_id: str) -> str:
        return self._auth_server_keys.get(client_id, "")

    def get_license_fingerprint(self, client_id: str) -> str:
        return self._license_fingerprints.get(client_id, "")

    def get_license_plain(self, client_id: str) -> str:
        return self._license_plain.get(client_id, "")

    def disconnect(self, client_id: str, websocket: WebSocket) -> None:
        if self.active_connections.get(client_id) is not websocket:
            return
        if self.config.get("pool_server"):
            pool_audit_emit(self.config, "disconnect", client_id, self.get_license_fingerprint(client_id))
        self._license_fingerprints.pop(client_id, None)
        self._license_plain.pop(client_id, None)
        self._auth_server_keys.pop(client_id, None)
        self._network_reporting.pop(client_id, None)
        self._ticket_clients.pop(client_id, None)
        self._session_settings.pop(client_id, None)
        self._assemblers.pop(client_id, None)
        self._last_reassign_at.pop(client_id, None)
        self.active_connections.pop(client_id, None)
        self.audio_buffers.pop(client_id, None)
        self.buffer_metadata.pop(client_id, None)
        self.client_word_lists.pop(client_id, None)

    def update_client_word_lists(self, client_id: str, profanity_words: list, language_word_lists: dict) -> None:
        self.client_word_lists[client_id] = {
            "profanity_words": list(profanity_words or []),
            "language_word_lists": dict(language_word_lists or {}),
        }

    def resolve_client_word_lists(
        self,
        client_id: str,
        profanity_words,
        language_word_lists,
    ) -> tuple[list, dict]:
        has_profanity = profanity_words is not None
        has_language_lists = language_word_lists is not None
        if has_profanity or has_language_lists:
            resolved_profanity = profanity_words if profanity_words is not None else []
            resolved_lists = language_word_lists if language_word_lists is not None else {}
            if not isinstance(resolved_profanity, list):
                resolved_profanity = []
            if not isinstance(resolved_lists, dict):
                resolved_lists = {}
            self.update_client_word_lists(client_id, resolved_profanity, resolved_lists)
            return resolved_profanity, resolved_lists
        cached = self.client_word_lists.get(client_id)
        if cached:
            return cached.get("profanity_words", []), cached.get("language_word_lists", {})
        return [], {}
    
    async def close_client(self, client_id: str, code: int) -> None:
        websocket = self.active_connections.get(client_id)
        if websocket is None:
            return
        self.disconnect(client_id, websocket)
        try:
            await websocket.close(code=code)
        except Exception as e:
            logger.warning("Close failed for %s: %s", client_id, e)

    async def send_message(self, client_id: str, message: dict):
        websocket = self.active_connections.get(client_id)
        if websocket is None:
            return
        try:
            await websocket.send_json(message)
        except Exception as e:
            logger.error(f"Send failed: {e}")
            self.disconnect(client_id, websocket)
    
    def _max_buffer_bytes(self) -> int:
        max_ms = self.config.get("audio", {}).get("max_audio_length_ms", 30000)
        return 44 + int(max_ms * _wav_bytes_per_ms(self.config))

    async def _send_processing_error(
        self,
        client_id: str,
        player_name: Optional[str],
        session_id: Optional[str],
        reason: str,
    ) -> None:
        await self.send_message(client_id, {
            "type": "processing_error",
            "reason": reason,
            "player": player_name or client_id,
            "session_id": session_id or client_id,
        })
    
    async def process_audio(self, client_id: str, audio_data: bytes, profanity_words: list, player_name: str = None, session_id: str = None, language_word_lists: dict = None):
        try:
            self.buffer_metadata[client_id] = {
                'player_name': player_name,
                'session_id': session_id,
                'profanity_words': profanity_words,
                'language_word_lists': language_word_lists or {}
            }
            
            if client_id not in self.audio_buffers:
                self.audio_buffers[client_id] = b''
            buf = self.audio_buffers[client_id]
            max_bytes = self._max_buffer_bytes()
            if len(buf) + len(audio_data) > max_bytes:
                keep = max_bytes - len(audio_data)
                if keep <= 0:
                    buf = audio_data[-max_bytes:]
                else:
                    buf = (buf[-keep:] if len(buf) > keep else buf) + audio_data
                self.audio_buffers[client_id] = buf
            else:
                self.audio_buffers[client_id] = buf + audio_data
        except Exception as e:
            logger.error(f"Audio buffering failed: {e}")
    
    async def process_audio_final(
        self,
        client_id: str,
        audio_data: bytes,
        profanity_words: list,
        player_name: str = None,
        session_id: str = None,
        language_word_lists: dict = None,
        partial_match: bool = True,
        case_sensitive: bool = False,
        language_hint: str = None,
    ):
        final_audio = self.audio_buffers.get(client_id, b'') + audio_data
        self.audio_buffers[client_id] = b''
        await self._enqueue_final(
            client_id,
            final_audio,
            profanity_words,
            player_name,
            session_id,
            language_word_lists,
            partial_match,
            case_sensitive,
            language_hint,
            time.monotonic(),
        )

    async def _enqueue_final(
        self,
        client_id: str,
        final_audio: bytes,
        profanity_words: list,
        player_name: Optional[str],
        session_id: Optional[str],
        language_word_lists: Optional[dict],
        partial_match: bool,
        case_sensitive: bool,
        language_hint: Optional[str],
        received_at: float,
    ):
        try:
            if not self._should_process_audio(final_audio):
                await self.send_message(client_id, {
                    "type": "final_transcript",
                    "transcript": "",
                    "flagged": False,
                    "bad_words": [],
                    "player": player_name or client_id,
                    "session_id": session_id or client_id,
                    "processing_time_ms": 0,
                    "detected_language": "unknown"
                })
                return
            job = {
                "client_id": client_id,
                "final_audio": final_audio,
                "profanity_words": profanity_words,
                "player_name": player_name,
                "session_id": session_id,
                "language_word_lists": language_word_lists,
                "partial_match": partial_match,
                "case_sensitive": case_sensitive,
                "language_hint": language_hint,
                "received_at": received_at,
                "enqueued_at": time.monotonic(),
            }
            try:
                if self._queued_per_client[client_id] >= self._per_client_queue_max:
                    raise asyncio.QueueFull
                self._processing_queue.put_nowait(job)
                self._queued_per_client[client_id] += 1
                self.note_enqueue(client_id)
            except asyncio.QueueFull:
                logger.warning(f"Processing queue full, dropping recording for client {client_id}")
                fp = self.get_license_fingerprint(client_id)
                await asyncio.to_thread(
                    pool_audit_emit,
                    self.config,
                    "queue_drop",
                    client_id,
                    fp,
                    player=player_name,
                    session_id=session_id or client_id,
                )
                await self._send_processing_error(
                    client_id, player_name, session_id, "queue_full")
        except Exception as e:
            logger.error(f"Audio processing failed: {e}")
    
    def _cleanup_old_recordings(self, save_path: str, retention_days: int):
        try:
            cutoff = time.time() - (retention_days * 86400)
            store = get_storage()
            for key in store.list_keys(save_path, suffix=".wav"):
                mtime = store.get_mtime(key)
                if mtime is not None and mtime < cutoff:
                    store.delete(key)
        except Exception as e:
            logger.warning(f"Failed to cleanup old recordings: {e}")
    
    def _save_recording_sync(self, audio_data: bytes, player_name: str, flagged: bool, transcript: str):
        try:
            recordings_config = self.config.get("recordings", {})
            save_mode = recordings_config.get("save_mode", "none")
            
            if save_mode == "none" or (save_mode == "flagged" and not flagged):
                return
            
            save_path = recordings_config.get("save_path", "recordings/")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_player = re.sub(r"[^a-zA-Z0-9_]", "_", str(player_name))[:32]
            filename = f"{timestamp}_{safe_player}_{'flagged' if flagged else 'clean'}.wav"
            
            audio_key = storage_key(save_path, filename)
            get_storage().write_bytes(audio_key, audio_data)
            
            metadata_key = storage_key(save_path, f"{filename}.json")
            metadata = {
                "timestamp": datetime.now().isoformat(),
                "player": player_name,
                "flagged": flagged,
                "transcript": transcript
            }
            get_storage().write_text(metadata_key, json.dumps(metadata, indent=2))
        except Exception as e:
            logger.error(f"Failed to save recording: {e}")
    
    def _should_process_audio(self, audio_data: bytes) -> bool:
        try:
            if len(audio_data) < 1000:
                return False
            audio_config = self.config.get("audio", {})
            min_duration = audio_config.get("min_audio_length_ms", 50)
            max_duration = audio_config.get("max_audio_length_ms", 30000)
            estimated_duration_ms = _estimate_duration_ms(audio_data, self.config)
            if estimated_duration_ms < min_duration:
                return False
            if estimated_duration_ms > max_duration:
                return False
            return True
        except Exception:
            return False
    
    async def _process_audio_async(
        self,
        client_id: str,
        audio_data: bytes,
        profanity_words: list,
        player_name: str = None,
        session_id: str = None,
        language_word_lists: dict = None,
        partial_match: bool = True,
        case_sensitive: bool = False,
        language_hint: str = None,
        received_at: Optional[float] = None,
        enqueued_at: Optional[float] = None,
    ):
        processing_start_time = time.monotonic()
        self.console_status.increment_processing()
        try:
            if client_id not in self.active_connections:
                return
            
            actual_player_name = player_name or client_id
            
            stt_start = time.monotonic()
            async with self._stt_semaphore:
                stt_slot_at = time.monotonic()
                transcript, detected_language = await self.transcriber.transcribe(audio_data)
            stt_done_at = time.monotonic()
            stt_time_ms = max(0, int((stt_done_at - stt_start) * 1000))

            if client_id not in self.active_connections:
                return

            moderation_start = time.monotonic()
            
            language_profanity, language_mute, _matched_lang = _resolve_per_language_lists(
                language_word_lists or {},
                detected_language,
                language_hint,
            )
            if not _matched_lang:
                language_profanity = profanity_words
                language_mute = []
            
            profanity_flagged_words = []
            if transcript and language_profanity:
                profanity_flagged_words = _profanity_filter(
                    _word_set(language_profanity), case_sensitive, partial_match).check_text(transcript)

            mute_flagged_words = []
            if transcript and language_mute:
                mute_flagged_words = _profanity_filter(
                    _word_set(language_mute), case_sensitive, partial_match).check_text(transcript)
            
            is_profane = len(profanity_flagged_words) > 0
            should_mute = len(mute_flagged_words) > 0
            all_flagged_words = profanity_flagged_words + mute_flagged_words
            
            llm_flagged = False
            llm_confidence = 0.0
            llm_reason = ""
            
            if not is_profane and not should_mute and self.llm_detector and self.llm_detector.enabled and transcript:
                try:
                    llm_flagged, llm_confidence, llm_reason = await self.llm_detector.check_profanity(transcript, detected_language)
                    logger.debug(
                        "[%s] LLM profanity check: flagged=%s confidence=%.2f",
                        actual_player_name,
                        llm_flagged,
                        llm_confidence,
                    )
                    if llm_flagged:
                        is_profane = True
                except Exception as e:
                    logger.error(f"LLM check error: {e}")
            
            if is_profane or should_mute:
                self.console_status.increment_flagged(actual_player_name)
                if should_mute:
                    self.console_status.increment_muted(actual_player_name)

            moderation_time_ms = max(0, int((time.monotonic() - moderation_start) * 1000))
            processing_time_ms = max(0, int((time.monotonic() - processing_start_time) * 1000))

            self.console_status.add_transcript(actual_player_name, transcript or "", detected_language, is_profane or should_mute, should_mute)
            
            actual_session_id = session_id or client_id
            
            response_data = {
                "type": "final_transcript",
                "transcript": transcript or "",
                "flagged": is_profane or should_mute,
                "should_mute": should_mute,
                "bad_words": all_flagged_words,
                "profanity_words": profanity_flagged_words,
                "mute_words": mute_flagged_words,
                "player": actual_player_name,
                "session_id": actual_session_id,
                "processing_time_ms": processing_time_ms,
                "stt_time_ms": stt_time_ms,
                "moderation_time_ms": moderation_time_ms,
                "detected_language": detected_language
            }

            if llm_flagged:
                response_data["llm_flagged"] = True
                response_data["llm_confidence"] = llm_confidence
                response_data["llm_reason"] = llm_reason

            network_settings = network_report_settings(self.config)
            network_id = None
            if (is_profane or should_mute) and network_settings and client_id in self._network_reporting \
                    and is_uuid(actual_session_id):
                if len(self._network_tasks) >= NETWORK_REPORTS_MAX_IN_FLIGHT:
                    note_dropped_report()
                else:
                    network_id = str(uuid.uuid4())
                    response_data["network_id"] = network_id
                    # Read now: the client may disconnect while the reply is being sent.
                    network_license = self.get_license_plain(client_id)
                    network_transcript = (transcript or "") if self._network_reporting[client_id] else None

            if (is_profane or should_mute) and self.config.get("response", {}).get("include_audio", False):
                import base64
                response_data["audio_data"] = base64.b64encode(audio_data).decode("utf-8")
            
            await self.send_message(client_id, response_data)
            if network_id:
                task = asyncio.create_task(post_network_report(
                    network_settings,
                    network_license,
                    network_id,
                    actual_session_id,
                    report_tier(should_mute, mute_flagged_words),
                    network_transcript,
                ))
                self._network_tasks.add(task)
                task.add_done_callback(self._network_tasks.discard)
            if received_at is not None and enqueued_at is not None:
                self.stage_metrics.record(
                    (stt_slot_at - enqueued_at) * 1000,
                    (stt_done_at - stt_slot_at) * 1000,
                    (time.monotonic() - received_at) * 1000,
                )
            self.console_status.increment_processed()
            if self.config.get("report_buffer", {}).get("enabled"):
                fp_rb = self.get_license_fingerprint(client_id)
                if fp_rb and (transcript or "").strip():
                    rb_cfg = self.config.get("report_buffer") or {}
                    rec = {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "player": actual_player_name,
                        "session_id": actual_session_id,
                        "transcript": transcript or "",
                        "detected_language": detected_language,
                        "flagged": bool(is_profane or should_mute),
                    }
                    wav = audio_data if rb_cfg.get("save_audio") else None
                    sk_auth = self.get_auth_server_key(client_id)
                    await report_buffer_append_async(self.config, fp_rb, sk_auth, rec, wav)
            if self.config.get("pool_server"):
                fp = self.get_license_fingerprint(client_id)
                pool_record = {
                    "event": "transcript",
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "client_id": client_id,
                    "player": actual_player_name,
                    "session_id": actual_session_id,
                    "transcript": transcript or "",
                    "flagged": is_profane or should_mute,
                    "should_mute": should_mute,
                    "detected_language": detected_language,
                    "processing_time_ms": processing_time_ms,
                }
                if (transcript or "").strip():
                    await asyncio.to_thread(pool_transcript_append, self.config, fp, pool_record)
                if is_profane or should_mute:
                    await asyncio.to_thread(
                        pool_audit_emit,
                        self.config,
                        "transcription_flagged",
                        client_id,
                        fp,
                        player=actual_player_name,
                        session_id=actual_session_id,
                        profanity_hits=len(profanity_flagged_words),
                        mute_hits=len(mute_flagged_words),
                        llm_flagged=bool(llm_flagged),
                    )
            await asyncio.to_thread(
                self._save_recording_sync, audio_data, actual_player_name, is_profane, transcript or "")
            
        except asyncio.TimeoutError:
            if client_id in self.active_connections:
                await self._send_processing_error(
                    client_id, player_name, session_id, "timeout")
        except Exception as e:
            logger.error(f"Processing failed: {e}")
            if client_id in self.active_connections:
                await self._send_processing_error(
                    client_id, player_name, session_id, "processing_failed")
        finally:
            self.console_status.decrement_processing()
    
    async def _processing_worker(self):
        while self._processing_queue is not None:
            try:
                job = await self._processing_queue.get()
                try:
                    client_id = job["client_id"]
                    self._queued_per_client[client_id] -= 1
                    if self._queued_per_client[client_id] <= 0:
                        del self._queued_per_client[client_id]
                    if client_id not in self.active_connections:
                        continue
                    if time.monotonic() - job["enqueued_at"] > self._max_job_age_seconds:
                        await self._send_processing_error(
                            client_id, job.get("player_name"), job.get("session_id"), "stale")
                        continue
                    await self._process_audio_async(
                        client_id,
                        job["final_audio"],
                        job["profanity_words"],
                        job.get("player_name"),
                        job.get("session_id"),
                        job.get("language_word_lists"),
                        bool(job.get("partial_match", True)),
                        bool(job.get("case_sensitive", False)),
                        job.get("language_hint"),
                        job.get("received_at"),
                        job.get("enqueued_at"),
                    )
                finally:
                    self._processing_queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Processing worker error: {e}")

ws_manager = WebSocketManager()
cdn_load_monitor: Optional[CdnLoadMonitor] = None

async def console_update_task():
    while True:
        try:
            await asyncio.sleep(1)
            if ws_manager.console_status:
                ws_manager.console_status.refresh()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Console update error: {e}")


def _console_runtime_snapshot() -> dict:
    qsize = ws_manager._processing_queue.qsize() if ws_manager._processing_queue else 0
    queue_max = config.get("processing", {}).get("queue_max_size", 500)
    try:
        queue_max = max(1, int(queue_max))
    except (TypeError, ValueError):
        queue_max = 500
    return {
        "active_connections": len(ws_manager.active_connections),
        "processing_queue_size": qsize,
        "queue_max_size": queue_max,
        "worker_count": getattr(ws_manager, "_worker_count", 1),
        "stt_concurrency": getattr(ws_manager, "_stt_concurrency", 1),
    }


TRANSCRIPT_PRUNE_INTERVAL_SECONDS = 6 * 3600


async def transcript_prune_task():
    while True:
        try:
            await asyncio.to_thread(prune_pool_transcripts, config)
        except Exception:
            logger.exception("Transcript pruning failed; retrying next cycle")
        await asyncio.sleep(TRANSCRIPT_PRUNE_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_storage(".")
    setup_pool_audit(
        bool(config.get("pool_server", False)),
        config.get("pool_server_audit_log", "logs/pooled_server_audit.jsonl"),
    )
    prune_task = None
    if config.get("pool_server"):
        Path(config.get("pool_server_transcripts_dir", "logs/pool_transcripts_by_license")).mkdir(
            parents=True, exist_ok=True
        )
        prune_task = asyncio.create_task(transcript_prune_task())
        logger.info(
            "Public pool processor: set server.server_key in config.json "
            "(gitignored) to match the plugin pool auth key"
        )
    if config.get("pool_server") and not network_report_settings(config):
        logger.warning("network.secret (VS_NETWORK_SECRET) is not set: flagged transcripts will not be reported to the VoiceSentinel Network")
    if license_verifier.enabled:
        logger.info("Server-side license enforcement: %s", license_verifier.describe())
    else:
        logger.info("Server-side license enforcement: disabled")
    rb_path = (config.get("report_buffer") or {}).get("path", "report_buffer/")
    if rb_path:
        get_storage().ensure_prefix(rb_path)
    await ws_manager.initialize(config)
    if ws_manager.console_status:
        ws_manager.console_status.attach_runtime(_console_runtime_snapshot)
        ws_manager.console_status.start()
    ws_manager._console_update_task = asyncio.create_task(console_update_task())
    global cdn_load_monitor
    if cdn_load_enabled(config):
        cdn_load_monitor = CdnLoadMonitor(ws_manager, config)
        cdn_load_monitor.start()
        settings = cdn_load_settings(config)
        if settings:
            logger.info("CDN load reporting enabled for %s", settings["server_ip"])
    yield
    if prune_task is not None:
        prune_task.cancel()
    if cdn_load_monitor is not None:
        await cdn_load_monitor.stop()
        cdn_load_monitor = None
    if ws_manager._console_update_task is not None:
        ws_manager._console_update_task.cancel()
        try:
            await ws_manager._console_update_task
        except asyncio.CancelledError:
            pass
    if ws_manager.console_status:
        ws_manager.console_status.stop()
    for task in ws_manager._worker_tasks:
        task.cancel()
    for task in ws_manager._worker_tasks:
        try:
            await task
        except asyncio.CancelledError:
            pass
    shutdown_network_reports()

config = load_config()
license_verifier = LicenseVerifier(config)
pool_v2 = pool_v2_settings(config)

app = FastAPI(
    title="VoiceSentinel Processor",
    description="Real-time audio processing and transcription service",
    version=VERSION,
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


cors_config = config.get("cors", {})
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_config.get("allow_origins", ["*"]),
    allow_credentials=cors_config.get("allow_credentials", False),
    allow_methods=cors_config.get("allow_methods", ["*"]),
    allow_headers=cors_config.get("allow_headers", ["*"]),
)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": VERSION}

async def _enforce_license_http(license_plain: str, fingerprint: str, remote_ip: str, context: str) -> None:
    """Gate a premium HTTP endpoint on a genuinely valid license (not just a key being
    present), reusing the same verifier as the WebSocket path. Makes cloud evidence /
    report-sync useless on a cracked client, which cannot produce a valid license."""
    decision = await license_verifier.verify(license_plain, fingerprint)
    if not decision.allow:
        pool_audit_emit(
            config, "license_rejected", context, fingerprint, remote_ip=remote_ip,
            reason=decision.reason, verify_status=decision.status,
            verify_message=decision.message,
        )
        logger.warning(
            "%s rejected for %s from %s (%s): %s",
            context, fingerprint[:12] or "<none>", remote_ip or "?",
            decision.reason, decision.message,
        )
        raise HTTPException(status_code=403, detail="License verification failed")


@app.get("/report/evidence")
async def report_evidence(
    request: Request,
    player: str = Query(..., min_length=1, max_length=64),
    seconds: int = Query(300, ge=30, le=86400),
):
    rb = config.get("report_buffer") or {}
    if not rb.get("enabled"):
        raise HTTPException(
            status_code=404,
            detail="Report buffer disabled (set report_buffer.enabled true in processor config)",
        )
    license_key = request.headers.get("x-license-key") or ""
    if not license_key:
        auth = request.headers.get("authorization") or ""
        if isinstance(auth, str) and auth.lower().startswith("bearer "):
            license_key = auth[7:].strip()
    if not license_key.strip():
        raise HTTPException(status_code=403, detail="Missing license key")
    fp_ev, _plain = license_from_auth_payload({"license_key": license_key.strip()})
    if not fp_ev:
        raise HTTPException(status_code=403, detail="Invalid license key")
    client_ip = _connection_ip(request)
    if not await check_evidence_rate_limits(fp_ev, client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    await _enforce_license_http(license_key.strip(), fp_ev, client_ip, "report_evidence")
    cfg_key = effective_server_key(config)
    sk_for_query = ""
    if cfg_key:
        req_key = request.headers.get("x-server-key") or ""
        if not hmac.compare_digest(req_key.encode("utf-8"), cfg_key.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Invalid server key")
        sk_for_query = req_key
    else:
        sk_for_query = request.headers.get("x-server-key") or ""
    pq = sanitize_player_query(player)
    if not pq:
        raise HTTPException(status_code=400, detail="Invalid player parameter")
    sec = sanitize_seconds_seconds(seconds)
    events = await asyncio.to_thread(
        query_report_evidence, config, fp_ev, sk_for_query, pq, sec)
    return {"events": events}


@app.get("/report/audio")
async def report_audio(
    request: Request,
    player: str = Query(..., min_length=1, max_length=64),
    session_id: str = Query(..., min_length=1, max_length=128),
):
    from fastapi.responses import Response as RawResponse

    rb = config.get("report_buffer") or {}
    if not rb.get("enabled") or not rb.get("save_audio"):
        raise HTTPException(status_code=404, detail="Audio storage disabled")
    license_key = request.headers.get("x-license-key") or ""
    if not license_key:
        auth = request.headers.get("authorization") or ""
        if isinstance(auth, str) and auth.lower().startswith("bearer "):
            license_key = auth[7:].strip()
    if not license_key.strip():
        raise HTTPException(status_code=403, detail="Missing license key")
    fp_ev, _plain = license_from_auth_payload({"license_key": license_key.strip()})
    if not fp_ev:
        raise HTTPException(status_code=403, detail="Invalid license key")
    client_ip = _connection_ip(request)
    if not await check_evidence_rate_limits(fp_ev, client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    await _enforce_license_http(license_key.strip(), fp_ev, client_ip, "report_audio")
    cfg_key = effective_server_key(config)
    sk_for_query = ""
    if cfg_key:
        req_key = request.headers.get("x-server-key") or ""
        if not hmac.compare_digest(req_key.encode("utf-8"), cfg_key.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Invalid server key")
        sk_for_query = req_key
    else:
        sk_for_query = request.headers.get("x-server-key") or ""
    pq = sanitize_player_query(player)
    if not pq:
        raise HTTPException(status_code=400, detail="Invalid player parameter")
    wav = await asyncio.to_thread(
        query_report_audio, config, fp_ev, sk_for_query, pq, session_id)
    if not wav:
        raise HTTPException(status_code=404, detail="Audio not found")
    return RawResponse(content=wav, media_type="audio/wav")


@app.get("/stats")
async def get_stats():
    qsize = ws_manager._processing_queue.qsize() if ws_manager._processing_queue else 0
    queue_max = config.get("processing", {}).get("queue_max_size", 500)
    try:
        queue_max = max(1, int(queue_max))
    except (TypeError, ValueError):
        queue_max = 500
    queue_utilization = round(100.0 * min(qsize, queue_max) / queue_max, 2)
    return {
        "active_connections": len(ws_manager.active_connections),
        "transcriber_ready": ws_manager.transcriber is not None,
        "processing_queue_size": qsize,
        "queue_max_size": queue_max,
        "queue_utilization_percent": queue_utilization,
        "worker_count": getattr(ws_manager, "_worker_count", 1),
        "stt_concurrency": getattr(ws_manager, "_stt_concurrency", 1),
        "currently_processing": (
            ws_manager.console_status.stats["currently_processing"]
            if ws_manager.console_status
            else 0
        ),
        "v2_clients": len(ws_manager.ticket_client_ids()),
        "stages": ws_manager.stage_metrics.snapshot(),
        "client_e2e": ws_manager.client_e2e.snapshot(),
    }

AUTH_TIMEOUT_SECONDS = 10.0
AUTH_FAILURES_PER_MINUTE = 20
_auth_failures: dict[str, deque] = {}


def _auth_failures_recent(remote_ip: str) -> int:
    attempts = _auth_failures.get(remote_ip)
    if not attempts:
        return 0
    cutoff = time.monotonic() - 60.0
    while attempts and attempts[0] < cutoff:
        attempts.popleft()
    return len(attempts)


def _note_auth_failure(remote_ip: str) -> None:
    """Each failed auth can cost an outbound license-API call, so failures are rate limited
    per IP. Successful auths are never counted."""
    if len(_auth_failures) > 10000:
        for ip in [ip for ip in _auth_failures if _auth_failures_recent(ip) == 0]:
            del _auth_failures[ip]
    _auth_failures.setdefault(remote_ip, deque()).append(time.monotonic())


async def _reject_auth(websocket: WebSocket, reason: str, code: int = 1000) -> None:
    # Sent on the socket itself: an unauthenticated socket is never in active_connections.
    await websocket.send_json({"type": "auth_failed", "reason": reason})
    await websocket.close(code=code)


def _auth_success_message() -> dict:
    capabilities = ["binary_audio_v1", "reassign", "client_metrics"]
    if network_report_settings(config):
        capabilities.append("network_reports_v1")
    return {"type": "auth_success", "protocol": 2, "capabilities": capabilities}


def _own_processor_id() -> int:
    raw = (config.get("pool_server_load") or {}).get("server_id")
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _connection_ip(conn) -> str:
    """Client IP for rate limits and audit; trusts X-Forwarded-For only from pool_v2.trusted_proxies."""
    peer = ""
    try:
        if conn.client and conn.client.host:
            peer = conn.client.host
    except Exception:
        peer = ""
    # Every X-Forwarded-For line, in order: the proxy's hop is the last value of the last line,
    # and headers.get() would return only the first (client-written) one.
    forwarded_for = ", ".join(conn.headers.getlist("x-forwarded-for")) or None
    return resolve_client_ip(peer, forwarded_for, pool_v2["trusted_proxies"])


async def _receive_message(websocket: WebSocket):
    """A JSON text frame as a dict, or a binary frame as bytes."""
    message = await websocket.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    if message.get("bytes") is not None:
        return message["bytes"]
    return json.loads(message.get("text") or "")


def _parse_match_flags(data: dict) -> tuple[bool, bool]:
    partial_match = data.get("partial_match", True)
    case_sensitive = data.get("case_sensitive", False)
    return (True if partial_match is None else bool(partial_match),
            False if case_sensitive is None else bool(case_sensitive))


def _parse_word_list_fields(data: dict):
    raw_profanity_words = data.get("profanity_words") if "profanity_words" in data else None
    raw_language_word_lists = data.get("language_word_lists") if "language_word_lists" in data else None
    if isinstance(raw_profanity_words, str):
        try:
            raw_profanity_words = json.loads(raw_profanity_words)
        except Exception:
            raw_profanity_words = []
    if raw_profanity_words is not None and not isinstance(raw_profanity_words, list):
        raw_profanity_words = []
    if isinstance(raw_language_word_lists, str):
        try:
            raw_language_word_lists = json.loads(raw_language_word_lists)
        except Exception:
            raw_language_word_lists = {}
    if raw_language_word_lists is not None and not isinstance(raw_language_word_lists, dict):
        raw_language_word_lists = {}
    return raw_profanity_words, raw_language_word_lists


async def _authenticate_ticket(websocket: WebSocket, client_id: str, data: dict, remote_ip: str) -> bool:
    """Pool v2 auth: the Worker already checked the license when it issued the ticket, so
    there is no server key and no license call here. Returns True when authenticated."""
    fingerprint, license_plain = license_from_auth_payload(data)
    if _auth_failures_recent(remote_ip) >= AUTH_FAILURES_PER_MINUTE:
        await _reject_auth(websocket, "Too many failed attempts, try again later", code=1008)
        return False
    result = verify_ticket(data.get("ticket"), pool_v2["ticket_key"], _own_processor_id(), fingerprint)
    if not result.ok:
        pool_audit_emit(
            config, "auth_failed", client_id, fingerprint, remote_ip=remote_ip, reason=result.reason)
        _note_auth_failure(remote_ip)
        await _reject_auth(websocket, result.reason, code=1008)
        return False
    client_version = str(data.get("client_version") or "")
    client_state = str(data.get("client_state") or "")
    expected_sig = client_handshake_signature(
        effective_server_key(config), license_plain, license_verifier.product_id, client_version)
    client_integrity = classify_client_integrity(expected_sig, str(data.get("client_sig") or ""))
    if not ws_manager.register(client_id, websocket):
        logger.warning("Refused second connection for client id %s from %s", client_id, remote_ip or "?")
        pool_audit_emit(
            config, "auth_failed", client_id, fingerprint, remote_ip=remote_ip, reason="client_id_in_use")
        await _reject_auth(websocket, "Client id already connected")
        return False
    ws_manager.set_client_license(client_id, fingerprint, license_plain)
    ws_manager.set_auth_server_key(client_id, "")
    # The Worker verified the license when it issued the ticket.
    if license_plain:
        ws_manager.set_network_reporting(client_id, data.get("share_transcripts") is True)
    ws_manager.mark_ticket_client(client_id, fingerprint, result.pool)
    pool_audit_emit(
        config,
        "auth_success",
        client_id,
        fingerprint,
        remote_ip=remote_ip,
        auth="ticket",
        pool=result.pool,
        client_integrity=client_integrity,
        client_version=client_version,
        client_state=client_state,
    )
    if client_integrity != "ok" or client_state not in ("", "armed"):
        logger.warning(
            "Client integrity '%s' state '%s' for %s from %s (version=%s) — possible tampered/cracked client",
            client_integrity, client_state or "?", fingerprint[:12] or "<none>",
            remote_ip or "?", client_version or "?",
        )
    await ws_manager.send_message(client_id, _auth_success_message())
    return True


@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await websocket.accept()
    authenticated = False
    auth_deadline = time.monotonic() + AUTH_TIMEOUT_SECONDS

    try:
        while True:
            if authenticated:
                data = await _receive_message(websocket)
            else:
                try:
                    data = await asyncio.wait_for(
                        _receive_message(websocket), timeout=max(0.0, auth_deadline - time.monotonic()))
                except asyncio.TimeoutError:
                    await websocket.close(code=1008)
                    return
            if isinstance(data, bytes):
                if not authenticated:
                    await websocket.close(code=1008)
                    return
                await ws_manager.process_audio_frame(client_id, data, time.monotonic())
                continue
            message_type = data.get("type", "")
            
            if message_type == "auth" and not authenticated and "ticket" in data:
                authenticated = await _authenticate_ticket(websocket, client_id, data, _connection_ip(websocket))
                if not authenticated:
                    return

            elif message_type == "auth" and not authenticated:
                server_key = data.get("server_key", "")
                expected_key = effective_server_key(config)

                fingerprint, license_plain = license_from_auth_payload(data)

                remote_ip = _connection_ip(websocket)

                if requires_ticket(cdn_load_monitor.directory_pool if cdn_load_monitor else None, config):
                    pool_audit_emit(
                        config, "auth_failed", client_id, fingerprint, remote_ip=remote_ip, reason="ticket_required")
                    await _reject_auth(websocket, "ticket_required", code=1008)
                    return

                if not expected_key:
                    pool_audit_emit(
                        config,
                        "auth_failed",
                        client_id,
                        fingerprint,
                        remote_ip=remote_ip,
                        reason="server_key_not_configured",
                    )
                    await _reject_auth(websocket, "Processor server key not configured")
                    return

                if _auth_failures_recent(remote_ip) >= AUTH_FAILURES_PER_MINUTE:
                    await _reject_auth(websocket, "Too many failed attempts, try again later")
                    return

                if isinstance(server_key, str) and hmac.compare_digest(
                        server_key.encode("utf-8"), expected_key.encode("utf-8")):
                    # Client integrity / version signal (tamper detection). Recompute the
                    # plugin's handshake HMAC; a crack that stubbed or rebuilt the auth path
                    # will not reproduce it. This is a flag for the audit log, not a gate —
                    # the license check below is the real enforcement.
                    client_version = str(data.get("client_version") or "")
                    client_sig = str(data.get("client_sig") or "")
                    client_state = str(data.get("client_state") or "")
                    expected_sig = client_handshake_signature(
                        server_key, license_plain, license_verifier.product_id, client_version
                    )
                    client_integrity = classify_client_integrity(expected_sig, client_sig)

                    # Server-side license check — the enforcement point a cracked jar
                    # cannot patch out, because it runs here on the processor. A patched
                    # client that bypassed its own LicenseManager still fails here unless
                    # it holds a genuinely valid, active license for this product.
                    decision = await license_verifier.verify(license_plain, fingerprint)
                    if not decision.allow:
                        pool_audit_emit(
                            config,
                            "license_rejected",
                            client_id,
                            fingerprint,
                            remote_ip=remote_ip,
                            reason=decision.reason,
                            verify_status=decision.status,
                            verify_message=decision.message,
                            client_integrity=client_integrity,
                            client_version=client_version,
                            client_state=client_state,
                        )
                        logger.warning(
                            "License rejected for %s from %s (%s, integrity=%s): %s",
                            fingerprint[:12] or "<none>", remote_ip or "?",
                            decision.reason, client_integrity, decision.message,
                        )
                        _note_auth_failure(remote_ip)
                        await _reject_auth(websocket, "License verification failed")
                        return

                    if not ws_manager.register(client_id, websocket):
                        logger.warning(
                            "Refused second connection for client id %s from %s", client_id, remote_ip or "?")
                        pool_audit_emit(
                            config,
                            "auth_failed",
                            client_id,
                            fingerprint,
                            remote_ip=remote_ip,
                            reason="client_id_in_use",
                        )
                        await _reject_auth(websocket, "Client id already connected")
                        return
                    authenticated = True
                    ws_manager.set_client_license(client_id, fingerprint, license_plain)
                    ws_manager.set_auth_server_key(client_id, server_key)
                    if decision.status == "valid":
                        ws_manager.set_network_reporting(client_id, data.get("share_transcripts") is True)
                    pool_audit_emit(
                        config,
                        "auth_success",
                        client_id,
                        fingerprint,
                        remote_ip=remote_ip,
                        verify_status=decision.status,
                        verify_reason=decision.reason,
                        client_integrity=client_integrity,
                        client_version=client_version,
                        client_state=client_state,
                    )
                    if decision.status in ("grace", "log_only_flagged"):
                        logger.warning(
                            "License allowed with flag '%s' for %s from %s: %s",
                            decision.status, fingerprint[:12] or "<none>",
                            remote_ip or "?", decision.message,
                        )
                    if client_integrity != "ok" or client_state not in ("", "armed"):
                        logger.warning(
                            "Client integrity '%s' state '%s' for %s from %s (version=%s) — possible tampered/cracked client",
                            client_integrity, client_state or "?", fingerprint[:12] or "<none>",
                            remote_ip or "?", client_version or "?",
                        )
                    await ws_manager.send_message(client_id, _auth_success_message())
                else:
                    pool_audit_emit(
                        config,
                        "auth_failed",
                        client_id,
                        fingerprint,
                        remote_ip=remote_ip,
                        reason="invalid_server_key",
                    )
                    _note_auth_failure(remote_ip)
                    await _reject_auth(websocket, "Invalid server key")
                    return
                    
            elif message_type == "session_config" and authenticated:
                raw_profanity_words, raw_language_word_lists = _parse_word_list_fields(data)
                ws_manager.resolve_client_word_lists(
                    client_id,
                    raw_profanity_words if raw_profanity_words is not None else [],
                    raw_language_word_lists if raw_language_word_lists is not None else {},
                )
                partial_match, case_sensitive = _parse_match_flags(data)
                ws_manager.set_session_settings(client_id, partial_match, case_sensitive)

            elif message_type == "client_metrics" and authenticated:
                values = parse_client_metrics(data)
                if values is not None:
                    ws_manager.client_e2e.record(client_id, values)

            elif message_type == "audio_chunk" and authenticated:
                audio_b64 = data.get("audio_data", "")
                raw_profanity_words, raw_language_word_lists = _parse_word_list_fields(data)
                player_name = data.get("player", client_id)
                session_id = data.get("session_id", client_id)
                is_final = data.get("is_final", False)
                partial_match, case_sensitive = _parse_match_flags(data)
                language_hint = data.get("detected_language")
                if language_hint is not None and not isinstance(language_hint, str):
                    language_hint = str(language_hint)

                profanity_words, language_word_lists = ws_manager.resolve_client_word_lists(
                    client_id,
                    raw_profanity_words,
                    raw_language_word_lists,
                )
                
                if audio_b64:
                    try:
                        audio_bytes = base64.b64decode(audio_b64)
                        if is_final:
                            await ws_manager.process_audio_final(
                                client_id,
                                audio_bytes,
                                profanity_words,
                                player_name,
                                session_id,
                                language_word_lists,
                                partial_match,
                                case_sensitive,
                                language_hint,
                            )
                        else:
                            await ws_manager.process_audio(client_id, audio_bytes, profanity_words, player_name, session_id, language_word_lists)
                    except Exception as e:
                        logger.error(f"Audio decode failed: {e}")
                        
            elif message_type == "ping":
                await websocket.send_json({"type": "pong", "timestamp": data.get("timestamp", 0)})

    except WebSocketDisconnect:
        ws_manager.disconnect(client_id, websocket)
    except Exception as e:
        logger.error(f"WebSocket error for {client_id}: {e}")
        ws_manager.disconnect(client_id, websocket)

if __name__ == "__main__":
    config = load_config()
    server_config = config.get("server", {})
    uvicorn.run(
        "main:app",
        host=server_config.get("host", "0.0.0.0"),
        port=server_config.get("port", 28472),
        log_level="info",
        access_log=False
    )