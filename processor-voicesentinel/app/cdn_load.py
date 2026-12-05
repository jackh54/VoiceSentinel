from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any, Optional

from app.pool_v2 import pool_v2_settings

logger = logging.getLogger(__name__)

LOAD_REPORT_INTERVAL_SECONDS = 10
REBALANCE_LOAD_THRESHOLD = 70
REBALANCE_GAP_PERCENT = 25
REBALANCE_COOLDOWN_SECONDS = 120
# Load 100 = this many clips waiting or running per STT slot (roughly 10-20 s of latency).
BACKLOG_CLIPS_PER_SLOT = 8

# Move a single Minecraft server to the high_volume pool when it dominates the queue.
HEAVY_CLIENT_LOAD_THRESHOLD = 90
HEAVY_CLIENT_SHARE_THRESHOLD = 0.35
HEAVY_CLIENT_MIN_ENQUEUES = 20
HEAVY_CLIENT_WINDOW_SECONDS = 120
HEAVY_CLIENT_COOLDOWN_SECONDS = 300

# Pool v2: the most a reassigned plugin waits (it picks a random delay up to this) before
# asking the Worker for a new processor. Drains are spread wide so peers aren't hit at once.
REASSIGN_MOVE_DELAY_MS = 2000
REASSIGN_DRAIN_DELAY_MS = 30000
REASSIGN_REBALANCE_DELAY_MS = 5000
DRAIN_RETELL_SECONDS = 60
# Command ids already run, so a resent command (its ack was lost) is acked again but not rerun.
RUN_COMMAND_IDS_KEPT = 1000


def _pool_load_block(config: dict) -> dict:
    block = config.get("pool_server_load")
    return block if isinstance(block, dict) else {}


# Pool v2 pools: only plugins with a Worker ticket may connect. The shared pool server_key is
# in every plugin jar, so accepting it here would let anyone onto Dedicated capacity.
TICKET_ONLY_POOLS = ("standard", "dedicated")


def _parse_pool_name(value: Any) -> str:
    if not isinstance(value, str):
        return "default"
    normalized = value.strip().lower()
    if normalized in ("high_volume", "overflow", "big"):
        return "high_volume"
    if normalized in TICKET_ONLY_POOLS:
        return normalized
    return "default"


def configured_pool(config: dict) -> str:
    return _parse_pool_name(_pool_load_block(config).get("pool"))


def requires_ticket(directory_pool: Optional[str], config: dict) -> bool:
    """The pool the Worker last reported wins; before that (or with an old Worker) the config's."""
    pool = directory_pool if directory_pool is not None else configured_pool(config)
    return pool in TICKET_ONLY_POOLS


def cdn_load_settings(config: dict) -> Optional[dict[str, Any]]:
    if not config.get("pool_server"):
        return None
    block = _pool_load_block(config)
    load_url = str(block.get("directory_load_url") or "").strip()
    report_key = str(block.get("report_key") or "").strip()
    server_ip = str(block.get("server_ip") or "").strip()
    server_id_raw = block.get("server_id")
    try:
        server_id = int(server_id_raw)
    except (TypeError, ValueError):
        return None
    if not (load_url and report_key and server_ip and server_id > 0):
        return None
    return {
        "directory_load_url": load_url,
        "report_key": report_key,
        "server_id": server_id,
        "server_ip": server_ip,
        "pool": configured_pool(config),
    }


def cdn_load_enabled(config: dict) -> bool:
    return cdn_load_settings(config) is not None


def directory_servers_url(load_url: str) -> str:
    url = load_url.rstrip("/")
    if url.endswith("/load"):
        return url[: -len("/load")] + "/servers"
    return url.replace("/load", "/servers")


_cpu_primed = False
_cpu_unavailable_logged = False


def _prime_cpu_sampler() -> None:
    """Non-blocking prime so the first real sample is not always 0.0."""
    global _cpu_primed, _cpu_unavailable_logged
    try:
        import psutil  # type: ignore

        psutil.cpu_percent(interval=None)
        _cpu_primed = True
    except Exception as e:
        if not _cpu_unavailable_logged:
            logger.warning("CPU monitoring unavailable (install psutil): %s", e)
            _cpu_unavailable_logged = True


def _cpu_percent() -> float:
    global _cpu_primed, _cpu_unavailable_logged
    try:
        import psutil  # type: ignore

        if not _cpu_primed:
            psutil.cpu_percent(interval=None)
            _cpu_primed = True
            return 0.0
        return float(psutil.cpu_percent(interval=None))
    except Exception as e:
        if not _cpu_unavailable_logged:
            logger.warning("CPU monitoring unavailable (install psutil): %s", e)
            _cpu_unavailable_logged = True
        return 0.0


def compute_load_metrics(ws_manager: Any, config: dict) -> dict[str, Any]:
    processing = config.get("processing", {}) or {}
    try:
        queue_max = max(1, int(processing.get("queue_max_size", 500)))
    except (TypeError, ValueError):
        queue_max = 500

    qsize = ws_manager._processing_queue.qsize() if ws_manager._processing_queue else 0
    # Bound depth so utilization never exceeds 100% if the queue is over capacity.
    bounded_qsize = min(qsize, queue_max)
    queue_util = 100.0 * bounded_qsize / queue_max

    active_sessions = len(ws_manager.active_connections)
    cpu_percent = _cpu_percent()
    in_flight = ws_manager.console_status.stats["currently_processing"] if ws_manager.console_status else 0
    capacity = max(1, getattr(ws_manager, "_stt_concurrency", 1)) * BACKLOG_CLIPS_PER_SLOT
    # Load is backlog against this processor's own throughput, counting clips already
    # running, so a processor with every slot busy never looks as idle as an empty one.
    server_load = max(0, min(100, round(100.0 * (qsize + in_flight) / capacity)))

    return {
        "serverLoad": server_load,
        "backlogLoad": server_load,
        "inFlight": in_flight,
        "activeSessions": active_sessions,
        "cpuPercent": round(cpu_percent, 2),
        "processingQueueSize": qsize,
        "queueMaxSize": queue_max,
        "queueUtilizationPercent": round(queue_util, 2),
    }


def _http_json(
    method: str,
    url: str,
    bearer: str,
    body: Optional[dict | bytes] = None,
    timeout: float = 10.0,
    extra_headers: Optional[dict] = None,
) -> tuple[int, Any]:
    """body: a dict to send as JSON, or JSON already encoded (when its exact bytes are signed)."""
    data = None
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {bearer}",
        "User-Agent": "VoiceSentinel-Processor",
        **(extra_headers or {}),
    }
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            if not raw.strip():
                return resp.status, None
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as e:
        try:
            err_body = e.read().decode("utf-8")
            parsed = json.loads(err_body) if err_body.strip() else None
        except Exception:
            parsed = None
        return e.code, parsed
    except Exception:
        return 0, None


async def post_load_report(ws_manager: Any, config: dict, ack_command_ids: Optional[list[int]] = None) -> Optional[dict]:
    """Returns the Worker's response body ({ok, state, commands}) or None on failure.
    ack_command_ids: commands from earlier replies that have been run; the Worker resends the rest."""
    settings = cdn_load_settings(config)
    if not settings:
        return None

    metrics = compute_load_metrics(ws_manager, config)
    ticket_key = pool_v2_settings(config)["ticket_key"]
    payload = {
        "serverId": settings["server_id"],
        "serverIp": settings["server_ip"],
        "serverLoad": metrics["serverLoad"],
        "backlogLoad": metrics["backlogLoad"],
        "activeSessions": metrics["activeSessions"],
        "cpuPercent": metrics["cpuPercent"],
        "processingQueueSize": metrics["processingQueueSize"],
        "queueMaxSize": metrics["queueMaxSize"],
        "queueUtilizationPercent": metrics["queueUtilizationPercent"],
        "fingerprints": ws_manager.connected_fingerprints(),
        "v2Clients": len(ws_manager.ticket_client_ids()),
        "stages": ws_manager.stage_metrics.snapshot(),
        "clientE2e": ws_manager.client_e2e.snapshot(),
        # The Worker only assigns v2 plugins to processors that can check their tickets.
        "ticketAuth": ticket_key is not None,
        "timestamp": int(time.time()),
        "ackCommandIds": list(ack_command_ids or []),
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    # The report key is shared by every processor; the Worker needs this signature to accept a
    # report for a standard or dedicated processor (and ignores it for legacy pools).
    headers = {"X-VS-Signature": hmac.new(ticket_key, raw, hashlib.sha256).hexdigest()} if ticket_key else {}
    status, body = await asyncio.to_thread(
        _http_json,
        "POST",
        settings["directory_load_url"],
        settings["report_key"],
        raw,
        10.0,
        headers,
    )
    if status and 200 <= status < 300:
        logger.debug(
            "CDN load report ok serverLoad=%s queue=%s/%s cpuPercent=%s",
            metrics["serverLoad"],
            metrics["processingQueueSize"],
            metrics["queueMaxSize"],
            metrics["cpuPercent"],
        )
        return body if isinstance(body, dict) else {}
    logger.warning("CDN load report failed HTTP %s", status or "error")
    return None


def _parse_server_rows(rows: Any, self_server_ip: str) -> list[dict]:
    if not isinstance(rows, list):
        return []
    self_norm = self_server_ip.strip().rstrip("/").lower()
    peers: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        ip = row.get("serverIp")
        if not isinstance(ip, str) or not ip.strip():
            continue
        ip_trim = ip.strip().rstrip("/")
        if ip_trim.lower() == self_norm:
            continue
        try:
            load = int(row.get("serverLoad", 100))
        except (TypeError, ValueError):
            load = 100
        load = max(0, min(100, load))
        peers.append({"serverIp": ip_trim, "serverLoad": load})
    return peers


def _parse_directory_payload(data: Any, self_server_ip: str) -> dict[str, list[dict]]:
    """Split directory response into default peers and high_volume targets."""
    if isinstance(data, list):
        return {
            "servers": _parse_server_rows(data, self_server_ip),
            "highVolumeServers": [],
        }
    if not isinstance(data, dict):
        return {"servers": [], "highVolumeServers": []}
    return {
        "servers": _parse_server_rows(data.get("servers"), self_server_ip),
        "highVolumeServers": _parse_server_rows(data.get("highVolumeServers"), self_server_ip),
    }


async def fetch_directory(config: dict) -> dict[str, list[dict]]:
    settings = cdn_load_settings(config)
    if not settings:
        return {"servers": [], "highVolumeServers": []}
    servers_url = directory_servers_url(settings["directory_load_url"])
    status, data = await asyncio.to_thread(
        _http_json, "GET", servers_url, settings["report_key"], None
    )
    if not status or status < 200 or status >= 300:
        logger.warning("CDN directory fetch for rebalance failed HTTP %s", status or "error")
        return {"servers": [], "highVolumeServers": []}
    return _parse_directory_payload(data, settings["server_ip"])


async def fetch_directory_peers(config: dict) -> list[dict]:
    settings = cdn_load_settings(config)
    directory = await fetch_directory(config)
    if not settings:
        return []
    if settings["pool"] == "high_volume":
        return directory["highVolumeServers"]
    return directory["servers"]


def pick_lowest_load(servers: list[dict]) -> Optional[dict]:
    if not servers:
        return None
    return min(servers, key=lambda p: p["serverLoad"])


def high_volume_mark_url(load_url: str) -> str:
    url = load_url.rstrip("/")
    if url.endswith("/load"):
        return url[: -len("/load")] + "/high-volume"
    return url.replace("/load", "/high-volume")


async def mark_license_high_volume(config: dict, license_key: str) -> bool:
    settings = cdn_load_settings(config)
    if not settings or not license_key:
        return False
    status, body = await asyncio.to_thread(
        _http_json,
        "POST",
        high_volume_mark_url(settings["directory_load_url"]),
        settings["report_key"],
        {"licenseKey": license_key},
    )
    if status and 200 <= status < 300:
        return True
    logger.warning(
        "Failed to mark license for high_volume pool HTTP %s body=%s",
        status or "error",
        body,
    )
    return False


class CdnLoadMonitor:
    def __init__(self, ws_manager: Any, config: dict):
        self.ws_manager = ws_manager
        self.config = config
        self._last_rebalance_at = 0.0
        self._last_heavy_move_at: dict[str, float] = {}
        self._drain_told_at: dict[str, float] = {}
        # Pool the Worker last said this processor is in; None until a pool v2 Worker answers.
        self._directory_pool: Optional[str] = None
        self._pending_acks: list[int] = []
        self._run_command_ids: deque = deque(maxlen=RUN_COMMAND_IDS_KEPT)
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if not cdn_load_enabled(self.config):
            return
        _prime_cpu_sampler()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run(self) -> None:
        settings = cdn_load_settings(self.config) or {}
        logger.info(
            "CDN load monitor started (pool=%s report every %ss, rebalance threshold=%s gap=%s cooldown=%ss)",
            settings.get("pool", "default"),
            LOAD_REPORT_INTERVAL_SECONDS,
            REBALANCE_LOAD_THRESHOLD,
            REBALANCE_GAP_PERCENT,
            REBALANCE_COOLDOWN_SECONDS,
        )
        while True:
            try:
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning("CDN load monitor tick error: %s", e)
            await asyncio.sleep(LOAD_REPORT_INTERVAL_SECONDS)

    async def _tick(self) -> None:
        acks = list(self._pending_acks)
        response = await post_load_report(self.ws_manager, self.config, acks)
        if response is not None:
            # Delivered: the Worker marked these done. A failed report keeps them for the next one.
            self._pending_acks = self._pending_acks[len(acks):]
            await self.apply_directory_response(response)
            if response.get("state") in ("draining", "disabled"):
                return
        if not self.runs_own_balancing():
            return
        await self._maybe_move_heavy_clients()
        await self._maybe_rebalance()

    @property
    def directory_pool(self) -> Optional[str]:
        return self._directory_pool

    def runs_own_balancing(self) -> bool:
        """Processor-side rebalance and heavy-client moves are only for the legacy default pool.
        Pool v2 pools are balanced by the Worker's assignment; old Workers send no pool, so the
        config pool decides."""
        if self._directory_pool is not None:
            return self._directory_pool == "legacy-default"
        settings = cdn_load_settings(self.config)
        return bool(settings) and settings["pool"] == "default"

    async def apply_directory_response(self, response: dict) -> None:
        """Run the Worker's commands and drain state. Old Workers send neither."""
        pool = response.get("pool")
        if isinstance(pool, str) and pool:
            self._directory_pool = pool
        if requires_ticket(self._directory_pool, self.config):
            await self._close_v1_clients()
        commands = response.get("commands")
        for command in commands if isinstance(commands, list) else []:
            command_id = command.get("id") if isinstance(command, dict) else None
            if isinstance(command_id, bool) or not isinstance(command_id, int):
                await self._run_command(command)
                continue
            if command_id not in self._run_command_ids:
                await self._run_command(command)
                self._run_command_ids.append(command_id)
            self._pending_acks.append(command_id)
        if response.get("state") in ("draining", "disabled"):
            await self._drain()
        else:
            self._drain_told_at.clear()

    async def _run_command(self, command: Any) -> None:
        if not isinstance(command, dict) or command.get("type") != "reassign":
            logger.warning("Ignoring unknown directory command: %s", command)
            return
        fps = command.get("fps")
        if not isinstance(fps, list):
            logger.warning("Ignoring reassign command without fps: %s", command)
            return
        reason = command.get("reason") if command.get("reason") in ("drain", "move", "rebalance", "load") else "move"
        sent = 0
        for client_id in self.ws_manager.ticket_client_ids_for_fps(fp for fp in fps if isinstance(fp, str)):
            if await self.ws_manager.send_reassign(client_id, reason, REASSIGN_MOVE_DELAY_MS):
                sent += 1
        logger.info("Directory reassign (%s) sent to %s client(s)", reason, sent)

    async def _close_v1_clients(self) -> None:
        """A processor moved into a ticket-only pool drops the server-key clients it still has;
        old plugins then re-pick from the legacy list, which no longer lists it."""
        v1_clients = [c for c in list(self.ws_manager.active_connections) if not self.ws_manager.is_ticket_client(c)]
        for client_id in v1_clients:
            await self.ws_manager.close_client(client_id, 1008)
        if v1_clients:
            logger.info("Ticket-only pool: closed %s server-key client(s)", len(v1_clients))

    async def _drain(self) -> None:
        """Ticket clients get reassign; v1 clients get the old rebalance and re-pick from a
        list this processor is no longer in. Each client is told at most once a minute."""
        now = time.monotonic()
        told = 0
        for client_id in list(self.ws_manager.active_connections):
            if self.ws_manager.is_ticket_client(client_id):
                if now - self.ws_manager.last_reassign_at(client_id) < DRAIN_RETELL_SECONDS:
                    continue
                if await self.ws_manager.send_reassign(client_id, "drain", REASSIGN_DRAIN_DELAY_MS):
                    told += 1
            else:
                if now - self._drain_told_at.get(client_id, 0.0) < DRAIN_RETELL_SECONDS:
                    continue
                if await self.ws_manager.send_rebalance(
                        client_id, {"reason": "drain", "serverLoad": 100, "bestOtherLoad": 0}):
                    self._drain_told_at[client_id] = now
                    told += 1
        for client_id in [c for c in self._drain_told_at if c not in self.ws_manager.active_connections]:
            del self._drain_told_at[client_id]
        if told:
            logger.info("Draining: told %s client(s) to move", told)

    async def _signal_move(self, client_id: str, reason: str, delay_ms: int, legacy_payload: dict) -> bool:
        if self.ws_manager.is_ticket_client(client_id):
            return await self.ws_manager.send_reassign(client_id, reason, delay_ms)
        return await self.ws_manager.send_rebalance(client_id, legacy_payload)

    async def _maybe_move_heavy_clients(self) -> None:
        settings = cdn_load_settings(self.config)
        if not settings or settings["pool"] == "high_volume":
            return

        metrics = compute_load_metrics(self.ws_manager, self.config)
        if metrics["serverLoad"] < HEAVY_CLIENT_LOAD_THRESHOLD:
            return

        counts = self.ws_manager.recent_enqueue_counts(HEAVY_CLIENT_WINDOW_SECONDS)
        total = sum(counts.values())
        if total < HEAVY_CLIENT_MIN_ENQUEUES:
            return

        heavy_clients = [
            (client_id, count)
            for client_id, count in counts.items()
            if count / total >= HEAVY_CLIENT_SHARE_THRESHOLD
            and client_id in self.ws_manager.active_connections
        ]
        if not heavy_clients:
            return

        directory = await fetch_directory(self.config)
        if not directory["highVolumeServers"]:
            logger.warning(
                "Heavy client detected but no high_volume processors are available in the directory"
            )
            return

        best_hv = pick_lowest_load(directory["highVolumeServers"])
        if not best_hv:
            return
        # Don't shove more servers onto HV when it's already worse than this processor.
        if best_hv["serverLoad"] + 10 >= metrics["serverLoad"]:
            logger.info(
                "Skipping heavy-client move; high_volume load=%s is not better than local load=%s",
                best_hv["serverLoad"],
                metrics["serverLoad"],
            )
            return

        now = time.time()
        for client_id, count in sorted(heavy_clients, key=lambda item: item[1], reverse=True):
            last = self._last_heavy_move_at.get(client_id, 0.0)
            if now - last < HEAVY_CLIENT_COOLDOWN_SECONDS:
                continue

            license_key = self.ws_manager.get_license_plain(client_id)
            if not license_key:
                logger.warning(
                    "Heavy client %s has no license key; cannot mark for high_volume pool",
                    client_id,
                )
                continue

            marked = await mark_license_high_volume(self.config, license_key)
            if not marked:
                continue

            share = count / total
            # Existing plugin rebalance: refetch directory and connect to lowest-load entry.
            # After the mark, that license's directory only contains high_volume processors.
            payload = {
                "reason": "load",
                "serverLoad": metrics["serverLoad"],
                "bestOtherLoad": best_hv["serverLoad"],
            }
            sent = await self._signal_move(client_id, "load", 0, payload)
            if sent:
                self._last_heavy_move_at[client_id] = now
                logger.info(
                    "Marked heavy client %s for high_volume pool and sent rebalance (share=%.0f%% count=%s/%s load=%s)",
                    client_id,
                    share * 100,
                    count,
                    total,
                    metrics["serverLoad"],
                )

    async def _maybe_rebalance(self) -> None:
        metrics = compute_load_metrics(self.ws_manager, self.config)
        server_load = metrics["serverLoad"]
        if server_load < REBALANCE_LOAD_THRESHOLD:
            return

        now = time.time()
        if now - self._last_rebalance_at < REBALANCE_COOLDOWN_SECONDS:
            return

        if not self.ws_manager.active_connections:
            return

        peers = await fetch_directory_peers(self.config)
        if not peers:
            return

        best_other_load = min(p["serverLoad"] for p in peers)
        gap = server_load - best_other_load
        if gap < REBALANCE_GAP_PERCENT:
            return

        payload = {
            "reason": "load",
            "serverLoad": server_load,
            "bestOtherLoad": best_other_load,
        }
        # Move only enough clients to close about half the gap; moving everyone just
        # overloads the peer they all pick. A client's queued clips are lost when it switches,
        # so prefer clients with nothing waiting, then the busiest of those.
        client_ids = list(self.ws_manager.active_connections)
        move_count = max(1, math.ceil(len(client_ids) * gap / (2 * server_load)))
        counts = self.ws_manager.recent_enqueue_counts()
        queued = self.ws_manager._queued_per_client
        client_ids.sort(key=lambda cid: (queued.get(cid, 0), -counts.get(cid, 0)))
        sent = 0
        for client_id in client_ids[:move_count]:
            if await self._signal_move(client_id, "rebalance", REASSIGN_REBALANCE_DELAY_MS, payload):
                sent += 1
        if sent > 0:
            self._last_rebalance_at = now
            logger.info(
                "CDN rebalance signal sent to %s client(s) (load=%s bestOther=%s gap=%s)",
                sent,
                server_load,
                best_other_load,
                gap,
            )
