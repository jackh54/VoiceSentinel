import asyncio
import hashlib
import hmac
import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Optional

from app.cdn_load import _http_json

logger = logging.getLogger(__name__)

DEFAULT_NETWORK_URL = "https://cloud.pandascript.dev"
RETRY_DELAYS_SECONDS = (1, 2, 4)
MAX_IN_FLIGHT = 200
DROP_WARNING_INTERVAL_SECONDS = 60

# Reports get their own threads so a hung Cloud endpoint cannot starve the default executor
# that transcripts, audit writes and license checks share.
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="network-report")
dropped_reports = 0
_dropped_at_last_warning = 0
_last_drop_warning: Optional[float] = None


def shutdown_network_reports() -> None:
    _executor.shutdown(wait=False, cancel_futures=True)


def note_dropped_report() -> None:
    global dropped_reports, _dropped_at_last_warning, _last_drop_warning
    dropped_reports += 1
    now = time.monotonic()
    if _last_drop_warning is None or now - _last_drop_warning >= DROP_WARNING_INTERVAL_SECONDS:
        logger.warning(
            "Network reports dropped, %d in flight already: %d since the last warning",
            MAX_IN_FLIGHT, dropped_reports - _dropped_at_last_warning)
        _dropped_at_last_warning = dropped_reports
        _last_drop_warning = now


def network_report_settings(config: dict) -> Optional[dict]:
    """Only pool processors (run by us) report. Returns None when reporting is off or unconfigured."""
    network = config.get("network") or {}
    secret = network.get("secret", "").strip()
    if not config.get("pool_server") or not secret:
        return None
    base_url = network.get("url", "").strip() or DEFAULT_NETWORK_URL
    return {"url": f"{base_url.rstrip('/')}/api/v1/network/report", "secret": secret}


def is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except (AttributeError, ValueError):
        return False
    return True


def report_tier(should_mute: bool, mute_words: list) -> str:
    # The plugin folds [XX-MODERATE] words into profanity before sending them, so the processor
    # cannot tell moderate from mild.
    return "severe" if should_mute or mute_words else "mild"


async def post_network_report(
    settings: dict,
    license_plain: str,
    network_id: str,
    player_uuid: str,
    tier: str,
    transcript: Optional[str],
) -> None:
    body = {
        "clientId": network_id,
        "playerUuid": player_uuid,
        "tier": tier,
        "flaggedAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
    }
    if transcript is not None:
        body["transcript"] = transcript
    raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
    headers = {
        "X-VS-Source": "processor",
        "X-VS-Signature": hmac.new(settings["secret"].encode("utf-8"), raw, hashlib.sha256).hexdigest(),
    }
    status = 0
    for delay in (*RETRY_DELAYS_SECONDS, None):
        status, _ = await asyncio.get_running_loop().run_in_executor(
            _executor, _http_json, "POST", settings["url"], license_plain, raw, 10.0, headers)
        if 200 <= status < 300:
            return
        if 400 <= status < 500 or delay is None:
            break
        await asyncio.sleep(delay)
    logger.warning("Network report failed HTTP %s", status or "error")
