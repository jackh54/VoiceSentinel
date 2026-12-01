import json
import logging
import time
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict

_pool_audit_logger = logging.getLogger("voicesentinel.pool_audit")
logger = logging.getLogger(__name__)

AUDIT_LOG_MAX_BYTES = 100 * 1024 * 1024
AUDIT_LOG_BACKUPS = 5
DEFAULT_TRANSCRIPT_RETENTION_DAYS = 30


def setup_pool_audit(enabled: bool, log_path: str = "logs/pooled_server_audit.jsonl") -> None:
    _pool_audit_logger.handlers.clear()
    if not enabled:
        _pool_audit_logger.addHandler(logging.NullHandler())
        _pool_audit_logger.setLevel(logging.CRITICAL)
        _pool_audit_logger.propagate = False
        return
    parent = Path(log_path).parent
    if str(parent) and str(parent) != ".":
        parent.mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(
        log_path, maxBytes=AUDIT_LOG_MAX_BYTES, backupCount=AUDIT_LOG_BACKUPS, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(message)s"))
    _pool_audit_logger.addHandler(fh)
    _pool_audit_logger.setLevel(logging.INFO)
    _pool_audit_logger.propagate = False


def pool_audit_emit(
    cfg: dict,
    event: str,
    client_id: str,
    license_fingerprint: str,
    **fields: Any,
) -> None:
    if not cfg or not cfg.get("pool_server"):
        return
    record = {
        "event": event,
        "client_id": client_id,
        "license_fingerprint": license_fingerprint or "",
        **fields,
    }
    _pool_audit_logger.info(json.dumps(record, separators=(",", ":"), ensure_ascii=False))


def _transcripts_root(cfg: dict) -> Path:
    return Path(cfg.get("pool_server_transcripts_dir", "logs/pool_transcripts_by_license"))


def pool_transcript_append(cfg: dict, license_fingerprint: str, record: Dict[str, Any]) -> None:
    """One file per license per UTC day, so retention can delete whole days."""
    if not cfg or not cfg.get("pool_server"):
        return
    fp = (license_fingerprint or "").strip() or "unlicensed"
    day_dir = _transcripts_root(cfg) / fp
    day_dir.mkdir(parents=True, exist_ok=True)
    path = day_dir / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
    out = {**record, "license_fingerprint": license_fingerprint or ""}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(out, separators=(",", ":"), ensure_ascii=False) + "\n")


def prune_pool_transcripts(cfg: dict) -> int:
    """Delete per-day transcript files older than pool_server_transcript_retention_days."""
    days = int(cfg.get("pool_server_transcript_retention_days", DEFAULT_TRANSCRIPT_RETENTION_DAYS))
    cutoff = datetime.fromtimestamp(time.time() - days * 86400, timezone.utc).strftime("%Y-%m-%d")
    removed = 0
    for day_file in _transcripts_root(cfg).glob("*/*.jsonl"):
        if day_file.stem < cutoff:
            day_file.unlink()
            removed += 1
    if removed:
        logger.info("Pruned %s transcript day file(s) older than %s days", removed, days)
    return removed
