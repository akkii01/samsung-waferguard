"""Append-only SHA-256 HashChainAuditLog for tamper-evident traceability (PRD Sec 6.5)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
from typing import Any


GENESIS_HASH = "0" * 64
_GLOBAL_AUDIT_LOCK = threading.Lock()


class HashChainAuditLog:
    """Append-only JSONL audit log where each record hashes prev_hash + canonical payload."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _last_hash(self) -> str:
        if not self.log_path.exists() or self.log_path.stat().st_size == 0:
            return GENESIS_HASH
        last_line = ""
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last_line = line
        if not last_line:
            return GENESIS_HASH
        return str(json.loads(last_line)["hash"])

    @staticmethod
    def _compute_hash(prev_hash: str, payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(f"{prev_hash}{canonical}".encode("utf-8")).hexdigest()

    def append(self, event: str, case_id: str, payload: dict[str, Any]) -> str:
        """Append one tamper-evident record and return its SHA-256 hash."""
        with _GLOBAL_AUDIT_LOCK:
            prev_hash = self._last_hash()
            body = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event": event,
                "case_id": case_id,
                "payload": payload,
                "prev_hash": prev_hash,
            }
            rec_hash = self._compute_hash(prev_hash, body)
            record = {**body, "hash": rec_hash}
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            return rec_hash

    def verify_chain(self) -> tuple[bool, int]:
        """Verify entire hash chain. Returns (is_valid, num_records)."""
        if not self.log_path.exists():
            return True, 0
        expected_prev = GENESIS_HASH
        count = 0
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("prev_hash") != expected_prev:
                    return False, count
                rec_hash = rec.get("hash", "")
                body = {k: v for k, v in rec.items() if k != "hash"}
                if self._compute_hash(expected_prev, body) != rec_hash:
                    return False, count
                expected_prev = rec_hash
                count += 1
        return True, count