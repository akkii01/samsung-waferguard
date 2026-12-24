"""Production decorators: @circuit_breaker, @immutable_audit_log, @timed (PRD Sec 6.5)."""

from __future__ import annotations

import asyncio
from functools import wraps
import hashlib
import json
import logging
import threading
import time
from typing import Any, Callable, TypeVar

from waferguard.config import get_settings
from waferguard.core.audit import HashChainAuditLog

logger = logging.getLogger("waferguard.decorators")
F = TypeVar("F", bound=Callable[..., Any])


class CircuitOpenError(RuntimeError):
    """Raised when a circuit breaker is OPEN and failing fast."""


class CircuitBreakerState:
    """Thread-safe CLOSED -> OPEN -> HALF_OPEN state machine."""

    def __init__(self, failure_threshold: int = 3, recovery_s: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_s = recovery_s
        self.state = "CLOSED"
        self.failures = 0
        self.opened_at = 0.0
        self._lock = threading.Lock()

    def allow_request(self) -> bool:
        with self._lock:
            if self.state == "CLOSED":
                return True
            if self.state == "OPEN":
                if (time.monotonic() - self.opened_at) >= self.recovery_s:
                    self.state = "HALF_OPEN"
                    return True
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self.failures = 0
            self.state = "CLOSED"

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures >= self.failure_threshold or self.state == "HALF_OPEN":
                self.state = "OPEN"
                self.opened_at = time.monotonic()


def circuit_breaker(failure_threshold: int = 3, recovery_s: float = 30.0) -> Callable[[F], F]:
    """Decorator supporting both sync and async functions; exposes .breaker.state."""
    breaker = CircuitBreakerState(failure_threshold=failure_threshold, recovery_s=recovery_s)

    def decorator(fn: F) -> F:
        if asyncio.iscoroutinefunction(fn):
            @wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                if not breaker.allow_request():
                    raise CircuitOpenError(f"Circuit OPEN for {fn.__name__}")
                try:
                    res = await fn(*args, **kwargs)
                    breaker.record_success()
                    return res
                except Exception:
                    breaker.record_failure()
                    raise

            async_wrapper.breaker = breaker  # type: ignore[attr-defined]
            return async_wrapper  # type: ignore[return-value]

        @wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            if not breaker.allow_request():
                raise CircuitOpenError(f"Circuit OPEN for {fn.__name__}")
            try:
                res = fn(*args, **kwargs)
                breaker.record_success()
                return res
            except Exception:
                breaker.record_failure()
                raise

        sync_wrapper.breaker = breaker  # type: ignore[attr-defined]
        return sync_wrapper  # type: ignore[return-value]

    return decorator


def immutable_audit_log(event: str = "tool_call") -> Callable[[F], F]:
    """Log every invocation to the append-only SHA-256 hash chain."""

    def decorator(fn: F) -> F:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            res = fn(*args, **kwargs)
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            case_id = str(kwargs.get("case_id", "SYSTEM"))
            digest = hashlib.sha256(
                json.dumps(res, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()[:16]
            log = HashChainAuditLog(get_settings().artifacts_dir / "audit" / "audit_chain.jsonl")
            log.append(
                event=event,
                case_id=case_id,
                payload={"function": fn.__name__, "duration_ms": dur_ms, "output_digest": digest},
            )
            return res

        return wrapper  # type: ignore[return-value]

    return decorator


def timed(budget_ms: float) -> Callable[[F], F]:
    """Record execution latency and log a warning when over SLA budget."""

    def decorator(fn: F) -> F:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            res = fn(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms > budget_ms:
                logger.warning("%s exceeded budget: %.1f ms > %.1f ms", fn.__name__, elapsed_ms, budget_ms)
            return res

        return wrapper  # type: ignore[return-value]

    return decorator