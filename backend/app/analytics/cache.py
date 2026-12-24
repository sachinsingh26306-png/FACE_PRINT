"""Dataset-fingerprint-keyed in-memory cache for analytical computations."""

from __future__ import annotations

import threading
import time
from typing import Any


class AnalyticsCache:
    """Thread-safe cache keyed by (dataset_hash, analysis_name).

    Automatically invalidates whenever participants, sessions, or embeddings change,
    and supports explicit clearing on participant edits/deletions.
    """

    def __init__(self, ttl_seconds: float = 3600.0) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._store: dict[str, tuple[str, float, Any]] = {}

    def get(self, key: str, dataset_hash: str) -> Any | None:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            cached_hash, created_at, value = entry
            if cached_hash != dataset_hash or (time.monotonic() - created_at) > self._ttl:
                self._store.pop(key, None)
                return None
            return value

    def set(self, key: str, dataset_hash: str, value: Any) -> None:
        with self._lock:
            self._store[key] = (dataset_hash, time.monotonic(), value)

    def invalidate_all(self) -> None:
        with self._lock:
            self._store.clear()


_cache = AnalyticsCache()


def get_analytics_cache() -> AnalyticsCache:
    return _cache


def invalidate_analytics_cache() -> None:
    _cache.invalidate_all()
