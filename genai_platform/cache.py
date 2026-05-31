"""A tiny cache abstraction. NullCache is the default and does nothing, so the
platform runs with no cache and no Redis dependency. RedisCache adds an
exact-match cache for expensive operations (grounded answers, generations) with
a TTL and graceful fallback: if Redis is unreachable, it degrades to a miss
rather than failing the request.
"""
from __future__ import annotations

import hashlib
import os


def cache_key(*parts: str) -> str:
    raw = "|".join(parts)
    return "genai:" + hashlib.sha256(raw.encode()).hexdigest()[:24]


class NullCache:
    enabled = False

    def get(self, key: str) -> str | None:
        return None

    def set(self, key: str, value: str, ttl: int = 3600) -> None:
        return None


class RedisCache:
    enabled = True

    def __init__(self, url: str | None = None) -> None:
        import redis  # lazy
        self._url = url or os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self._client = redis.Redis.from_url(self._url, socket_connect_timeout=1)

    def get(self, key: str) -> str | None:
        try:
            v = self._client.get(key)
            return v.decode() if v else None
        except Exception:
            return None  # degrade to a miss

    def set(self, key: str, value: str, ttl: int = 3600) -> None:
        try:
            self._client.set(key, value, ex=ttl)
        except Exception:
            return None


def get_cache():
    if os.getenv("GENAI_CACHE", "none").lower() == "redis":
        try:
            return RedisCache()
        except Exception:
            return NullCache()
    return NullCache()
