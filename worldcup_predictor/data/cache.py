"""Tiny pluggable response cache with per-entry TTL.

Used by the API provider so repeated lookups (and re-runs) don't burn the
API quota. Two implementations:

  * InMemoryCache - process-lifetime only (handy for tests).
  * JsonFileCache - persists to a JSON file between runs.

Both expose the same get/set interface, so either can be injected.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Optional


class InMemoryCache:
    def __init__(self) -> None:
        self._d: dict = {}

    def get(self, key: str) -> Optional[Any]:
        entry = self._d.get(key)
        if entry is None:
            return None
        value, expires = entry
        if expires is not None and time.time() > expires:
            self._d.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        expires = time.time() + ttl if ttl else None
        self._d[key] = (value, expires)


class JsonFileCache:
    def __init__(self, path: str) -> None:
        self.path = path
        self._d = self._load()

    def _load(self) -> dict:
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    return json.load(fh)
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save(self) -> None:
        try:
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self._d, fh)
        except OSError:
            pass  # cache is best-effort; never crash on a write failure

    def get(self, key: str) -> Optional[Any]:
        entry = self._d.get(key)
        if entry is None:
            return None
        if entry.get("exp") is not None and time.time() > entry["exp"]:
            self._d.pop(key, None)
            self._save()
            return None
        return entry.get("v")

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        expires = time.time() + ttl if ttl else None
        self._d[key] = {"v": value, "exp": expires}
        self._save()
