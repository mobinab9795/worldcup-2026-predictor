"""Provider configuration + factory.

Reads settings from environment variables and builds the right data
provider, with graceful fallback to the offline mock when no API key is
available. Nothing here touches the network.

Environment variables
----------------------
  WORLDCUP_PROVIDER     mock | api | auto         (default: mock)
  API_FOOTBALL_KEY      your api-sports.io key    (or APISPORTS_KEY / RAPIDAPI_KEY)
  API_FOOTBALL_HOST     default v3.football.api-sports.io
  API_FOOTBALL_SEASON   default 2026
  API_FOOTBALL_LEAGUE   optional league id (e.g. World Cup) to scope fixtures
  API_FOOTBALL_CACHE    cache file path (default: api_cache.json at project root)
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

from .data import MockDataProvider, DataProvider
from .data.cache import JsonFileCache

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE_PATH = os.path.join(_PROJECT_ROOT, "api_cache.json")


def _env(*names: str, default: Optional[str] = None) -> Optional[str]:
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return default


def api_key_present() -> bool:
    return bool(_env("API_FOOTBALL_KEY", "APISPORTS_KEY", "RAPIDAPI_KEY"))


def build_provider(source: Optional[str] = None,
                   api_key: Optional[str] = None) -> Tuple[DataProvider, str]:
    """Return (provider, human_readable_source_description).

    `source`: "mock", "api", or "auto" (api if a key exists, else mock).
    CLI argument wins over the WORLDCUP_PROVIDER env var.
    """
    source = (source or _env("WORLDCUP_PROVIDER", default="mock")).lower()
    api_key = api_key or _env("API_FOOTBALL_KEY", "APISPORTS_KEY", "RAPIDAPI_KEY")

    if source == "auto":
        source = "api" if api_key else "mock"

    if source in ("csv", "wc2026", "historical"):
        from .data.csv_provider import CSVHistoricalProvider
        path = _env("WORLDCUP_CSV",
                    default=os.path.join(_PROJECT_ROOT, "datasets", "results.csv"))
        return CSVHistoricalProvider(path), f"csv-historical ({os.path.basename(path)})"

    if source in ("api", "apifootball", "api-football"):
        if not api_key:
            # Graceful fallback - never crash just because a key is missing.
            return MockDataProvider(), "mock (fallback: no API key set)"
        # Import lazily so the mock path has zero extra import cost.
        from .data.api_football_provider import APIFootballProvider
        host = _env("API_FOOTBALL_HOST", default="v3.football.api-sports.io")
        season = int(_env("API_FOOTBALL_SEASON", default="2026"))
        league_raw = _env("API_FOOTBALL_LEAGUE")
        league = int(league_raw) if league_raw and league_raw.isdigit() else None
        cache = JsonFileCache(_env("API_FOOTBALL_CACHE", default=DEFAULT_CACHE_PATH))
        provider = APIFootballProvider(api_key, host=host, season=season,
                                       league=league, cache=cache)
        return provider, f"api-football ({host}, season {season})"

    return MockDataProvider(), "mock"
