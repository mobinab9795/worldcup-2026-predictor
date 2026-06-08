"""API-Football (api-sports.io / RapidAPI) data provider.

Implements the SAME `DataProvider` interface as `MockDataProvider`, so the
engine, learning loop and CLI work against it unchanged. Docs:
https://www.api-football.com/documentation-v3

Design choices that matter for production:
  * Network I/O goes through a single injectable `transport` callable, so
    tests can supply canned responses with zero live calls.
  * Every request is cached with a per-endpoint TTL to protect the quota.
  * Errors are mapped to the typed exceptions in errors.py (rate limit,
    team/player missing, postponed match, network failure).
  * `population_baseline()` returns a constant so the engine never has to
    fetch every team just to compute its league average.

Endpoint map:
  resolve / get_team id   -> GET /teams?search=
  recent results          -> GET /fixtures?team=&last=
  squad / player stats    -> GET /players?team=&season=  (paged)
  head-to-head            -> GET /fixtures/headtohead?h2h=
  upcoming fixtures       -> GET /fixtures?next=
  final result            -> GET /fixtures?id=
  scorers                 -> GET /fixtures/events?fixture=
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

from .provider import (DataProvider, Team, Player, MatchResult, Fixture,
                       FinalResult, MatchOdds)
from .cache import InMemoryCache, JsonFileCache
from .errors import (APIError, NetworkError, RateLimitError, TeamNotFoundError,
                     PlayerDataUnavailable, MatchNotFinishedError)


# Status code groups (API-Football "short" codes).
_FINISHED = {"FT", "AET", "PEN"}
_UNFINISHED_SCHEDULED = {"TBD", "NS", "PST", "CANC", "ABD", "AWD", "WO", "SUSP", "INT"}

# Per-endpoint cache TTLs (seconds). Tunable.
_TTL = {
    "teams": 7 * 24 * 3600,      # team ids barely change
    "players": 24 * 3600,
    "fixtures_recent": 6 * 3600,
    "fixtures_upcoming": 3600,
    "h2h": 24 * 3600,
    "result": 300,               # short: a "live" fixture may still be playing
    "events": 24 * 3600,
    "injuries": 6 * 3600,        # availability changes through the week
    "lineups": 600,              # confirmed ~1h before kickoff; refresh often
    "odds": 1800,                # markets move; keep reasonably fresh
}

# Transport contract: (url, headers, timeout) -> (status_code, parsed_json_dict)
Transport = Callable[[str, Dict[str, str], float], Tuple[int, dict]]


def _urllib_transport(url: str, headers: Dict[str, str], timeout: float) -> Tuple[int, dict]:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, body
    except urllib.error.HTTPError as e:           # 4xx/5xx with a body
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:
            body = {}
        return e.code, body
    except (urllib.error.URLError, socket.timeout, TimeoutError) as e:
        raise NetworkError(f"Could not reach API: {e}") from e


def _pos(api_position: Optional[str]) -> str:
    m = {"Goalkeeper": "GK", "Defender": "DEF", "Midfielder": "MID", "Attacker": "FWD"}
    return m.get(api_position or "", "MID")


class APIFootballProvider(DataProvider):
    def __init__(self, api_key: str, *,
                 host: str = "v3.football.api-sports.io",
                 season: int = 2026,
                 league: Optional[int] = None,
                 baseline: float = 1.4,
                 timeout: float = 12.0,
                 cache=None,
                 transport: Optional[Transport] = None):
        if not api_key:
            raise ValueError("APIFootballProvider requires an api_key.")
        self.api_key = api_key
        self.host = host
        self.season = season
        self.league = league
        self._baseline = baseline
        self.timeout = timeout
        self.cache = cache if cache is not None else InMemoryCache()
        self._transport = transport or _urllib_transport
        self._resolved: Dict[str, str] = {}   # lowercase name -> canonical name

    # ------------------------------------------------------------------ HTTP
    def _headers(self) -> Dict[str, str]:
        if "rapidapi" in self.host:
            return {"x-rapidapi-key": self.api_key, "x-rapidapi-host": self.host}
        return {"x-apisports-key": self.api_key}

    def _request(self, path: str, params: Dict, ttl_key: str) -> dict:
        """GET an endpoint with caching + typed error handling."""
        clean = {k: v for k, v in params.items() if v is not None}
        query = urllib.parse.urlencode(sorted(clean.items()))
        cache_key = f"{path}?{query}"
        ttl = _TTL.get(ttl_key, 3600)

        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        url = f"https://{self.host}/{path}?{query}"
        status, body = self._transport(url, self._headers(), self.timeout)

        if status == 429:
            raise RateLimitError("API rate limit / quota exceeded (HTTP 429).")
        if status >= 500:
            raise APIError(f"API server error (HTTP {status}).")
        if status != 200:
            raise APIError(f"Unexpected API status HTTP {status}: {body!r}")

        # API-Football returns 200 even for some errors; inspect the body.
        errs = body.get("errors")
        if errs:
            text = json.dumps(errs).lower()
            if "rate" in text or "limit" in text or "requests" in text:
                raise RateLimitError(f"API quota error: {errs}")
            raise APIError(f"API error: {errs}")

        # Only cache successful, real responses.
        self.cache.set(cache_key, body, ttl=ttl)
        return body

    # -------------------------------------------------------------- helpers
    def _resolve_team(self, name: str) -> Tuple[int, str]:
        """Return (team_id, canonical_name) or raise TeamNotFoundError."""
        body = self._request("teams", {"search": name.strip()}, "teams")
        resp = body.get("response") or []
        if not resp:
            raise TeamNotFoundError(name)
        team = resp[0].get("team", {})
        tid, canonical = team.get("id"), team.get("name")
        if tid is None or canonical is None:
            raise TeamNotFoundError(name)
        self._resolved[canonical.lower()] = canonical
        self._resolved[name.strip().lower()] = canonical
        return tid, canonical

    # ----------------------------------------------------- interface methods
    def population_baseline(self) -> Optional[float]:
        return self._baseline

    def resolve(self, name: str) -> Optional[str]:
        key = name.strip().lower()
        if key in self._resolved:
            return self._resolved[key]
        try:
            _, canonical = self._resolve_team(name)
            return canonical
        except (TeamNotFoundError, APIError):
            return None

    def list_teams(self) -> List[str]:
        """Best-effort team list.

        If a league is configured we fetch its teams; otherwise we can only
        offer the names already resolved this session (the API has no cheap
        "all teams" call). The engine no longer relies on this for baselines.
        """
        if self.league is not None:
            body = self._request("teams",
                                  {"league": self.league, "season": self.season},
                                  "teams")
            return sorted(t["team"]["name"] for t in body.get("response", [])
                          if t.get("team", {}).get("name"))
        return sorted(set(self._resolved.values()))

    def is_live(self) -> bool:
        return True

    def get_team(self, name: str) -> Team:
        tid, canonical = self._resolve_team(name)
        recent = self._recent_matches(tid, canonical)
        squad = self._squad(tid)
        self._apply_injuries(tid, squad)     # mark unavailable players
        return Team(name=canonical, code=canonical[:3].upper(),
                    recent_matches=recent, squad=squad)

    def _apply_injuries(self, team_id: int, squad: List[Player]) -> None:
        """Flag injured/suspended players unavailable (best-effort)."""
        try:
            body = self._request("injuries",
                                 {"team": team_id, "season": self.season}, "injuries")
        except (APIError, Exception):
            return                            # availability is best-effort
        out = {}
        for entry in body.get("response", []):
            p = entry.get("player", {})
            name = p.get("name")
            if name:
                out[name] = (p.get("type") or "unavailable")
        for player in squad:
            if player.name in out:
                player.available = False
                player.status = out[player.name].lower()[:20]

    def lineup_confirmed(self, fixture_id) -> Optional[bool]:
        if fixture_id is None:
            return None
        try:
            body = self._request("fixtures/lineups", {"fixture": fixture_id}, "lineups")
        except APIError:
            return None
        return bool(body.get("response"))

    def get_odds(self, fixture_id) -> Optional[MatchOdds]:
        """1X2 (match-winner) decimal odds, first available bookmaker."""
        if fixture_id is None:
            return None
        try:
            body = self._request("odds", {"fixture": fixture_id, "bet": 1}, "odds")
        except APIError:
            return None
        for resp in body.get("response", []):
            for bm in resp.get("bookmakers", []):
                for bet in bm.get("bets", []):
                    vals = {v.get("value"): v.get("odd") for v in bet.get("values", [])}
                    try:
                        return MatchOdds(float(vals["Home"]), float(vals["Draw"]),
                                         float(vals["Away"]),
                                         bookmaker=bm.get("name", "bookmaker"))
                    except (KeyError, TypeError, ValueError):
                        continue
        return None

    def _recent_matches(self, team_id: int, team_name: str) -> List[MatchResult]:
        body = self._request("fixtures", {"team": team_id, "last": 10},
                             "fixtures_recent")
        out: List[MatchResult] = []
        for fx in body.get("response", []):
            if fx.get("fixture", {}).get("status", {}).get("short") not in _FINISHED:
                continue
            teams, goals = fx.get("teams", {}), fx.get("goals", {})
            home = teams.get("home", {})
            away = teams.get("away", {})
            gh, ga = goals.get("home"), goals.get("away")
            if gh is None or ga is None:
                continue
            is_home = home.get("id") == team_id
            out.append(MatchResult(
                date=(fx.get("fixture", {}).get("date") or "")[:10],
                opponent=(away if is_home else home).get("name", "?"),
                goals_for=gh if is_home else ga,
                goals_against=ga if is_home else gh,
                venue="home" if is_home else "away",
                competition=fx.get("league", {}).get("name", "Unknown"),
            ))
        # API returns newest-first; the model expects oldest-first.
        out.reverse()
        return out

    def _squad(self, team_id: int) -> List[Player]:
        players: List[Player] = []
        page, total_pages = 1, 1
        while page <= total_pages and page <= 5:    # cap pages -> protect quota
            body = self._request("players",
                                 {"team": team_id, "season": self.season, "page": page},
                                 "players")
            total_pages = body.get("paging", {}).get("total", 1) or 1
            for entry in body.get("response", []):
                p = entry.get("player", {})
                stats = entry.get("statistics", [])
                goals = sum((s.get("goals", {}).get("total") or 0) for s in stats)
                minutes = sum((s.get("games", {}).get("minutes") or 0) for s in stats)
                apps = sum((s.get("games", {}).get("appearences") or 0) for s in stats)
                pens = sum((s.get("penalty", {}).get("scored") or 0) for s in stats)
                position = next((s.get("games", {}).get("position") for s in stats
                                 if s.get("games", {}).get("position")), None)
                players.append(Player(
                    name=p.get("name", "?"),
                    position=_pos(position),
                    goals=goals, matches=apps, minutes=minutes,
                    is_penalty_taker=pens > 0,
                ))
            page += 1
        if not players:
            raise PlayerDataUnavailable(f"No player data for team id {team_id}.")
        return players

    def head_to_head(self, team_a: str, team_b: str) -> List[MatchResult]:
        try:
            id_a, _ = self._resolve_team(team_a)
            id_b, _ = self._resolve_team(team_b)
        except TeamNotFoundError:
            return []
        body = self._request("fixtures/headtohead",
                             {"h2h": f"{id_a}-{id_b}", "last": 10}, "h2h")
        out: List[MatchResult] = []
        for fx in body.get("response", []):
            if fx.get("fixture", {}).get("status", {}).get("short") not in _FINISHED:
                continue
            teams, goals = fx.get("teams", {}), fx.get("goals", {})
            home, away = teams.get("home", {}), teams.get("away", {})
            gh, ga = goals.get("home"), goals.get("away")
            if gh is None or ga is None:
                continue
            a_home = home.get("id") == id_a
            out.append(MatchResult(
                date=(fx.get("fixture", {}).get("date") or "")[:10],
                opponent=team_b,
                goals_for=gh if a_home else ga,
                goals_against=ga if a_home else gh,
                competition=fx.get("league", {}).get("name", "Unknown"),
            ))
        return out

    def upcoming_fixtures(self) -> List[Fixture]:
        params = {"next": 20}
        if self.league is not None:
            params = {"league": self.league, "season": self.season, "next": 30}
        body = self._request("fixtures", params, "fixtures_upcoming")
        out: List[Fixture] = []
        for fx in body.get("response", []):
            short = fx.get("fixture", {}).get("status", {}).get("short")
            if short not in {"NS", "TBD"}:
                continue
            teams = fx.get("teams", {})
            home, away = teams.get("home", {}), teams.get("away", {})
            if not home.get("name") or not away.get("name"):
                continue
            out.append(Fixture(
                fixture_id=str(fx.get("fixture", {}).get("id")),
                date=(fx.get("fixture", {}).get("date") or "")[:10],
                team_a=home["name"], team_b=away["name"],
                competition=fx.get("league", {}).get("name", "World Cup 2026"),
            ))
        return out

    def get_result(self, fixture_id: str,
                   team_a: Optional[str] = None,
                   team_b: Optional[str] = None) -> FinalResult:
        body = self._request("fixtures", {"id": fixture_id}, "result")
        resp = body.get("response") or []
        if not resp:
            raise APIError(f"No fixture found with id {fixture_id}.")
        fx = resp[0]
        short = fx.get("fixture", {}).get("status", {}).get("short", "?")
        if short not in _FINISHED:
            raise MatchNotFinishedError(short)
        goals = fx.get("goals", {})
        gh, ga = goals.get("home"), goals.get("away")
        if gh is None or ga is None:
            raise MatchNotFinishedError(short)
        scorers = self._scorers(fixture_id)
        # Home side maps to team_a (matching how upcoming_fixtures was built).
        return FinalResult(goals_a=gh, goals_b=ga, scorers=scorers, status=short)

    def _scorers(self, fixture_id: str) -> List[str]:
        try:
            body = self._request("fixtures/events", {"fixture": fixture_id}, "events")
        except APIError:
            return []   # scorers are a nice-to-have; don't fail the result
        names: List[str] = []
        for ev in body.get("response", []):
            if ev.get("type") == "Goal" and ev.get("detail") not in (
                    "Missed Penalty", "Own Goal"):
                name = ev.get("player", {}).get("name")
                if name:
                    names.append(name)
        return names
