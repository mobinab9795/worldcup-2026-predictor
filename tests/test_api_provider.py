"""Tests for the API-Football provider using a FAKE transport.

No live API calls are made: a `FakeTransport` returns canned api-sports.io
JSON. This exercises endpoint mapping, caching, error handling and a full
end-to-end prediction against the API provider.

Run:  py -m pytest tests/test_api_provider.py   (or  py tests/test_api_provider.py)
"""

from __future__ import annotations

import os
import sys
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldcup_predictor.data.api_football_provider import APIFootballProvider
from worldcup_predictor.data.cache import InMemoryCache
from worldcup_predictor.data.errors import (RateLimitError, TeamNotFoundError,
                                            MatchNotFinishedError)
from worldcup_predictor.engine import MatchPredictor
from worldcup_predictor import config


# --------------------------------------------------------------------------
# Canned-response builders (minimal shapes matching API-Football v3)
# --------------------------------------------------------------------------
_TEAM_IDS = {"brazil": 10, "japan": 20}


def _ok(response, paging_total=1, page=1):
    return {"errors": [], "results": len(response),
            "paging": {"current": page, "total": paging_total},
            "response": response}


def _team_search(name):
    tid = _TEAM_IDS.get(name.strip().lower())
    if tid is None:
        return _ok([])
    return _ok([{"team": {"id": tid, "name": name.strip().title()}}])


def _recent_for(team_id):
    # Two finished matches (newest first, as the API returns them).
    return _ok([
        {"fixture": {"id": 1, "date": "2026-03-25T18:00:00+00:00",
                     "status": {"short": "FT"}},
         "league": {"name": "Friendly"},
         "teams": {"home": {"id": team_id, "name": "Home"},
                   "away": {"id": 999, "name": "Opponent A"}},
         "goals": {"home": 2, "away": 0}},
        {"fixture": {"id": 2, "date": "2026-03-21T18:00:00+00:00",
                     "status": {"short": "FT"}},
         "league": {"name": "Friendly"},
         "teams": {"home": {"id": 888, "name": "Opponent B"},
                   "away": {"id": team_id, "name": "Away"}},
         "goals": {"home": 1, "away": 3}},
    ])


def _players_for(team_id):
    return _ok([
        {"player": {"name": "Star Striker"},
         "statistics": [{"games": {"appearences": 10, "minutes": 850,
                                   "position": "Attacker"},
                         "goals": {"total": 8}, "penalty": {"scored": 2}}]},
        {"player": {"name": "Midfield General"},
         "statistics": [{"games": {"appearences": 11, "minutes": 990,
                                   "position": "Midfielder"},
                         "goals": {"total": 3}, "penalty": {"scored": 0}}]},
    ])


class FakeTransport:
    """Routes a request URL to a canned response; counts calls per URL."""

    def __init__(self, mode="ok"):
        self.mode = mode
        self.calls = []

    def __call__(self, url, headers, timeout):
        self.calls.append(url)
        if self.mode == "ratelimit":
            return 429, {"message": "Too many requests"}
        if self.mode == "network500":
            return 503, {}

        parsed = urllib.parse.urlparse(url)
        path = parsed.path.lstrip("/")
        params = dict(urllib.parse.parse_qsl(parsed.query))

        if path == "teams":
            if "search" in params:
                return 200, _team_search(params["search"])
            return 200, _ok([{"team": {"id": 10, "name": "Brazil"}},
                             {"team": {"id": 20, "name": "Japan"}}])
        if path == "players":
            return 200, _players_for(int(params.get("team", 0)))
        if path == "fixtures/headtohead":
            return 200, _ok([])  # no H2H in fixtures
        if path == "fixtures/events":
            return 200, _ok([
                {"type": "Goal", "detail": "Normal Goal",
                 "player": {"name": "Star Striker"}},
                {"type": "Goal", "detail": "Own Goal",
                 "player": {"name": "Defender X"}},   # excluded
            ])
        if path == "fixtures":
            if "id" in params:
                fid = params["id"]
                status = "PST" if fid == "999" else "FT"
                return 200, _ok([{"fixture": {"id": int(fid),
                                              "status": {"short": status}},
                                  "teams": {"home": {"id": 10, "name": "Brazil"},
                                            "away": {"id": 20, "name": "Japan"}},
                                  "goals": {"home": 3, "away": 1}}])
            if "team" in params:
                return 200, _recent_for(int(params["team"]))
            if "next" in params:
                return 200, _ok([
                    {"fixture": {"id": 555, "date": "2026-06-13T18:00:00+00:00",
                                 "status": {"short": "NS"}},
                     "league": {"name": "World Cup 2026"},
                     "teams": {"home": {"id": 10, "name": "Brazil"},
                               "away": {"id": 20, "name": "Japan"}}},
                    {"fixture": {"id": 556, "date": "2026-06-14T18:00:00+00:00",
                                 "status": {"short": "PST"}},  # postponed -> skipped
                     "league": {"name": "World Cup 2026"},
                     "teams": {"home": {"id": 10, "name": "Brazil"},
                               "away": {"id": 20, "name": "Japan"}}},
                ])
        return 200, _ok([])


def _provider(mode="ok"):
    return APIFootballProvider("FAKEKEY", cache=InMemoryCache(),
                               transport=FakeTransport(mode))


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def test_resolve_and_get_team_mapping():
    p = _provider()
    assert p.resolve("brazil") == "Brazil"
    team = p.get_team("Brazil")
    assert team.name == "Brazil"
    assert len(team.recent_matches) == 2
    # Oldest-first after reversal; first stored match was the away 3-1 win.
    assert team.recent_matches[0].goals_for == 3
    assert any(pl.position == "FWD" for pl in team.squad)
    assert any(pl.is_penalty_taker for pl in team.squad)


def test_upcoming_fixtures_filters_non_scheduled():
    p = _provider()
    fixtures = p.upcoming_fixtures()
    assert len(fixtures) == 1            # the postponed one is filtered out
    assert fixtures[0].fixture_id == "555"
    assert fixtures[0].team_a == "Brazil"


def test_caching_avoids_duplicate_calls():
    transport = FakeTransport()
    p = APIFootballProvider("K", cache=InMemoryCache(), transport=transport)
    p.upcoming_fixtures()
    p.upcoming_fixtures()
    upcoming_calls = [u for u in transport.calls if "next=" in u]
    assert len(upcoming_calls) == 1      # second call served from cache


def test_rate_limit_raised():
    p = _provider(mode="ratelimit")
    try:
        p.upcoming_fixtures()
        assert False, "expected RateLimitError"
    except RateLimitError:
        pass


def test_team_not_found_is_keyerror():
    p = _provider()
    try:
        p.get_team("Atlantis")
        assert False, "expected TeamNotFoundError"
    except TeamNotFoundError:
        pass
    # Also catchable as KeyError (backwards compatibility with existing CLI).
    assert issubclass(TeamNotFoundError, KeyError)


def test_get_result_finished_and_postponed():
    p = _provider()
    res = p.get_result("555", "Brazil", "Japan")
    assert (res.goals_a, res.goals_b) == (3, 1)
    assert "Star Striker" in res.scorers
    assert "Defender X" not in res.scorers      # own goal excluded

    try:
        p.get_result("999")
        assert False, "expected MatchNotFinishedError"
    except MatchNotFinishedError as e:
        assert e.status == "PST"


def test_server_error_raises():
    from worldcup_predictor.data.errors import APIError
    p = _provider(mode="network500")
    try:
        p.upcoming_fixtures()
        assert False, "expected APIError"
    except APIError:
        pass


def test_end_to_end_prediction_with_api_provider():
    p = _provider()
    forecast = MatchPredictor(p).predict("Brazil", "Japan")
    total = (forecast.score.prob_home_win + forecast.score.prob_draw
             + forecast.score.prob_away_win)
    assert abs(total - 1.0) < 1e-6
    # Primary + alternative are two scorelines within the same (top) outcome.
    assert forecast.conservative.region == forecast.alternative.region
    assert forecast.conservative.score != forecast.alternative.score
    assert forecast.top_scorer.player


def test_config_fallback_to_mock_without_key():
    # Ensure no key is visible, then ask for the API provider explicitly.
    saved = {k: os.environ.pop(k, None)
             for k in ("API_FOOTBALL_KEY", "APISPORTS_KEY", "RAPIDAPI_KEY",
                       "WORLDCUP_PROVIDER")}
    try:
        provider, desc = config.build_provider("api")
        assert provider.__class__.__name__ == "MockDataProvider"
        assert "fallback" in desc
        # With an explicit key we get the real provider.
        provider2, desc2 = config.build_provider("api", api_key="XYZ")
        assert provider2.__class__.__name__ == "APIFootballProvider"
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
