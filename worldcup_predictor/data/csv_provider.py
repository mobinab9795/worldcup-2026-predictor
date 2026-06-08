"""Real international-football data from a CSV results file.

Reads the public martj42 "international_results" dataset (date, home_team,
away_team, home_score, away_score, tournament, city, country, neutral) which
covers ~150 years of internationals AND the scheduled World Cup 2026 fixtures
(rows with empty/NA scores). This single file powers, with NO paid API:

  * historical_matches()  -> Elo training + backtesting (completed rows)
  * get_team()            -> recent-form from a team's latest completed games
  * upcoming_fixtures()   -> the not-yet-played rows (e.g. World Cup 2026)

It has no player data, so the goal-scorer model degrades (with a warning);
`goalscorers.csv` from the same source can be added later to restore it.
"""

from __future__ import annotations

import bisect
import csv
import os
from typing import Dict, List, Optional, Tuple

from .provider import (DataProvider, Team, Player, MatchResult, Fixture,
                       HistoricalMatch, MatchOdds, FinalResult)
from .errors import MatchNotFinishedError, APIError

# Elo importance weighting by competition (bigger = counts more).
_IMPORTANCE = {
    "FIFA World Cup": 1.5,
    "Copa América": 1.3, "UEFA Euro": 1.3, "African Cup of Nations": 1.2,
    "AFC Asian Cup": 1.2, "Gold Cup": 1.1,
    "UEFA Nations League": 1.1, "FIFA World Cup qualification": 1.2,
    "Friendly": 0.8,
}
_FORM_WINDOW = 12

# Scorer-profile parameters.
_GOAL_DECAY_PER_YEAR = 0.80     # recency: a goal ~3 years old is worth ~half
_RECENT_YEARS = 2.0            # window counted as "recent scoring form"
_MAX_SQUAD = 30               # cap profiled scorers per team
_MIN_GOAL_RECORDS = 8         # below this, scorer data is "insufficient"


def _importance(tournament: str) -> float:
    for key, val in _IMPORTANCE.items():
        if key.lower() in (tournament or "").lower():
            return val
    return 1.0


def _num(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _year(date: str) -> float:
    """Fractional year from an ISO date string (for recency weighting)."""
    try:
        y, m, *_ = date.split("-")
        return int(y) + (int(m) - 1) / 12.0
    except (ValueError, IndexError):
        return 0.0


class CSVHistoricalProvider(DataProvider):
    def __init__(self, results_path: str, *, form_window: int = _FORM_WINDOW,
                 upcoming_tournament: str = "FIFA World Cup",
                 goalscorers_path: Optional[str] = None,
                 odds_path: Optional[str] = None,
                 baseline: Optional[float] = None):
        if not os.path.exists(results_path):
            raise FileNotFoundError(f"Results CSV not found: {results_path}")
        self.form_window = form_window
        self.upcoming_tournament = upcoming_tournament
        self._completed: List[Dict] = []
        self._upcoming_rows: List[Dict] = []
        self._by_team: Dict[str, List[Dict]] = {}
        self._teams: set = set()
        self._baseline = baseline
        # Scorer data (optional): per-team sorted goal events + per-match actuals.
        self._goal_dates: Dict[str, List[str]] = {}          # team -> [date,...] sorted
        self._goal_events: Dict[str, List[Tuple]] = {}       # team -> [(scorer,penalty),...]
        self._match_scorers: Dict[Tuple, List[Tuple]] = {}   # (date,home,away)->[(team,scorer)]
        self._goal_record_count = 0
        self._load(results_path)
        if goalscorers_path is None:
            cand = os.path.join(os.path.dirname(results_path), "goalscorers.csv")
            goalscorers_path = cand if os.path.exists(cand) else None
        self.has_scorer_data = bool(goalscorers_path)
        if goalscorers_path:
            self._load_goalscorers(goalscorers_path)
        # Optional bookmaker odds (free, user-supplied CSV; benchmark only).
        self._odds: Dict[str, MatchOdds] = {}
        if odds_path is None:
            cand = os.path.join(os.path.dirname(results_path), "odds.csv")
            odds_path = cand if os.path.exists(cand) else None
        self.has_odds = bool(odds_path)
        if odds_path:
            self._load_odds(odds_path)

    # ------------------------------------------------------------------ load
    def _load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                home, away = row.get("home_team"), row.get("away_team")
                if not home or not away:
                    continue
                self._teams.add(home)
                self._teams.add(away)
                hs, as_ = _num(row.get("home_score")), _num(row.get("away_score"))
                neutral = str(row.get("neutral", "")).strip().lower() == "true"
                rec = {"date": row.get("date", ""), "home": home, "away": away,
                       "hs": hs, "as": as_, "neutral": neutral,
                       "tournament": row.get("tournament", "Friendly")}
                if hs is None or as_ is None:
                    self._upcoming_rows.append(rec)
                else:
                    self._completed.append(rec)
        self._completed.sort(key=lambda r: r["date"])      # oldest -> newest
        for r in self._completed:
            self._by_team.setdefault(r["home"], []).append(r)
            self._by_team.setdefault(r["away"], []).append(r)
        # Look up a played result by (date, home, away) - used to auto-evaluate
        # predictions once a previously-upcoming fixture becomes completed.
        self._completed_by_key = {(r["date"], r["home"], r["away"]): r
                                  for r in self._completed}
        self._upcoming_keys = {(r["date"], r["home"], r["away"])
                               for r in self._upcoming_rows}

    def _load_goalscorers(self, path: str) -> None:
        """Index real goal events by scoring team (own goals excluded) and by
        match, both for scorer profiling and for scorer backtesting."""
        rows = []
        with open(path, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                team, scorer = row.get("team"), row.get("scorer")
                if not team or not scorer:
                    continue
                own = str(row.get("own_goal", "")).strip().lower() == "true"
                if own:
                    continue            # own goals aren't the scorer's team's credit
                pen = str(row.get("penalty", "")).strip().lower() == "true"
                rows.append((row.get("date", ""), row.get("home_team", ""),
                             row.get("away_team", ""), team, scorer, pen))
        rows.sort(key=lambda x: x[0])   # chronological
        for date, home, away, team, scorer, pen in rows:
            self._goal_dates.setdefault(team, []).append(date)
            self._goal_events.setdefault(team, []).append((scorer, pen))
            self._match_scorers.setdefault((date, home, away), []).append((team, scorer))
        self._goal_record_count = len(rows)

    # ----------------------------------------------------- interface methods
    def is_live(self) -> bool:
        return False        # historical snapshot, not real-time team news

    def list_teams(self) -> List[str]:
        return sorted(self._teams)

    def resolve(self, name: str) -> Optional[str]:
        wanted = name.strip().lower()
        for t in self._teams:
            if t.lower() == wanted:
                return t
        matches = [t for t in self._teams if wanted in t.lower()]
        return matches[0] if len(matches) == 1 else (matches[0] if matches else None)

    def population_baseline(self) -> Optional[float]:
        if self._baseline is None:
            recent = self._completed[-4000:] or self._completed
            goals = sum(r["hs"] + r["as"] for r in recent)
            self._baseline = (goals / (2 * len(recent))) if recent else 1.4
        return self._baseline

    def get_team(self, name: str) -> Team:
        canonical = self.resolve(name)
        if canonical is None:
            raise KeyError(f"Team not found: {name!r}")
        games = self._by_team.get(canonical, [])[-self.form_window:]
        recent: List[MatchResult] = []
        for g in games:
            is_home = g["home"] == canonical
            recent.append(MatchResult(
                date=g["date"],
                opponent=g["away"] if is_home else g["home"],
                goals_for=g["hs"] if is_home else g["as"],
                goals_against=g["as"] if is_home else g["hs"],
                venue=("neutral" if g["neutral"] else ("home" if is_home else "away")),
                competition=g["tournament"],
            ))
        return Team(name=canonical, code=canonical[:3].upper(),
                    recent_matches=recent, squad=self.build_squad(canonical))

    # ----------------------------------------------------- scorer profiles
    def build_squad(self, team: str, before_date: Optional[str] = None) -> List[Player]:
        """Recency-weighted scorer profiles for a team, optionally as-of a date.

        Weights each historical goal by exp. decay on its age (recent goals
        count for more) and flags penalty takers. Goals/match and minutes are
        unavailable in this feed, so the recency-weighted goal tally is used
        directly as the player's scoring share (`scoring_weight`).
        """
        dates = self._goal_dates.get(team)
        events = self._goal_events.get(team)
        if not dates:
            return []
        cut = bisect.bisect_left(dates, before_date) if before_date else len(dates)
        if cut <= 0:
            return []
        ref = _year(dates[cut - 1])     # most recent goal available = "now"
        agg: Dict[str, Dict] = {}
        for i in range(cut):
            scorer, pen = events[i]
            age = max(0.0, ref - _year(dates[i]))
            w = _GOAL_DECAY_PER_YEAR ** age
            a = agg.setdefault(scorer, {"goals": 0, "weight": 0.0,
                                        "recent": 0, "pen": False})
            a["goals"] += 1
            a["weight"] += w
            if age <= _RECENT_YEARS:
                a["recent"] += 1
            a["pen"] = a["pen"] or pen
        players = [Player(name=s, position="", goals=a["goals"], matches=0,
                          minutes=0, recent_goals=a["recent"],
                          is_penalty_taker=a["pen"], scoring_weight=a["weight"])
                   for s, a in agg.items()]
        players.sort(key=lambda p: p.scoring_weight, reverse=True)
        return players[:_MAX_SQUAD]

    def scorer_record_count(self, team: str, before_date: Optional[str] = None) -> int:
        dates = self._goal_dates.get(team)
        if not dates:
            return 0
        return bisect.bisect_left(dates, before_date) if before_date else len(dates)

    def actual_scorers(self, date: str, home: str, away: str) -> Dict[str, set]:
        """Players who actually scored in a match, grouped by scoring team."""
        out: Dict[str, set] = {}
        for team, scorer in self._match_scorers.get((date, home, away), []):
            out.setdefault(team, set()).add(scorer)
        return out

    def get_result(self, fixture_id, team_a=None, team_b=None) -> FinalResult:
        """Final score + scorers for a fixture that has been played.

        `fixture_id` is the `{date}_{home}_{away}` id from upcoming_fixtures,
        so the date is its first 10 chars. Raises MatchNotFinishedError when
        the match hasn't been played yet (so the auto-updater can skip it).
        """
        date = fixture_id[:10] if len(fixture_id) >= 10 and fixture_id[4:5] == "-" else None
        rec, flip = None, False
        if date and team_a and team_b:
            rec = self._completed_by_key.get((date, team_a, team_b))
            if rec is None and self._completed_by_key.get((date, team_b, team_a)):
                rec, flip = self._completed_by_key[(date, team_b, team_a)], True
        if rec is None:
            # Still scheduled (not played) -> not finished; else genuinely absent.
            if date and ((date, team_a, team_b) in self._upcoming_keys
                         or (date, team_b, team_a) in self._upcoming_keys):
                raise MatchNotFinishedError("NS")
            raise MatchNotFinishedError("not in dataset / not played")
        hs, as_ = rec["hs"], rec["as"]
        ga, gb = (as_, hs) if flip else (hs, as_)
        sc_map = self.actual_scorers(rec["date"], rec["home"], rec["away"])
        scorers = sorted({s for names in sc_map.values() for s in names})
        return FinalResult(goals_a=ga, goals_b=gb, scorers=scorers, status="FT")

    def matches_with_scorers(self, limit: Optional[int] = None) -> List[Dict]:
        """Completed matches that have goal-scorer records (chronological)."""
        out = [r for r in self._completed
               if (r["date"], r["home"], r["away"]) in self._match_scorers]
        return out[-limit:] if limit else out

    def historical_matches(self) -> List[HistoricalMatch]:
        return [HistoricalMatch(
            date=r["date"], home=r["home"], away=r["away"],
            goals_home=r["hs"], goals_away=r["as"], neutral=r["neutral"],
            competition=r["tournament"], importance=_importance(r["tournament"]))
            for r in self._completed]

    @staticmethod
    def _fixture_id(date: str, home: str, away: str) -> str:
        return f"{date}_{home}_{away}".replace(" ", "_")

    def _load_odds(self, path: str) -> None:
        """Load free, user-supplied bookmaker odds (benchmark/calibration only).

        CSV columns: date, home_team, away_team, home_odds, draw_odds,
        away_odds[, bookmaker]. Keyed to fixtures the same way upcoming_fixtures
        builds ids, so the engine picks them up automatically.
        """
        with open(path, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    odds = MatchOdds(float(row["home_odds"]), float(row["draw_odds"]),
                                     float(row["away_odds"]),
                                     bookmaker=row.get("bookmaker", "consensus"))
                except (KeyError, TypeError, ValueError):
                    continue
                fid = self._fixture_id(row.get("date", ""), row.get("home_team", ""),
                                       row.get("away_team", ""))
                self._odds[fid] = odds

    def get_odds(self, fixture_id) -> Optional[MatchOdds]:
        return self._odds.get(fixture_id) if fixture_id else None

    def upcoming_fixtures(self) -> List[Fixture]:
        rows = [r for r in self._upcoming_rows
                if self.upcoming_tournament.lower() in r["tournament"].lower()]
        rows = rows or self._upcoming_rows
        rows.sort(key=lambda r: r["date"])
        out: List[Fixture] = []
        for i, r in enumerate(rows[:64]):
            out.append(Fixture(
                fixture_id=f"{r['date']}_{r['home']}_{r['away']}".replace(" ", "_"),
                date=r["date"], team_a=r["home"], team_b=r["away"],
                competition=r["tournament"],
                host=(None if r["neutral"] else r["home"])))
        return out
