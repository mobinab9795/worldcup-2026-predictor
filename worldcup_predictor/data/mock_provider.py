"""In-memory mock data provider.

Sample data only — numbers are plausible but invented for demonstration.
This class exists so the whole system runs end-to-end with zero network
access. Swap it for a real `DataProvider` when you wire up an API.

To add a real provider later, create e.g. `api_football_provider.py`:

    class ApiFootballProvider(DataProvider):
        def __init__(self, api_key): ...
        def list_teams(self): ...        # GET /teams
        def get_team(self, name): ...    # GET /fixtures + /players, map to models
        def head_to_head(self, a, b): ...# GET /fixtures/headtohead

and pass an instance to MatchPredictor. Nothing else changes.
"""

from __future__ import annotations

from typing import Dict, List

from .provider import (DataProvider, Team, Player, MatchResult, Fixture,
                       HistoricalMatch, MatchOdds)


def _m(date, opp, gf, ga, venue="neutral", comp="Friendly",
       xgf=None, xga=None) -> MatchResult:
    # Synthetic xG for the mock dataset: a less-extreme version of the actual
    # scoreline, mirroring how real xG regresses fluke results toward the mean
    # (~1.4 goals). This lets the xG-aware code paths run on offline data.
    if xgf is None:
        xgf = round(0.65 * gf + 0.35 * 1.4, 2)
    if xga is None:
        xga = round(0.65 * ga + 0.35 * 1.4, 2)
    return MatchResult(date, opp, gf, ga, venue, comp, xg_for=xgf, xg_against=xga)


# --------------------------------------------------------------------------
# Sample teams.  Matches are ordered oldest -> newest; the engine weights the
# most recent meetings most heavily.
# --------------------------------------------------------------------------
_TEAMS: Dict[str, Team] = {
    "Czech Republic": Team(
        name="Czech Republic", code="CZE", fifa_rank=40,
        recent_matches=[
            _m("2025-09-05", "Albania", 2, 1, comp="WC Qualifier"),
            _m("2025-09-09", "Faroe Islands", 3, 0, comp="WC Qualifier"),
            _m("2025-10-10", "Croatia", 1, 2, comp="WC Qualifier"),
            _m("2025-10-14", "Montenegro", 2, 0, comp="WC Qualifier"),
            _m("2025-11-15", "Norway", 1, 1, comp="Friendly"),
            _m("2025-11-18", "Gibraltar", 4, 0, comp="WC Qualifier"),
            _m("2026-03-21", "Ukraine", 2, 2, comp="Friendly"),
            _m("2026-03-25", "Slovakia", 1, 0, comp="Friendly"),
            _m("2026-05-30", "Austria", 1, 1, comp="Friendly"),
            _m("2026-06-03", "Japan", 0, 1, comp="Friendly"),
        ],
        squad=[
            Player("Patrik Schick", "FWD", 9, 12, 940, is_penalty_taker=True, recent_goals=4),
            Player("Adam Hlozek", "FWD", 4, 11, 720, recent_goals=1),
            Player("Tomas Soucek", "MID", 5, 13, 1130, recent_goals=2),
            Player("Antonin Barak", "MID", 3, 10, 690, recent_goals=1),
            Player("Lukas Provod", "MID", 2, 9, 610, recent_goals=1),
            Player("Vladimir Coufal", "DEF", 0, 12, 1040, recent_goals=0),
            Player("Jindrich Stanek", "GK", 0, 13, 1170, recent_goals=0),
        ],
    ),
    "South Korea": Team(
        name="South Korea", code="KOR", fifa_rank=23,
        recent_matches=[
            _m("2025-09-05", "Jordan", 1, 1, comp="WC Qualifier"),
            _m("2025-09-09", "Iraq", 3, 2, comp="WC Qualifier"),
            _m("2025-10-10", "Kuwait", 3, 0, comp="WC Qualifier"),
            _m("2025-10-14", "Oman", 2, 0, comp="WC Qualifier"),
            _m("2025-11-15", "Palestine", 1, 0, comp="WC Qualifier"),
            _m("2025-11-18", "Iran", 1, 2, comp="WC Qualifier"),
            _m("2026-03-21", "Colombia", 2, 1, comp="Friendly"),
            _m("2026-03-25", "Mexico", 1, 1, comp="Friendly"),
            _m("2026-05-30", "USA", 2, 2, comp="Friendly"),
            _m("2026-06-03", "Paraguay", 2, 0, comp="Friendly"),
        ],
        squad=[
            Player("Son Heung-min", "FWD", 8, 12, 1010, is_penalty_taker=True, recent_goals=3),
            Player("Hwang Hee-chan", "FWD", 5, 11, 760, recent_goals=2),
            Player("Cho Gue-sung", "FWD", 4, 9, 540, recent_goals=2),
            Player("Lee Kang-in", "MID", 4, 12, 940, recent_goals=2),
            Player("Hwang In-beom", "MID", 2, 13, 1120, recent_goals=1),
            Player("Kim Min-jae", "DEF", 1, 12, 1080, recent_goals=0),
            Player("Kim Seung-gyu", "GK", 0, 11, 990, recent_goals=0),
        ],
    ),
    "Brazil": Team(
        name="Brazil", code="BRA", fifa_rank=5,
        recent_matches=[
            _m("2025-09-05", "Chile", 3, 0, comp="WC Qualifier"),
            _m("2025-09-09", "Bolivia", 4, 0, comp="WC Qualifier"),
            _m("2025-10-10", "Uruguay", 2, 1, comp="WC Qualifier"),
            _m("2025-10-14", "Peru", 3, 1, comp="WC Qualifier"),
            _m("2025-11-15", "Argentina", 1, 1, comp="WC Qualifier"),
            _m("2025-11-18", "Venezuela", 2, 0, comp="WC Qualifier"),
            _m("2026-03-21", "France", 2, 2, comp="Friendly"),
            _m("2026-03-25", "Spain", 1, 1, comp="Friendly"),
            _m("2026-05-30", "Japan", 3, 0, comp="Friendly"),
            _m("2026-06-03", "Senegal", 2, 1, comp="Friendly"),
        ],
        squad=[
            Player("Vinicius Junior", "FWD", 9, 12, 1000, recent_goals=4),
            Player("Rodrygo", "FWD", 5, 11, 820, recent_goals=2),
            Player("Raphinha", "FWD", 7, 12, 950, is_penalty_taker=True, recent_goals=3),
            Player("Endrick", "FWD", 4, 8, 430, recent_goals=2),
            Player("Bruno Guimaraes", "MID", 2, 13, 1150, recent_goals=1),
            Player("Marquinhos", "DEF", 1, 12, 1080, recent_goals=0),
            Player("Alisson", "GK", 0, 12, 1080, recent_goals=0),
        ],
    ),
    "Argentina": Team(
        name="Argentina", code="ARG", fifa_rank=1,
        recent_matches=[
            _m("2025-09-05", "Ecuador", 1, 0, comp="WC Qualifier"),
            _m("2025-09-09", "Bolivia", 3, 0, comp="WC Qualifier"),
            _m("2025-10-10", "Venezuela", 2, 0, comp="WC Qualifier"),
            _m("2025-10-14", "Paraguay", 1, 1, comp="WC Qualifier"),
            _m("2025-11-15", "Brazil", 1, 1, comp="WC Qualifier"),
            _m("2025-11-18", "Uruguay", 2, 1, comp="WC Qualifier"),
            _m("2026-03-21", "Chile", 3, 0, comp="WC Qualifier"),
            _m("2026-03-25", "Colombia", 2, 1, comp="WC Qualifier"),
            _m("2026-05-30", "Italy", 2, 0, comp="Friendly"),
            _m("2026-06-03", "Germany", 2, 2, comp="Friendly"),
        ],
        squad=[
            Player("Lionel Messi", "FWD", 8, 11, 880, is_penalty_taker=True, recent_goals=3),
            Player("Julian Alvarez", "FWD", 7, 12, 960, recent_goals=3),
            Player("Lautaro Martinez", "FWD", 6, 11, 740, recent_goals=2),
            Player("Angel Di Maria", "MID", 3, 9, 600, recent_goals=1),
            Player("Enzo Fernandez", "MID", 2, 13, 1130, recent_goals=1),
            Player("Cristian Romero", "DEF", 1, 12, 1080, recent_goals=0),
            Player("Emiliano Martinez", "GK", 0, 12, 1080, recent_goals=0),
        ],
    ),
    "France": Team(
        name="France", code="FRA", fifa_rank=2,
        recent_matches=[
            _m("2025-09-05", "Italy", 3, 1, comp="Nations League"),
            _m("2025-09-09", "Belgium", 2, 0, comp="Nations League"),
            _m("2025-10-10", "Israel", 4, 0, comp="Nations League"),
            _m("2025-10-14", "Croatia", 2, 2, comp="Nations League"),
            _m("2025-11-15", "Austria", 3, 0, comp="Nations League"),
            _m("2025-11-18", "Italy", 1, 3, comp="Nations League"),
            _m("2026-03-21", "Brazil", 2, 2, comp="Friendly"),
            _m("2026-03-25", "Netherlands", 2, 1, comp="Friendly"),
            _m("2026-05-30", "Portugal", 1, 1, comp="Friendly"),
            _m("2026-06-03", "Canada", 3, 0, comp="Friendly"),
        ],
        squad=[
            Player("Kylian Mbappe", "FWD", 10, 12, 1040, is_penalty_taker=True, recent_goals=5),
            Player("Ousmane Dembele", "FWD", 5, 11, 800, recent_goals=2),
            Player("Marcus Thuram", "FWD", 4, 10, 640, recent_goals=2),
            Player("Antoine Griezmann", "MID", 5, 12, 990, recent_goals=2),
            Player("Aurelien Tchouameni", "MID", 1, 13, 1150, recent_goals=0),
            Player("William Saliba", "DEF", 1, 12, 1080, recent_goals=1),
            Player("Mike Maignan", "GK", 0, 12, 1080, recent_goals=0),
        ],
    ),
    "Japan": Team(
        name="Japan", code="JPN", fifa_rank=18,
        recent_matches=[
            _m("2025-09-05", "China", 5, 0, comp="WC Qualifier"),
            _m("2025-09-09", "Bahrain", 3, 0, comp="WC Qualifier"),
            _m("2025-10-10", "Saudi Arabia", 2, 0, comp="WC Qualifier"),
            _m("2025-10-14", "Australia", 1, 1, comp="WC Qualifier"),
            _m("2025-11-15", "Indonesia", 4, 0, comp="WC Qualifier"),
            _m("2025-11-18", "China", 3, 1, comp="WC Qualifier"),
            _m("2026-03-21", "Bahrain", 2, 0, comp="WC Qualifier"),
            _m("2026-03-25", "Saudi Arabia", 1, 0, comp="WC Qualifier"),
            _m("2026-05-30", "Brazil", 0, 3, comp="Friendly"),
            _m("2026-06-03", "Czech Republic", 1, 0, comp="Friendly"),
        ],
        squad=[
            Player("Kaoru Mitoma", "FWD", 6, 12, 940, recent_goals=3),
            Player("Takefusa Kubo", "FWD", 5, 12, 900, is_penalty_taker=True, recent_goals=2),
            Player("Ayase Ueda", "FWD", 6, 11, 760, recent_goals=2),
            Player("Daichi Kamada", "MID", 3, 11, 820, recent_goals=1),
            Player("Wataru Endo", "MID", 1, 13, 1150, recent_goals=0),
            Player("Ko Itakura", "DEF", 2, 12, 1080, recent_goals=1),
            Player("Zion Suzuki", "GK", 0, 12, 1080, recent_goals=0),
        ],
    ),
}

def _synthesise_player_xg(teams: Dict[str, Team]) -> None:
    """Fill in synthetic xG/xA for the mock squads (offline demo data).

    xG is set slightly off raw goals (finishing variance) and xA scales with
    goals plus a creator bonus for midfielders/forwards - enough for the
    xG/xA-aware code paths to produce different numbers than goals alone.
    """
    for team in teams.values():
        for p in team.squad:
            if p.xg is None:
                p.xg = round(p.goals * 0.88, 2)
            if p.xa is None:
                bonus = 0.6 if p.position in ("MID", "FWD") else 0.1
                p.xa = round(p.goals * 0.45 + bonus, 2)


_synthesise_player_xg(_TEAMS)


# Chronological historical matches AMONG the six known teams (oldest first).
# Powers the Elo model and the backtester. importance: WC/qualifier > friendly.
_HISTORICAL: List[HistoricalMatch] = [
    HistoricalMatch("2022-12-09", "Brazil", "Argentina", 1, 2, True, "World Cup", 1.4),
    HistoricalMatch("2023-03-24", "France", "South Korea", 2, 0, True, "Friendly", 1.0),
    HistoricalMatch("2023-06-17", "Japan", "Czech Republic", 3, 1, True, "Friendly", 1.0),
    HistoricalMatch("2023-09-09", "Argentina", "France", 2, 1, True, "Friendly", 1.0),
    HistoricalMatch("2023-10-13", "Brazil", "Japan", 4, 1, True, "Friendly", 1.0),
    HistoricalMatch("2023-11-18", "South Korea", "Czech Republic", 1, 1, True, "Friendly", 1.0),
    HistoricalMatch("2024-03-22", "France", "Brazil", 1, 1, True, "Friendly", 1.0),
    HistoricalMatch("2024-06-15", "Argentina", "Japan", 2, 0, True, "Friendly", 1.0),
    HistoricalMatch("2024-09-07", "South Korea", "Japan", 0, 2, True, "Qualifier", 1.2),
    HistoricalMatch("2024-10-12", "Czech Republic", "France", 0, 2, True, "Nations League", 1.2),
    HistoricalMatch("2024-11-16", "Brazil", "South Korea", 3, 0, True, "Friendly", 1.0),
    HistoricalMatch("2025-03-21", "Argentina", "Brazil", 1, 1, True, "Qualifier", 1.2),
    HistoricalMatch("2025-06-10", "France", "Japan", 2, 2, True, "Friendly", 1.0),
    HistoricalMatch("2025-09-06", "Japan", "South Korea", 1, 1, True, "Friendly", 1.0),
    HistoricalMatch("2025-10-11", "Czech Republic", "Argentina", 0, 3, True, "Friendly", 1.0),
    HistoricalMatch("2025-11-15", "Brazil", "France", 2, 1, True, "Friendly", 1.0),
]


# Sample upcoming fixtures (dates are after the env "today" of 2026-06-08).
# A real provider would fetch these from a schedule endpoint.
_FIXTURES: List[Fixture] = [
    Fixture("WC26-G-01", "2026-06-12", "Czech Republic", "South Korea", "World Cup 2026 - Group F"),
    Fixture("WC26-G-02", "2026-06-13", "Brazil", "Japan", "World Cup 2026 - Group C"),
    Fixture("WC26-G-03", "2026-06-14", "Argentina", "France", "World Cup 2026 - Group A"),
    Fixture("WC26-G-04", "2026-06-16", "France", "South Korea", "World Cup 2026 - Group A"),
    Fixture("WC26-G-05", "2026-06-17", "Brazil", "Czech Republic", "World Cup 2026 - Group C"),
    Fixture("WC26-K-01", "2026-07-04", "Brazil", "France", "World Cup 2026 - Quarter-final", stage="knockout"),
    Fixture("WC26-K-02", "2026-07-05", "Argentina", "Japan", "World Cup 2026 - Quarter-final", stage="knockout"),
]

# Sample bookmaker odds (decimal) for some fixtures - benchmark signal only.
_ODDS: Dict[str, MatchOdds] = {
    "WC26-G-02": MatchOdds(2.10, 3.30, 3.60),   # Brazil vs Japan
    "WC26-K-01": MatchOdds(2.45, 3.20, 3.00),   # Brazil vs France
    "WC26-G-03": MatchOdds(2.70, 3.10, 2.80),   # Argentina vs France
}


# Optional head-to-head records (team_a POV). Missing pairs -> no H2H data.
_H2H: Dict[frozenset, List[MatchResult]] = {
    frozenset({"Czech Republic", "South Korea"}): [
        _m("2018-06-18", "South Korea", 2, 1, comp="Friendly"),
        _m("2014-09-08", "South Korea", 1, 2, comp="Friendly"),
    ],
}


class MockDataProvider(DataProvider):
    """Serves the hard-coded sample data above."""

    def list_teams(self) -> List[str]:
        return sorted(_TEAMS.keys())

    def upcoming_fixtures(self) -> List[Fixture]:
        return list(_FIXTURES)

    def historical_matches(self) -> List[HistoricalMatch]:
        return list(_HISTORICAL)

    def is_live(self) -> bool:
        return False        # sample data, not live

    def lineup_confirmed(self, fixture_id):
        # Confirmed lineups are only published ~1h before kickoff; the mock has
        # none, so report False to exercise the data-quality warning path.
        return False

    def get_odds(self, fixture_id):
        return _ODDS.get(fixture_id)

    def get_team(self, name: str) -> Team:
        if name not in _TEAMS:
            raise KeyError(f"Unknown team: {name!r}")
        return _TEAMS[name]

    def head_to_head(self, team_a: str, team_b: str) -> List[MatchResult]:
        records = _H2H.get(frozenset({team_a, team_b}), [])
        # Re-orient to team_a's point of view.
        oriented: List[MatchResult] = []
        for r in records:
            if r.opponent == team_b:
                oriented.append(r)
            else:  # stored from the other side - flip the scoreline
                oriented.append(
                    MatchResult(r.date, team_b, r.goals_against, r.goals_for,
                                r.venue, r.competition)
                )
        return oriented
