"""Domain models and the abstract data-provider interface.

The prediction engine depends ONLY on this interface, never on a concrete
data source. To plug in real data later (API-Football, FBref, StatsBomb,
Opta, ...) you implement `DataProvider` and hand it to `MatchPredictor`.
Nothing else in the codebase has to change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional


# --------------------------------------------------------------------------
# Domain models
# --------------------------------------------------------------------------
@dataclass
class MatchResult:
    """A single completed match from one team's point of view."""

    date: str            # ISO date "YYYY-MM-DD" (most recent = most relevant)
    opponent: str
    goals_for: int
    goals_against: int
    venue: str = "neutral"        # "home" | "away" | "neutral"
    competition: str = "Friendly"  # used later for opponent-strength weighting
    # Optional expected goals (xG). Less noisy than actual goals; the strength
    # model blends them in when present. None => fall back to goals only.
    xg_for: Optional[float] = None
    xg_against: Optional[float] = None

    @property
    def points(self) -> int:
        """Points earned (3 win / 1 draw / 0 loss) - used for form scoring."""
        if self.goals_for > self.goals_against:
            return 3
        if self.goals_for == self.goals_against:
            return 1
        return 0


@dataclass
class Player:
    """A squad player with the stats needed for goal-scorer modelling."""

    name: str
    position: str          # "GK" | "DEF" | "MID" | "FWD"
    goals: int             # goals in the sample window
    matches: int           # appearances in the sample window
    minutes: int           # minutes played in the sample window
    is_penalty_taker: bool = False
    recent_goals: int = 0  # goals in last ~5 matches (short-term form)
    # Optional expected goals / expected assists in the sample window. xG is a
    # less noisy scoring-rate signal; xA captures chance creation.
    xg: Optional[float] = None
    xa: Optional[float] = None
    # Availability for the specific upcoming match (injuries/suspensions/lineup).
    available: bool = True
    status: str = "available"   # "available" | "injured" | "suspended" | "doubtful"
    # Optional precomputed scoring weight for results-only feeds (no minutes):
    # a recency-weighted goal tally used directly as the player's relative
    # scoring share. When None, the model uses the xG/goals-per-90 rate path.
    scoring_weight: Optional[float] = None

    @property
    def goals_per_90(self) -> float:
        if self.minutes <= 0:
            return 0.0
        return self.goals / (self.minutes / 90.0)

    @property
    def xg_per_90(self) -> Optional[float]:
        if self.minutes <= 0 or self.xg is None:
            return None
        return self.xg / (self.minutes / 90.0)

    @property
    def xa_per_90(self) -> Optional[float]:
        if self.minutes <= 0 or self.xa is None:
            return None
        return self.xa / (self.minutes / 90.0)

    def scoring_rate_90(self, xg_blend: float = 0.5) -> float:
        """Per-90 scoring rate, blending goals with xG when xG is available.

        xG is less noisy than raw goals, so blending toward it stabilises the
        estimate for players with small samples or fluke finishing runs.
        """
        g90 = self.goals_per_90
        x90 = self.xg_per_90
        if x90 is None:
            return g90
        return (1 - xg_blend) * g90 + xg_blend * x90


@dataclass
class Team:
    """Everything the model needs about one national team."""

    name: str
    code: str                                   # e.g. "CZE"
    fifa_rank: int = 50
    recent_matches: List[MatchResult] = field(default_factory=list)
    squad: List[Player] = field(default_factory=list)


@dataclass
class Fixture:
    """An upcoming, not-yet-played match the bot can suggest."""

    fixture_id: str            # stable id, used to key stored predictions
    date: str                  # ISO date "YYYY-MM-DD"
    team_a: str
    team_b: str
    competition: str = "World Cup 2026"
    host: Optional[str] = None  # team_a/team_b name if one plays at home
    stage: str = "group"        # "group" | "knockout"

    @property
    def is_knockout(self) -> bool:
        return self.stage == "knockout"

    def label(self) -> str:
        venue = ""
        if self.host:
            venue = f"  [{self.host} home]"
        tag = "  (KNOCKOUT)" if self.is_knockout else ""
        return f"{self.date}  {self.team_a} vs {self.team_b}  ({self.competition}){venue}{tag}"


@dataclass
class MatchOdds:
    """Bookmaker decimal odds for a match (benchmark/calibration only)."""

    home: float
    draw: float
    away: float
    bookmaker: str = "consensus"


@dataclass
class FinalResult:
    """The actual outcome of a completed match, for the learning loop."""

    goals_a: int          # goals for team_a (home side of the stored fixture)
    goals_b: int
    scorers: List[str]    # names of players who scored (own goals excluded)
    status: str = "FT"    # raw status code from the source


@dataclass
class HistoricalMatch:
    """A completed match between two known teams, for Elo + backtesting.

    Ordered chronologically by the provider (oldest first) so Elo can be
    trained and backtests can walk forward in time.
    """

    date: str
    home: str
    away: str
    goals_home: int
    goals_away: int
    neutral: bool = True
    competition: str = "Friendly"
    importance: float = 1.0    # Elo K multiplier (e.g. WC > friendly)


# --------------------------------------------------------------------------
# Provider interface
# --------------------------------------------------------------------------
class DataProvider(ABC):
    """Abstract source of football data.

    A real implementation would wrap HTTP calls to a stats API and map the
    JSON responses onto the domain models above (ideally behind a cache).
    """

    @abstractmethod
    def list_teams(self) -> List[str]:
        """Return the names of every team this provider knows about."""

    @abstractmethod
    def get_team(self, name: str) -> Team:
        """Return a fully-populated `Team`. Raise `KeyError` if unknown."""

    def head_to_head(self, team_a: str, team_b: str) -> List[MatchResult]:
        """Direct meetings between the two teams (from team_a's POV).

        Optional: providers without H2H data can rely on the default
        (empty list); the engine treats H2H as a minor adjustment only.
        """
        return []

    def upcoming_fixtures(self) -> List["Fixture"]:
        """Scheduled, not-yet-played matches to suggest to the user.

        A real provider would call e.g. GET /fixtures?status=NS (not started).
        Default is empty so providers without a schedule still work.
        """
        return []

    # -- optional capabilities (backwards-compatible additions) -----------
    # These have safe defaults so existing providers keep working unchanged.
    def get_result(self, fixture_id: str,
                   team_a: Optional[str] = None,
                   team_b: Optional[str] = None) -> "FinalResult":
        """Fetch the actual final score + scorers of a completed match.

        Default providers can't do this (e.g. the mock). Raise so callers
        fall back to manual entry.
        """
        raise NotImplementedError(
            "This provider cannot fetch live results; enter the score manually."
        )

    def population_baseline(self) -> Optional[float]:
        """Optional precomputed league-average goals/team/match.

        Lets a remote provider supply the model's "1.0 reference" directly
        instead of forcing the engine to fetch every team (which would hammer
        a rate-limited API). Return None to let the engine compute it.
        """
        return None

    def historical_matches(self) -> List["HistoricalMatch"]:
        """Chronological completed matches among known teams.

        Powers the Elo model and the backtester. Default empty (the Elo model
        then bootstraps provisional ratings from team strength).
        """
        return []

    def is_live(self) -> bool:
        """True if this provider serves live data (False for mock/sample)."""
        return False

    def lineup_confirmed(self, fixture_id: Optional[str]) -> Optional[bool]:
        """Whether a confirmed starting lineup is available for the fixture.

        Returns None when unknown (the default), True/False when the provider
        can tell. Drives the "No confirmed lineup yet" data-quality warning.
        """
        return None

    def get_odds(self, fixture_id: Optional[str]) -> Optional["MatchOdds"]:
        """Bookmaker odds for a fixture, if the provider has them.

        Used ONLY as a benchmark/calibration signal, never for betting advice.
        """
        return None

    # -- convenience -------------------------------------------------------
    def resolve(self, name: str) -> Optional[str]:
        """Case-insensitive / fuzzy-ish name resolution to a canonical name."""
        wanted = name.strip().lower()
        for canonical in self.list_teams():
            if canonical.lower() == wanted:
                return canonical
        # loose contains-match fallback ("korea" -> "South Korea")
        for canonical in self.list_teams():
            if wanted in canonical.lower() or canonical.lower() in wanted:
                return canonical
        return None
