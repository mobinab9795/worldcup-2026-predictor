"""Data access layer.

`provider.py` defines the abstract interface + domain models. Any concrete
data source (mock, API-Football, FBref scrape, ...) implements `DataProvider`.
"""

from .provider import (DataProvider, Team, Player, MatchResult, Fixture,
                       FinalResult, HistoricalMatch, MatchOdds)
from .mock_provider import MockDataProvider

# APIFootballProvider is imported lazily by config.build_provider so the
# offline/mock path stays dependency-light. Import it directly from
# worldcup_predictor.data.api_football_provider when you need it.

__all__ = [
    "DataProvider",
    "Team",
    "Player",
    "MatchResult",
    "Fixture",
    "FinalResult",
    "HistoricalMatch",
    "MatchOdds",
    "MockDataProvider",
]
