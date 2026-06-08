"""Exception hierarchy for data providers.

`TeamNotFoundError` deliberately also subclasses `KeyError` so existing
callers that already catch `KeyError` for unknown teams keep working
unchanged when they switch to the API provider.
"""

from __future__ import annotations


class ProviderError(Exception):
    """Base class for all data-provider problems."""


class APIError(ProviderError):
    """Generic API failure (bad status, malformed body, etc.)."""


class NetworkError(APIError):
    """Could not reach the API (DNS, connection, timeout)."""


class RateLimitError(APIError):
    """The API rejected us for exceeding the rate / quota limit."""


class TeamNotFoundError(APIError, KeyError):
    """The requested team could not be resolved on the API."""


class PlayerDataUnavailable(APIError):
    """No usable player/squad data for a team (squad-based features degrade)."""


class MatchNotFinishedError(APIError):
    """Asked for the result of a match that isn't finished.

    Covers not-started, in-progress, postponed, cancelled and abandoned.
    """

    def __init__(self, status: str):
        super().__init__(f"Match is not finished (status: {status}).")
        self.status = status
