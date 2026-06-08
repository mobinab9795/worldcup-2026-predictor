"""Football-specific Elo rating system (requirements 3 & 4).

This is the World-Football-Elo style rating: a zero-sum update after every
match, scaled by a **margin-of-victory** multiplier and an optional home
advantage. Because each update depends on the *opponent's* rating, the
resulting ratings are inherently **opponent-strength adjusted** - beating a
1900-rated side moves you more than beating an 1100-rated side.

Ratings feed the ensemble as an independent W/D/L estimate (see probs.py for
the rating-difference -> probability mapping). The model is also used to
supply an opponent-strength lookup for the Poisson strength estimator.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

from .probs import expected_to_wdl, WDL

INITIAL_RATING = 1500.0
HOME_ELO = 65.0          # rating points added to the home side
K_BASE = 20.0            # base update step (per match). Tuned: a lower K (more
                         # stable ratings over a deep history) beat 32 on a
                         # ~5,000-match walk-forward backtest (log-loss).


def _mov_multiplier(goal_diff: int) -> float:
    """Margin-of-victory multiplier (dampens runaway thrashings)."""
    g = abs(goal_diff)
    if g <= 1:
        return 1.0
    if g == 2:
        return 1.5
    return (11.0 + g) / 8.0


def _expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


class EloModel:
    """Maintains per-team Elo ratings and predicts match outcomes."""

    def __init__(self, k: float = K_BASE, home_elo: float = HOME_ELO):
        self.k = k
        self.home_elo = home_elo
        self.ratings: Dict[str, float] = {}
        self._games: Dict[str, int] = {}

    def rating(self, team: str) -> float:
        return self.ratings.get(team, INITIAL_RATING)

    def has_rating(self, team: str) -> bool:
        return self._games.get(team, 0) > 0

    def seed(self, team: str, rating: float) -> None:
        """Seed a provisional rating for a team with no match history."""
        if not self.has_rating(team):
            self.ratings[team] = rating

    def update(self, home: str, away: str, goals_home: int, goals_away: int,
               neutral: bool = True, importance: float = 1.0) -> None:
        ra = self.rating(home)
        rb = self.rating(away)
        home_adv = 0.0 if neutral else self.home_elo
        exp_home = _expected(ra + home_adv, rb)

        if goals_home > goals_away:
            score_home = 1.0
        elif goals_home == goals_away:
            score_home = 0.5
        else:
            score_home = 0.0

        k = self.k * importance * _mov_multiplier(goals_home - goals_away)
        delta = k * (score_home - exp_home)
        self.ratings[home] = ra + delta
        self.ratings[away] = rb - delta
        self._games[home] = self._games.get(home, 0) + 1
        self._games[away] = self._games.get(away, 0) + 1

    def fit(self, matches: Iterable) -> "EloModel":
        """Train on a chronological iterable of HistoricalMatch objects."""
        for m in matches:
            self.update(m.home, m.away, m.goals_home, m.goals_away,
                        neutral=getattr(m, "neutral", True),
                        importance=getattr(m, "importance", 1.0))
        return self

    def outcome_probs(self, home: str, away: str,
                      neutral: bool = True) -> WDL:
        """Return (home_win, draw, away_win) for this matchup."""
        ra = self.rating(home)
        rb = self.rating(away)
        home_adv = 0.0 if neutral else self.home_elo
        return self.probs_from_ratings(ra + home_adv, rb)

    def probs_from_ratings(self, rating_a: float, rating_b: float) -> WDL:
        """W/D/L from explicit ratings (lets the caller supply provisional
        ratings + bake the home bonus in, without mutating the model)."""
        dr = rating_a - rating_b
        return expected_to_wdl(_expected(rating_a, rating_b), dr)

    def strength_lookup(self, mean_rating: float = INITIAL_RATING) -> Dict[str, float]:
        """Rating-relative strength per rated team (1.0 == average), for
        opponent-strength adjustment of the Poisson model."""
        out: Dict[str, float] = {}
        for team, r in self.ratings.items():
            # ~0.5..1.5 over a +-400 rating spread.
            out[team] = max(0.4, min(1.6, 1.0 + (r - mean_rating) / 800.0))
        return out
