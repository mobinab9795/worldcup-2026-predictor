"""Most-likely goal-scorer model.

We distribute a team's expected goals (lambda) across its players according
to each player's share of the team's attacking output, then model each
player's goals as Poisson(player_lambda).  The probability a given player
scores *at least one* goal is:

    P(scores >= 1) = 1 - exp(-player_lambda)

A player's share is driven by an xG-blended scoring rate per 90 (less noisy
than raw goals, and resistant to fluke finishing), nudged by short-term form
and chance creation (xA), and given a modest bump for the designated penalty
taker (set-piece goal source).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

from ..data.provider import Team


PENALTY_TAKER_BUMP = 1.15   # designated PK taker gets a small share boost
FORM_BUMP_MAX = 0.25        # up to +25% share for a player in hot form
XA_BUMP_MAX = 0.10          # up to +10% share for a high chance-creator (xA)


@dataclass
class ScorerProb:
    player: str
    team: str
    position: str
    prob_to_score: float    # P(scores >= 1) in this match
    expected_goals: float   # this player's lambda
    is_penalty_taker: bool
    xa_per_90: Optional[float] = None   # chance-creation rate, if known
    historical_goals: Optional[int] = None   # career goals (results-only feeds)

    @property
    def percent(self) -> float:
        return 100.0 * self.prob_to_score


def _player_weight(p) -> float:
    """Relative attacking weight for a single player.

    Source priority (keeps both data shapes working through one model):
      1. `scoring_weight` - a recency-weighted goal tally from a results-only
         feed (no minutes available, e.g. the historical CSV).
      2. xG-blended goals-per-90 rate - for player-stats APIs with minutes.
    Both are then lifted by recent form, chance creation (xA) and penalty duty.
    """
    if p.scoring_weight is not None:
        base = float(p.scoring_weight)
    else:
        base = p.scoring_rate_90()
    if base <= 0:
        return 0.0
    form_factor = 1.0 + min(FORM_BUMP_MAX, 0.08 * p.recent_goals)
    weight = base * form_factor
    xa90 = p.xa_per_90
    if xa90:
        weight *= 1.0 + min(XA_BUMP_MAX, 0.12 * xa90)
    if p.is_penalty_taker:
        weight *= PENALTY_TAKER_BUMP
    return weight


def scorer_confidence(board: List["ScorerProb"], total_records: int) -> str:
    """Confidence in the scorer prediction: data volume + how clearly the
    favourite stands out from the field."""
    if not board or total_records < 8:
        return "Low"
    top = board[0].prob_to_score
    second = board[1].prob_to_score if len(board) > 1 else 0.0
    margin = top - second
    if total_records >= 40 and top >= 0.22 and margin >= 0.04:
        return "High"
    if total_records >= 15 and top >= 0.15:
        return "Medium"
    return "Low"


def rank_scorers(team: Team, team_lambda: float) -> List[ScorerProb]:
    """Return players ranked by probability of scoring, highest first.

    Players flagged unavailable (injured/suspended/not in the lineup) are
    excluded entirely - a key striker being out should not be predicted to
    score, the single biggest match-day swing.
    """
    available = [p for p in team.squad if getattr(p, "available", True)]
    weights = [(p, _player_weight(p)) for p in available]
    total_w = sum(w for _, w in weights)

    results: List[ScorerProb] = []
    for p, w in weights:
        if total_w > 0 and w > 0:
            share = w / total_w
        else:
            share = 0.0
        # Only a fraction of a team's goals come from "the squad list" cleanly;
        # using the full lambda * share keeps shares interpretable as
        # "expected goals contributed by this player".
        player_lambda = team_lambda * share
        prob = 1.0 - math.exp(-player_lambda)
        results.append(ScorerProb(
            player=p.name,
            team=team.name,
            position=p.position,
            prob_to_score=prob,
            expected_goals=player_lambda,
            is_penalty_taker=p.is_penalty_taker,
            xa_per_90=p.xa_per_90,
            historical_goals=p.goals,
        ))

    results.sort(key=lambda r: r.prob_to_score, reverse=True)
    return results
