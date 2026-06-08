"""World Cup knockout-stage projection.

A group game ends after 90 minutes - a draw is a valid final result. A
knockout game cannot end drawn: a 90-minute draw goes to extra time, and if
still level, to a penalty shootout. So for knockout matches the 90-minute
W/D/L is not the answer the user wants - "who advances?" is. This module
turns the 90-minute distribution into:

  * extra-time probability      = P(draw after 90)
  * penalty-shootout probability = P(draw after 90) x P(not settled in ET)
  * P(each team advances)
  * the team most likely to advance

Modelling choices (tunable, grounded in observed knockout football):
  * Extra time is lower-scoring and more random than 90 minutes, so the
    stronger side's edge is COMPRESSED there, not amplified.
  * Penalty shootouts are close to a coin flip - only a small tilt to the
    nominally stronger team.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

# Of matches still level after 90, the share decided during extra time
# (the rest go to penalties). Roughly half, historically.
SETTLED_IN_ET = 0.46
ET_EDGE_RETENTION = 0.70    # how much of the 90-min edge carries into ET
SHOOTOUT_EDGE_RETENTION = 0.15   # shootouts are nearly a coin flip


@dataclass
class KnockoutProjection:
    team_a: str
    team_b: str
    extra_time_prob: float        # P(match goes to extra time)
    shootout_prob: float          # P(match goes to penalties)
    prob_a_advance: float
    prob_b_advance: float

    @property
    def team_to_advance(self) -> str:
        return self.team_a if self.prob_a_advance >= self.prob_b_advance else self.team_b

    @property
    def advance_prob(self) -> float:
        return max(self.prob_a_advance, self.prob_b_advance)


def knockout_projection(team_a: str, team_b: str,
                        p_home: float, p_draw: float, p_away: float) -> KnockoutProjection:
    """Project advancement from the 90-minute W/D/L distribution."""
    # Strength share among decisive outcomes (who wins if there must be a winner).
    decisive = p_home + p_away
    s = p_home / decisive if decisive > 0 else 0.5

    extra_time_prob = p_draw
    et_decided = p_draw * SETTLED_IN_ET
    shootout_prob = p_draw * (1.0 - SETTLED_IN_ET)

    # Compressed edge in ET; near-coin-flip in shootouts.
    et_share_a = 0.5 + (s - 0.5) * ET_EDGE_RETENTION
    so_share_a = 0.5 + (s - 0.5) * SHOOTOUT_EDGE_RETENTION

    prob_a = p_home + et_decided * et_share_a + shootout_prob * so_share_a
    prob_a = min(1.0, max(0.0, prob_a))
    return KnockoutProjection(
        team_a=team_a, team_b=team_b,
        extra_time_prob=extra_time_prob,
        shootout_prob=shootout_prob,
        prob_a_advance=prob_a,
        prob_b_advance=1.0 - prob_a,
    )
