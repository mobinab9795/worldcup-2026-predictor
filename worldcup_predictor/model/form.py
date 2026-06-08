"""Form-based model (third ensemble component).

A deliberately *different* signal from the other two: pure recent momentum.
It ignores long-run quality and opponent ratings, looking only at how a team
has performed in its last handful of matches (points per game + goal
difference, recency-weighted). Because it is decorrelated from Dixon-Coles
(goal rates over a longer window) and Elo (opponent-adjusted quality), it
adds genuine diversity to the ensemble rather than echoing them.
"""

from __future__ import annotations

from typing import List

from ..data.provider import Team, MatchResult
from .probs import expected_to_wdl, logistic_expected, WDL

FORM_WINDOW = 6
DECAY = 0.80
FORM_LOGISTIC_SCALE = 2.2     # form-index gap that maps to ~0.8 expected share
SEPARATION_POINTS = 130.0     # convert a form gap into rating-like points
HOME_FORM_BONUS = 0.20        # added to the host's form index


def form_index(team: Team, decay: float = DECAY, window: int = FORM_WINDOW) -> float:
    """Recency-weighted blend of points-per-game and goal difference.

    Higher = hotter. Roughly in [-1.5, +4.5].
    """
    matches: List[MatchResult] = team.recent_matches[-window:]
    if not matches:
        return 1.0
    n = len(matches)
    w_sum = ppg = gd = 0.0
    for idx, m in enumerate(matches):
        w = decay ** ((n - 1) - idx)
        ppg += w * m.points
        gd += w * (m.goals_for - m.goals_against)
        w_sum += w
    ppg /= w_sum
    gd /= w_sum
    return ppg + 0.5 * gd


def outcome_probs(team_a: Team, team_b: Team, host: str = None,
                  decay: float = DECAY, logistic_scale: float = FORM_LOGISTIC_SCALE,
                  separation_points: float = SEPARATION_POINTS,
                  draw_base: float = None, draw_scale: float = None) -> WDL:
    """Return (a_win, draw, b_win) from recent form alone."""
    fa = form_index(team_a, decay)
    fb = form_index(team_b, decay)
    if host == team_a.name:
        fa += HOME_FORM_BONUS
    elif host == team_b.name:
        fb += HOME_FORM_BONUS
    diff = fa - fb
    expected_share = logistic_expected(diff, logistic_scale)
    separation = diff * separation_points
    kw = {}
    if draw_base is not None:
        kw["draw_base"] = draw_base
    if draw_scale is not None:
        kw["draw_scale"] = draw_scale
    return expected_to_wdl(expected_share, separation, **kw)
