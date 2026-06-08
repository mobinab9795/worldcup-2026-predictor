"""Dixon-Coles bivariate Poisson scoreline model.

Given each team's expected goals (lambda_a, lambda_b) we build the full
score matrix P(i,j) = P(A scores i) * P(B scores j), then apply the
Dixon-Coles low-score correction `tau` to fix Poisson's well-known
under-prediction of 0-0/1-0/0-1/1-1 results (and therefore of draws).

From the (normalised) matrix we read off:
  * P(home win), P(draw), P(away win)  -> outcome probabilities
  * argmax(i,j)                         -> most likely exact score
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple


MAX_GOALS = 8        # matrix covers 0..MAX_GOALS goals per side (>99.9% mass)
RHO = -0.05          # Dixon-Coles dependency parameter (negative; typical)


def _poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * lam ** k / math.factorial(k)


def _dc_tau(i: int, j: int, lam_a: float, lam_b: float, rho: float) -> float:
    """Dixon-Coles correction factor for the four lowest scorelines."""
    if i == 0 and j == 0:
        return 1.0 - lam_a * lam_b * rho
    if i == 0 and j == 1:
        return 1.0 + lam_a * rho
    if i == 1 and j == 0:
        return 1.0 + lam_b * rho
    if i == 1 and j == 1:
        return 1.0 - rho
    return 1.0


@dataclass
class ScorePrediction:
    """Full probabilistic output of the scoreline model."""

    lambda_a: float
    lambda_b: float
    prob_home_win: float
    prob_draw: float
    prob_away_win: float
    most_likely_score: Tuple[int, int]
    most_likely_score_prob: float
    top_scorelines: List[Tuple[Tuple[int, int], float]]  # sorted desc
    matrix: List[List[float]]

    def outcome_prob(self, region: str) -> float:
        return {"home": self.prob_home_win,
                "draw": self.prob_draw,
                "away": self.prob_away_win}[region]

    def ranked_outcomes(self) -> List[Tuple[str, float]]:
        """Outcome regions sorted most -> least likely."""
        return sorted(
            [("home", self.prob_home_win),
             ("draw", self.prob_draw),
             ("away", self.prob_away_win)],
            key=lambda kv: kv[1], reverse=True,
        )

    def top_scores_in(self, region: str, n: int = 2) -> List[Tuple[Tuple[int, int], float]]:
        """The n most probable exact scorelines consistent with an outcome
        region, highest first. Used for the primary/alternative scorelines."""
        cells = []
        for i, row in enumerate(self.matrix):
            for j, p in enumerate(row):
                in_region = ((region == "home" and i > j)
                             or (region == "draw" and i == j)
                             or (region == "away" and i < j))
                if in_region:
                    cells.append(((i, j), p))
        cells.sort(key=lambda kv: kv[1], reverse=True)
        return cells[:n]

    def most_likely_score_in(self, region: str) -> Tuple[Tuple[int, int], float]:
        """Most probable exact scoreline consistent with an outcome region.

        Keeps a scenario's headline score consistent with its headline
        outcome (e.g. an "away win" scenario won't quote a home-win score).
        """
        best_score = None
        best_p = -1.0
        for i, row in enumerate(self.matrix):
            for j, p in enumerate(row):
                in_region = (
                    (region == "home" and i > j)
                    or (region == "draw" and i == j)
                    or (region == "away" and i < j)
                )
                if in_region and p > best_p:
                    best_p = p
                    best_score = (i, j)
        return best_score, best_p


def predict_scoreline(lambda_a: float, lambda_b: float,
                      rho: float = RHO, max_goals: int = MAX_GOALS) -> ScorePrediction:
    """Build the score matrix and reduce it to outcome probabilities."""
    matrix = [[0.0] * (max_goals + 1) for _ in range(max_goals + 1)]
    total = 0.0
    for i in range(max_goals + 1):
        pa = _poisson_pmf(i, lambda_a)
        for j in range(max_goals + 1):
            pb = _poisson_pmf(j, lambda_b)
            p = pa * pb * _dc_tau(i, j, lambda_a, lambda_b, rho)
            p = max(p, 0.0)  # tau can go slightly negative for extreme lambdas
            matrix[i][j] = p
            total += p

    # Normalise so probabilities sum to 1 (covers the truncation + tau drift).
    if total > 0:
        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                matrix[i][j] /= total

    home = draw = away = 0.0
    best_score = (0, 0)
    best_p = -1.0
    flat: List[Tuple[Tuple[int, int], float]] = []
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = matrix[i][j]
            flat.append(((i, j), p))
            if i > j:
                home += p
            elif i == j:
                draw += p
            else:
                away += p
            if p > best_p:
                best_p = p
                best_score = (i, j)

    flat.sort(key=lambda kv: kv[1], reverse=True)

    return ScorePrediction(
        lambda_a=lambda_a,
        lambda_b=lambda_b,
        prob_home_win=home,
        prob_draw=draw,
        prob_away_win=away,
        most_likely_score=best_score,
        most_likely_score_prob=best_p,
        top_scorelines=flat[:5],
        matrix=matrix,
    )
