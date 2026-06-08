"""Score a prediction against the actual result.

A "prediction snapshot" is the plain dict produced by
`MatchForecast.to_snapshot()` and stored at prediction time. Given the
final score (and optionally the list of actual scorers) we compute the
standard set of forecasting-error metrics:

  * outcome hit       - did the conservative / alternative pick land?
  * exact-score hit   - did the headline scoreline land?
  * Brier score       - squared error of the 3-way probability vector
  * log loss          - -log(prob assigned to the actual outcome)
  * goal MAE          - mean absolute error of expected vs actual goals
  * scorer hit        - did the predicted scorer actually score?

Lower Brier / log-loss / goal-MAE = better-calibrated predictions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional


def _region(goals_a: int, goals_b: int) -> str:
    if goals_a > goals_b:
        return "home"
    if goals_a == goals_b:
        return "draw"
    return "away"


@dataclass
class MatchEvaluation:
    fixture_id: str
    team_a: str
    team_b: str
    actual_score: List[int]
    actual_region: str
    conservative_outcome_correct: bool
    alternative_outcome_correct: bool
    either_outcome_correct: bool
    conservative_score_correct: bool
    brier: float
    log_loss: float
    goal_mae: float
    scorer_correct: Optional[bool]   # None if scorers weren't supplied

    def to_dict(self) -> Dict:
        return asdict(self)


def evaluate_prediction(snapshot: Dict, goals_a: int, goals_b: int,
                        scorers: Optional[List[str]] = None) -> MatchEvaluation:
    """Compare a stored prediction snapshot with the real result."""
    actual_region = _region(goals_a, goals_b)

    probs = {
        "home": snapshot["prob_home"],
        "draw": snapshot["prob_draw"],
        "away": snapshot["prob_away"],
    }

    # One-hot actual outcome -> Brier + log-loss over the 3-way vector.
    brier = sum((probs[r] - (1.0 if r == actual_region else 0.0)) ** 2
                for r in ("home", "draw", "away"))
    p_actual = max(probs[actual_region], 1e-12)
    log_loss = -math.log(p_actual)

    cons_correct = snapshot["conservative"]["region"] == actual_region
    alt_correct = snapshot["alternative"]["region"] == actual_region
    cons_score_correct = (list(snapshot["conservative"]["score"]) == [goals_a, goals_b])

    goal_mae = (abs(snapshot["lambda_a"] - goals_a)
                + abs(snapshot["lambda_b"] - goals_b)) / 2.0

    scorer_correct: Optional[bool] = None
    if scorers is not None:
        predicted = snapshot.get("top_scorer", "")
        norm = {s.strip().lower() for s in scorers}
        scorer_correct = predicted.strip().lower() in norm

    return MatchEvaluation(
        fixture_id=snapshot.get("fixture_id", ""),
        team_a=snapshot["team_a"],
        team_b=snapshot["team_b"],
        actual_score=[goals_a, goals_b],
        actual_region=actual_region,
        conservative_outcome_correct=cons_correct,
        alternative_outcome_correct=alt_correct,
        either_outcome_correct=cons_correct or alt_correct,
        conservative_score_correct=cons_score_correct,
        brier=brier,
        log_loss=log_loss,
        goal_mae=goal_mae,
        scorer_correct=scorer_correct,
    )
