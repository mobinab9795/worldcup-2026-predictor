"""Walk-forward backtest for goal-scorer predictions.

For each historical match that has goal-scorer records, we build each team's
scorer profile from goals scored STRICTLY BEFORE that match, rank the likely
scorers, then check whether the players who actually scored were in our
top-1 / top-3. We compare the recency-weighted model against a naive
"career-totals" baseline (most prolific all-time scorer) to show that recency
weighting adds value.

Requires a provider exposing `matches_with_scorers`, `build_squad(team,
before_date)` and `actual_scorers` (the CSV provider does).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from ..data.provider import Team
from ..model.scorer import rank_scorers


@dataclass
class ScorerBacktestReport:
    n_matches: int            # matches evaluated (>=1 goal, prior data present)
    top1_hit_rate: float      # predicted #1 scorer actually scored
    top3_hit_rate: float      # an actual scorer was in our top 3
    baseline_top1: float      # same, ranking by career totals (no recency)
    baseline_top3: float
    skipped: int


def _names_by_goals(squad: List) -> List[str]:
    return [p.name for p in sorted(squad, key=lambda p: p.goals, reverse=True)]


def backtest_scorers(provider, limit: int = 400) -> ScorerBacktestReport:
    if not getattr(provider, "has_scorer_data", False):
        return ScorerBacktestReport(0, 0.0, 0.0, 0.0, 0.0, 0)

    matches = provider.matches_with_scorers(limit=limit)
    n = top1 = top3 = base1 = base3 = skipped = 0

    for m in matches:
        date, home, away = m["date"], m["home"], m["away"]
        actual = provider.actual_scorers(date, home, away)
        actual_names = set().union(*actual.values()) if actual else set()
        if not actual_names:
            skipped += 1               # 0-0 / no recorded scorer
            continue

        squad_home = provider.build_squad(home, before_date=date)
        squad_away = provider.build_squad(away, before_date=date)
        if not squad_home and not squad_away:
            skipped += 1               # no prior scoring history for either side
            continue

        # Model ranking (recency-weighted). lambda is arbitrary - ranking is
        # invariant to it, so 1.4 for both sides is fine.
        ranked = (rank_scorers(Team(home, "", recent_matches=[], squad=squad_home), 1.4)
                  + rank_scorers(Team(away, "", recent_matches=[], squad=squad_away), 1.4))
        ranked.sort(key=lambda r: r.prob_to_score, reverse=True)
        if not ranked:
            skipped += 1
            continue
        model_names = [r.player for r in ranked]

        # Baseline ranking (career totals, no recency).
        base_names = _names_by_goals(squad_home) + _names_by_goals(squad_away)
        # Re-sort the combined baseline by raw goals across both squads.
        base_names = [p.name for p in sorted(
            squad_home + squad_away, key=lambda p: p.goals, reverse=True)]

        n += 1
        top1 += 1 if model_names[0] in actual_names else 0
        top3 += 1 if any(nm in actual_names for nm in model_names[:3]) else 0
        base1 += 1 if base_names and base_names[0] in actual_names else 0
        base3 += 1 if any(nm in actual_names for nm in base_names[:3]) else 0

    if n == 0:
        return ScorerBacktestReport(0, 0.0, 0.0, 0.0, 0.0, skipped)
    return ScorerBacktestReport(
        n_matches=n,
        top1_hit_rate=top1 / n, top3_hit_rate=top3 / n,
        baseline_top1=base1 / n, baseline_top3=base3 / n,
        skipped=skipped)
