"""Attack / defence strength estimation with recency weighting.

The core idea (standard in football analytics):

    expected_goals(team)  ~  baseline x attack(team) x defence(opponent)

where `baseline` is the average goals a team scores in this population, and
attack/defence are dimensionless multipliers around 1.0 (1.0 == average).

We estimate attack/defence from recent results, weighting recent matches
more heavily via exponential decay, and we blend long-run output with
short-run form so a hot/cold streak shifts the estimate without dominating.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from ..data.provider import Team, MatchResult


# Tunable hyper-parameters (sane defaults; expose for future calibration).
DECAY = 0.95          # weight multiplier per step back in time. Tuned up from
                      # 0.85: international form is noisy, so a longer memory
                      # (more stable goal-rate estimates) lowered backtest log-loss.
FORM_BLEND = 0.30     # how much short-term form pulls the long-run estimate
FORM_WINDOW = 5       # matches counted as "recent form"
MIN_MULT = 0.35       # clamp so a single thrashing can't zero out a team
MAX_MULT = 2.75

# Empirical-Bayes shrinkage of attack/defence toward the population mean (1.0).
# A small sample of lopsided games (e.g. beating minnows) produces over-
# extreme ratings - a team looks like it both scores a ton AND concedes
# almost nothing, which collapses expected goals when two such teams meet.
# Shrinking toward 1.0, with strength proportional to sample size, regresses
# those estimates back to realism. With lots of matches the raw value wins.
SHRINK_K = 8          # pseudo-matches; higher = more shrinkage toward average

# How much to lean on xG vs actual goals when xG is available. xG is a less
# noisy scoring signal, so blending toward it stabilises the rating.
XG_BLEND = 0.5

# The model's "1.0 reference" is the average goals a team scores per match
# across the whole population. The long-run international-football average is
# ~1.4. A small or skewed team sample (e.g. mostly elite sides) over-estimates
# this and would deflate everyone's expected goals, so we shrink the empirical
# value toward this prior. With a large, representative dataset the empirical
# value dominates and this anchor becomes negligible.
BASELINE_ANCHOR = 1.4
ANCHOR_WEIGHT = 0.65   # how strongly to trust the prior vs the sample


@dataclass
class TeamStrength:
    """Estimated attacking/defensive multipliers + descriptive form stats."""

    name: str
    attack: float          # >1 scores more than average
    defence: float         # >1 concedes more than average (i.e. weaker D)
    form_points_per_game: float   # last `FORM_WINDOW` matches, 0..3
    avg_scored: float
    avg_conceded: float
    matches_used: int

    @property
    def form_label(self) -> str:
        ppg = self.form_points_per_game
        if ppg >= 2.2:
            return "excellent"
        if ppg >= 1.6:
            return "good"
        if ppg >= 1.0:
            return "mixed"
        return "poor"


OppLookup = Optional[Dict[str, Tuple[float, float]]]   # name -> (attack, defence)


def _blended(goals: int, xg: Optional[float], xg_blend: float) -> float:
    """Blend actual goals with xG when xG is available."""
    if xg is None:
        return float(goals)
    return (1 - xg_blend) * goals + xg_blend * xg


def _weighted_means(matches: List[MatchResult], opp_lookup: OppLookup,
                    xg_blend: float, decay: float = DECAY) -> tuple[float, float, float]:
    """Return (weighted goals_for, weighted goals_against, weight_sum).

    Matches are oldest->newest (newest weight 1, older decayed). Goals are
    blended with xG when present, and OPPONENT-ADJUSTED when `opp_lookup`
    provides the opponent's strength: goals scored against a strong defence
    count for more, goals conceded to a strong attack count against you less.
    """
    n = len(matches)
    wf = wa = wsum = 0.0
    for idx, match in enumerate(matches):
        steps_back = (n - 1) - idx
        w = decay ** steps_back
        gf = _blended(match.goals_for, match.xg_for, xg_blend)
        ga = _blended(match.goals_against, match.xg_against, xg_blend)
        if opp_lookup and match.opponent in opp_lookup:
            opp_attack, opp_defence = opp_lookup[match.opponent]
            gf = gf / max(0.5, opp_defence)   # vs strong D (defence<1) -> scaled up
            ga = ga / max(0.5, opp_attack)    # vs strong attack -> conceding excused
        wf += w * gf
        wa += w * ga
        wsum += w
    return wf, wa, wsum


def global_baseline(teams: Iterable[Team]) -> float:
    """Average goals scored per match across all teams (the model's 1.0)."""
    total_goals = 0
    total_matches = 0
    for team in teams:
        for m in team.recent_matches:
            total_goals += m.goals_for
            total_matches += 1
    if total_matches == 0:
        return BASELINE_ANCHOR  # no data -> fall back to the prior
    empirical = total_goals / total_matches
    # Shrink toward the long-run international average (robust to small/biased
    # samples). Scales with sample size: more matches -> trust the data more.
    sample_factor = min(1.0, total_matches / 200.0)
    effective_anchor_weight = ANCHOR_WEIGHT * (1.0 - sample_factor)
    return effective_anchor_weight * BASELINE_ANCHOR + (1 - effective_anchor_weight) * empirical


def _clamp(x: float) -> float:
    return max(MIN_MULT, min(MAX_MULT, x))


def estimate_strength(team: Team, baseline: float,
                      opp_lookup: OppLookup = None,
                      xg_blend: float = XG_BLEND,
                      decay: float = DECAY,
                      shrink_k: float = SHRINK_K,
                      form_blend: float = FORM_BLEND) -> TeamStrength:
    """Estimate attack/defence multipliers for `team`.

    `opp_lookup` (optional) supplies opponents' (attack, defence) so the
    estimate is opponent-strength adjusted. The decay/shrink/form-blend
    hyper-parameters are exposed for systematic optimisation (defaults are the
    tuned production constants).
    """
    matches = team.recent_matches
    if not matches:
        return TeamStrength(team.name, 1.0, 1.0, 1.0, baseline, baseline, 0)

    wf, wa, wsum = _weighted_means(matches, opp_lookup, xg_blend, decay)
    long_scored = wf / wsum
    long_conceded = wa / wsum

    # Short-term form (unweighted mean over the last FORM_WINDOW matches).
    recent = matches[-FORM_WINDOW:]
    form_scored = sum(_blended(m.goals_for, m.xg_for, xg_blend) for m in recent) / len(recent)
    form_conceded = sum(_blended(m.goals_against, m.xg_against, xg_blend) for m in recent) / len(recent)
    form_ppg = sum(m.points for m in recent) / len(recent)

    # Blend long-run output with recent form.
    scored = (1 - form_blend) * long_scored + form_blend * form_scored
    conceded = (1 - form_blend) * long_conceded + form_blend * form_conceded

    raw_attack = scored / baseline
    raw_defence = conceded / baseline

    # Empirical-Bayes shrinkage toward the league-average rating of 1.0.
    shrink = len(matches) / (len(matches) + shrink_k)
    attack = _clamp(1.0 + shrink * (raw_attack - 1.0))
    defence = _clamp(1.0 + shrink * (raw_defence - 1.0))

    return TeamStrength(
        name=team.name,
        attack=attack,
        defence=defence,
        form_points_per_game=form_ppg,
        avg_scored=scored,
        avg_conceded=conceded,
        matches_used=len(matches),
    )
