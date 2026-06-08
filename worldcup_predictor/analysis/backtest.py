"""Walk-forward backtesting + model comparison (requirements 8 & 9).

Replays a chronological set of historical matches. For each match we predict
the outcome using ONLY information available before it, score every model
(Dixon-Coles, Elo, Form, and the Ensemble), then reveal the result and let
the Elo model learn from it. The output is a per-model comparison table plus
calibration and confidence-reliability summaries.

Note on rigour: the Elo component is fully walk-forward (trained only on
prior matches). The Dixon-Coles and Form components read each team's current
strength snapshot from the provider (we don't keep dated per-match squad
snapshots offline), so their numbers are an approximation rather than a
strict point-in-time backtest. This is called out so the results aren't
over-interpreted; with a dated historical store it becomes fully rigorous.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..data.provider import DataProvider
from ..model.strength import estimate_strength, global_baseline
from ..model.poisson import predict_scoreline
from ..model.elo import EloModel, HOME_ELO
from ..model import form as form_model
from ..model import ensemble as ensemble_model
from ..model.probs import confidence_from
from .calibration import (calibration_report, confidence_reliability,
                          calibration_comparison as _calib_comparison)

_REGIONS = ("home", "draw", "away")
ELO_PROVISIONAL_SCALE = 300.0


def _region(gh: int, ga: int) -> str:
    return "home" if gh > ga else "draw" if gh == ga else "away"


@dataclass
class BacktestReport:
    n: int
    comparison: List[Dict]                 # per-model accuracy/log-loss/Brier
    calibration: Dict                      # ensemble calibration (ECE, bins, ...)
    confidence: List[Dict]                 # accuracy by confidence label
    recommended_weights: Dict[str, float]  # auto-weights learned from this run
    skipped: int = 0
    records: List[Dict] = field(default_factory=list)
    # Per-match component probabilities + actual index, for weight tuning and
    # calibration (each: {"components": {name: [h,d,a]}, "actual_idx": int}).
    component_records: List[Dict] = field(default_factory=list)
    calibration_comparison: Optional[Dict] = None   # raw vs calibrated metrics


def backtest(provider: DataProvider,
             matches: Optional[List] = None) -> BacktestReport:
    """Run a walk-forward backtest over `matches` (defaults to provider's)."""
    matches = matches if matches is not None else provider.historical_matches()

    # Baseline + a small team cache (avoids refetching the same team).
    baseline = provider.population_baseline()
    team_cache: Dict[str, object] = {}

    def team(name):
        if name not in team_cache:
            team_cache[name] = provider.get_team(name)
        return team_cache[name]

    if baseline is None:
        try:
            all_teams = [provider.get_team(n) for n in provider.list_teams()]
            baseline = global_baseline(all_teams)
        except Exception:
            baseline = 1.4

    elo = EloModel()
    # Pre-warm Elo on history BEFORE the evaluation window, so ratings aren't
    # cold-started on the slice (the live model trains Elo on all history).
    try:
        full = provider.historical_matches()
        if full and matches and len(matches) < len(full):
            first_key = (matches[0].date, matches[0].home, matches[0].away)
            for m in full:
                if (m.date, m.home, m.away) == first_key:
                    break
                elo.update(m.home, m.away, m.goals_home, m.goals_away,
                           neutral=getattr(m, "neutral", True),
                           importance=getattr(m, "importance", 1.0))
    except Exception:
        pass

    perf: Dict[str, Dict] = {}
    records: List[Dict] = []
    conf_records: List[Dict] = []
    component_records: List[Dict] = []
    skipped = 0

    def _score(name, probs, idx):
        import math
        p = max(1e-12, probs[idx])
        brier = sum((probs[k] - (1.0 if k == idx else 0.0)) ** 2 for k in range(3))
        pred = max(range(3), key=lambda k: probs[k])
        rec = perf.setdefault(name, {"sum_logloss": 0.0, "sum_brier": 0.0,
                                     "correct": 0, "n": 0})
        rec["sum_logloss"] += -math.log(p)
        rec["sum_brier"] += brier
        rec["correct"] += 1 if pred == idx else 0
        rec["n"] += 1

    for m in matches:
        try:
            ta, tb = team(m.home), team(m.away)
        except KeyError:
            skipped += 1
            continue

        sa = estimate_strength(ta, baseline)
        sb = estimate_strength(tb, baseline)
        lam_a = max(0.15, min(5.0, baseline * sa.attack * sb.defence))
        lam_b = max(0.15, min(5.0, baseline * sb.attack * sa.defence))
        sc = predict_scoreline(lam_a, lam_b)
        dc = (sc.prob_home_win, sc.prob_draw, sc.prob_away_win)

        # Elo: walk-forward (only prior matches), provisional if unrated.
        ra = (elo.rating(m.home) if elo.has_rating(m.home)
              else 1500.0 + ELO_PROVISIONAL_SCALE * (sa.attack - sa.defence))
        rb = (elo.rating(m.away) if elo.has_rating(m.away)
              else 1500.0 + ELO_PROVISIONAL_SCALE * (sb.attack - sb.defence))
        home_adv = 0.0 if getattr(m, "neutral", True) else HOME_ELO
        elo_p = elo.probs_from_ratings(ra + home_adv, rb)

        form_p = form_model.outcome_probs(ta, tb)

        comps = {"dixon_coles": dc, "elo": elo_p, "form": form_p}
        ens, _ = ensemble_model.combine(comps, ensemble_model.default_weights())

        idx = _REGIONS.index(_region(m.goals_home, m.goals_away))
        for name, probs in {**comps, "ensemble": ens}.items():
            _score(name, probs, idx)
        component_records.append({"components": {k: list(v) for k, v in comps.items()},
                                  "actual_idx": idx})

        # Confidence reliability uses the ensemble's leading margin.
        ranked = sorted(ens, reverse=True)
        label = confidence_from(ranked[0], ranked[0] - ranked[1])
        conf_records.append({"confidence": label,
                             "correct": max(range(3), key=lambda k: ens[k]) == idx})
        records.append({"probs": list(ens), "actual": _REGIONS[idx]})

        # Reveal result -> Elo learns (after prediction = no leakage).
        elo.update(m.home, m.away, m.goals_home, m.goals_away,
                   neutral=getattr(m, "neutral", True),
                   importance=getattr(m, "importance", 1.0))

    comparison = []
    for name, rec in perf.items():
        n = max(1, rec["n"])
        comparison.append({"model": name, "n": rec["n"],
                           "accuracy": rec["correct"] / n,
                           "mean_log_loss": rec["sum_logloss"] / n,
                           "mean_brier": rec["sum_brier"] / n})
    comparison.sort(key=lambda r: r["mean_log_loss"])

    return BacktestReport(
        n=len(records),
        comparison=comparison,
        calibration=calibration_report(records),
        confidence=confidence_reliability(conf_records),
        recommended_weights=ensemble_model.auto_weights(perf),
        skipped=skipped,
        records=records,
        component_records=component_records,
        calibration_comparison=_calib_comparison(records),
    )
