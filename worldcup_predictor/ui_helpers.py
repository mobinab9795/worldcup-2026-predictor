"""UI-facing helpers - pure functions with NO Streamlit dependency.

The web UI (app.py) is a thin presentation layer; all the logic it needs
that isn't already in the engine/store lives here so it can be unit-tested
without spinning up Streamlit. Nothing in this module duplicates model
logic - it only adapts existing engine/store output for display and maps
exceptions to friendly messages.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .data.errors import (ProviderError, RateLimitError, NetworkError,
                          TeamNotFoundError, PlayerDataUnavailable,
                          MatchNotFinishedError)


# --------------------------------------------------------------------------
# Confidence level (derived from the prediction's own probabilities)
# --------------------------------------------------------------------------
def confidence_level(top_prob: float, margin: float) -> Dict[str, str]:
    """Translate the headline probability + its margin into a plain label.

    `top_prob`  - probability of the conservative (most likely) outcome.
    `margin`    - top_prob minus the alternative outcome's probability.

    Returns {"label", "detail"} for display. For a 3-way market, a single
    outcome above ~55% is genuinely confident; a near-even split is not.
    """
    from .model.probs import confidence_from
    label = confidence_from(top_prob, margin)
    detail = {
        "High": "One outcome is clearly favoured.",
        "Medium": "A favourite exists but the result is far from certain.",
        "Low": "Very open match - treat the prediction with caution.",
    }[label]
    return {"label": label, "detail": detail}


# --------------------------------------------------------------------------
# Friendly error mapping (requirement 5)
# --------------------------------------------------------------------------
def friendly_error(exc: Exception) -> str:
    """Map an exception to a clear, non-technical UI message."""
    if isinstance(exc, RateLimitError):
        return ("⏳ The football data API hit its rate limit / quota. "
                "Wait a bit and try again, or switch the data source to **Mock**.")
    if isinstance(exc, NetworkError):
        return ("🌐 Couldn't reach the football data API (network/timeout). "
                "Check your connection or switch to **Mock**.")
    if isinstance(exc, TeamNotFoundError):
        return (f"🔎 Team not found on the data source: {exc}. "
                "Check the spelling or try another team.")
    if isinstance(exc, PlayerDataUnavailable):
        return ("👥 No player data is available for this team, so the goal-scorer "
                "prediction may be limited. Try the Mock source for a full demo.")
    if isinstance(exc, MatchNotFinishedError):
        return (f"⌛ This match isn't finished yet (status: {exc.status}). "
                "You can only evaluate a completed match.")
    if isinstance(exc, NotImplementedError):
        return ("ℹ️ This data source can't fetch results automatically. "
                "Enter the final score manually instead.")
    if isinstance(exc, ProviderError):
        return f"⚠️ Data source error: {exc}. Try switching to **Mock**."
    return f"⚠️ Something went wrong: {exc}"


def source_warning(source_desc: str) -> Optional[str]:
    """Return a warning if the chosen source silently fell back to mock."""
    if "fallback" in source_desc.lower():
        return ("No API key found, so the app fell back to **Mock** data. "
                "Set `API_FOOTBALL_KEY` to use live data.")
    return None


# --------------------------------------------------------------------------
# View adapters (turn engine/store objects into display-ready dicts)
# --------------------------------------------------------------------------
def forecast_to_view(forecast) -> Dict:
    """Flatten a MatchForecast into a display-ready dict (no logic added)."""
    top_prob = forecast.conservative.outcome_prob
    margin = forecast.conservative.outcome_prob - forecast.alternative.outcome_prob
    conf = confidence_level(top_prob, margin)
    components = [
        {"model": k.replace("_", "-"),
         "home": round(v[0] * 100, 1), "draw": round(v[1] * 100, 1),
         "away": round(v[2] * 100, 1),
         "weight": round(forecast.ensemble_weights.get(k, 0.0) * 100, 1)}
        for k, v in forecast.components.items()
    ]
    return {
        "match": f"{forecast.team_a} vs {forecast.team_b}",
        "team_a": forecast.team_a,
        "team_b": forecast.team_b,
        "fixture_id": forecast.fixture_id,
        # Ensemble probabilities are the headline numbers.
        "prob_a": forecast.prob_home,
        "prob_draw": forecast.prob_draw,
        "prob_b": forecast.prob_away,
        "components": components,
        "ensemble_weights": forecast.ensemble_weights,
        "elo_a": forecast.elo_a,
        "elo_b": forecast.elo_b,
        "predicted_winner": forecast.predicted_winner,
        # Most likely OUTCOME category (from the ensemble).
        "outcome_label": forecast.outcome_label,
        "outcome_prob": forecast.outcome_prob,
        # Top-3 scorelines within that outcome + combined coverage.
        "scoreline_options": [
            {"label": s.label, "score": f"{s.score[0]}-{s.score[1]}",
             "score_prob": s.score_prob}
            for s in forecast.scoreline_options[:3]
        ],
        "displayed_coverage": forecast.displayed_coverage,
        # Primary + alternative are two SCORELINES within that outcome.
        "conservative": {
            "outcome": forecast.conservative.outcome,
            "score": f"{forecast.conservative.score[0]}-{forecast.conservative.score[1]}",
            "outcome_prob": forecast.conservative.outcome_prob,
            "score_prob": forecast.conservative.score_prob,
            "rationale": forecast.conservative.rationale,
        },
        "alternative": {
            "outcome": forecast.alternative.outcome,
            "score": f"{forecast.alternative.score[0]}-{forecast.alternative.score[1]}",
            "outcome_prob": forecast.alternative.outcome_prob,
            "score_prob": forecast.alternative.score_prob,
            "rationale": forecast.alternative.rationale,
        },
        "top_scorer": {
            "name": forecast.top_scorer.player,
            "team": forecast.top_scorer.team,
            "percent": forecast.top_scorer.percent,
            "is_penalty_taker": forecast.top_scorer.is_penalty_taker,
            "available": forecast.top_scorer.player != "(no player data)",
        },
        "scorer_confidence": forecast.scorer_confidence,
        "scorer_board": [
            {"player": s2.player, "team": s2.team,
             "score_%": round(s2.percent, 1),
             "career_goals": s2.historical_goals,
             "PK": "✓" if s2.is_penalty_taker else ""}
            for s2 in forecast.scorer_board[:3]
        ],
        "explanation": forecast.explanation,
        "confidence": conf,
        "corrections_applied": forecast.corrections_applied,
        "calibrated": forecast.calibrated,
        "raw_prob": [round(x * 100, 1) for x in forecast.raw_prob],
        "data_quality_warnings": list(forecast.data_quality_warnings),
        "updated_at": forecast.updated_at,
        "market": ({"implied": [round(x * 100, 1) for x in forecast.market["implied"]],
                    "bookmaker": forecast.market["bookmaker"]}
                   if forecast.market else None),
        "knockout": ({"team_to_advance": forecast.knockout.team_to_advance,
                      "advance_prob": round(forecast.knockout.advance_prob * 100, 1),
                      "extra_time_prob": round(forecast.knockout.extra_time_prob * 100, 1),
                      "shootout_prob": round(forecast.knockout.shootout_prob * 100, 1),
                      "prob_a_advance": round(forecast.knockout.prob_a_advance * 100, 1),
                      "prob_b_advance": round(forecast.knockout.prob_b_advance * 100, 1)}
                     if forecast.knockout else None),
    }


def fixtures_to_rows(fixtures) -> List[Dict]:
    """Turn Fixture objects into rows for a selectbox / table."""
    return [{"id": fx.fixture_id, "date": fx.date,
             "label": fx.label(), "team_a": fx.team_a, "team_b": fx.team_b,
             "host": fx.host, "knockout": fx.is_knockout}
            for fx in fixtures]


def history_rows(store) -> List[Dict]:
    """Stored predictions joined with any evaluation, for the History view."""
    evals = {e["fixture_id"]: e for e in store.data.get("evaluations", [])}
    rows: List[Dict] = []
    for fid, snap in store.data.get("predictions", {}).items():
        ev = evals.get(fid)
        rows.append({
            "fixture_id": fid,
            "match": f'{snap["team_a"]} vs {snap["team_b"]}',
            "conservative": f'{snap["conservative"]["outcome"]} '
                            f'({snap["conservative"]["score"][0]}-{snap["conservative"]["score"][1]})',
            "alternative": snap["alternative"]["outcome"],
            "actual": (f'{ev["actual_score"][0]}-{ev["actual_score"][1]}' if ev else "—"),
            "result": ("✅ conservative" if ev and ev["conservative_outcome_correct"]
                       else "🟡 alternative" if ev and ev["alternative_outcome_correct"]
                       else "❌ missed" if ev else "⏳ pending"),
            "brier": (round(ev["brier"], 3) if ev else None),
        })
    return rows


def backtest_to_view(report) -> Dict:
    """Flatten a BacktestReport for the model-comparison dashboard."""
    cal = report.calibration
    bins = [
        {"range": f"{b['lo']*100:.0f}-{b['hi']*100:.0f}%",
         "predicted": round(b["mean_pred"] * 100, 1),
         "observed": round(b["obs_freq"] * 100, 1),
         "count": b["count"]}
        for b in cal.get("bins", []) if b["count"]
    ]
    return {
        "n": report.n,
        "skipped": report.skipped,
        "comparison": [
            {"model": r["model"], "accuracy": round(r["accuracy"] * 100, 1),
             "log_loss": round(r["mean_log_loss"], 3),
             "brier": round(r["mean_brier"], 3), "n": r["n"]}
            for r in report.comparison
        ],
        "ece": round(cal.get("ece", 0.0), 3),
        "reliability": bins,
        "confidence": [
            {"confidence": c["confidence"], "accuracy": round(c["accuracy"] * 100, 1),
             "count": c["count"]}
            for c in report.confidence
        ],
        "recommended_weights": {k: round(v * 100, 1)
                                for k, v in report.recommended_weights.items()},
    }


def evaluation_to_view(ev) -> Dict:
    """Flatten a MatchEvaluation for display."""
    return {
        "match": f"{ev.team_a} vs {ev.team_b}",
        "actual_score": f"{ev.actual_score[0]}-{ev.actual_score[1]}",
        "actual_region": ev.actual_region,
        "conservative_correct": ev.conservative_outcome_correct,
        "alternative_correct": ev.alternative_outcome_correct,
        "either_correct": ev.either_outcome_correct,
        "exact_score_correct": ev.conservative_score_correct,
        "brier": ev.brier,
        "log_loss": ev.log_loss,
        "goal_mae": ev.goal_mae,
        "scorer_correct": ev.scorer_correct,
    }
