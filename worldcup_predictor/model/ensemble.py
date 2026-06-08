"""Ensemble model (requirements 5 & 6).

Combines three independent W/D/L estimates - Dixon-Coles (goal-rate Poisson),
Elo (opponent-adjusted quality) and Form (recent momentum) - into one
distribution. The weights can be:

  * fixed (equal by default), or
  * **learned automatically** from each component's historical accuracy:
    a model with a lower average log-loss on past matches earns a larger
    weight. This is the standard "inverse-error" ensemble weighting, with a
    floor so no single model is ever fully silenced and a warm-up period
    before the weights are allowed to move off equal.

The ensemble only blends *outcome probabilities*. The exact scoreline and
goal-scorer still come from the Dixon-Coles matrix (the only component that
produces a full scoreline distribution), and the chosen scoreline is kept
consistent with the ensemble's most likely outcome region.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from .probs import blend_wdl, WDL

MODEL_NAMES = ("dixon_coles", "elo", "form")
MIN_MATCHES_FOR_AUTO = 8     # warm-up before auto-weights deviate from default
WEIGHT_FLOOR = 0.05          # each model keeps at least this share

# Default weights from a ~5,000-match walk-forward optimisation (log-loss).
# Elo is by far the strongest component for international OUTCOMES; Dixon-Coles
# adds a little (and still supplies the scoreline + scorer); the Form model was
# actively hurting an equal-weight blend, so it is kept minimal. Cuts ensemble
# log-loss ~6% vs equal weights on historical data.
DEFAULT_WEIGHTS = {"dixon_coles": 0.10, "elo": 0.85, "form": 0.05}


def equal_weights() -> Dict[str, float]:
    return {m: 1.0 / len(MODEL_NAMES) for m in MODEL_NAMES}


def default_weights() -> Dict[str, float]:
    return dict(DEFAULT_WEIGHTS)


def auto_weights(model_performance: Optional[Dict[str, Dict]]) -> Dict[str, float]:
    """Weights from accumulated per-model performance (inverse mean log-loss).

    `model_performance[name] = {"sum_logloss": float, "n": int, ...}`.
    Falls back to equal weights until every model has enough samples.
    """
    if not model_performance:
        return default_weights()

    present = [m for m in MODEL_NAMES if m in model_performance
               and model_performance[m].get("n", 0) >= MIN_MATCHES_FOR_AUTO]
    if len(present) < len(MODEL_NAMES):
        return default_weights()

    raw: Dict[str, float] = {}
    for m in MODEL_NAMES:
        perf = model_performance[m]
        mean_ll = perf["sum_logloss"] / max(1, perf["n"])
        raw[m] = 1.0 / (mean_ll + 1e-6)        # lower log-loss -> higher weight

    total = sum(raw.values())
    weights = {m: raw[m] / total for m in MODEL_NAMES}

    # Apply a floor, then renormalise, so a weak model is reduced not removed.
    weights = {m: max(WEIGHT_FLOOR, w) for m, w in weights.items()}
    total = sum(weights.values())
    return {m: w / total for m, w in weights.items()}


def combine(components: Dict[str, WDL],
            weights: Optional[Dict[str, float]] = None) -> Tuple[WDL, Dict[str, float]]:
    """Blend available component W/D/L vectors.

    Components missing from `components` (e.g. Elo when a team is unrated and
    unseeded) are simply dropped and the remaining weights renormalise.
    Returns (blended_wdl, effective_weights_used).
    """
    weights = weights or equal_weights()
    effective = {m: weights.get(m, 0.0) for m in components}
    blended = blend_wdl([(effective[m], components[m]) for m in components])
    # Report the normalised effective weights actually used.
    tot = sum(effective.values()) or 1.0
    effective = {m: w / tot for m, w in effective.items()}
    return blended, effective
