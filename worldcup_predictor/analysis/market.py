"""Bookmaker-odds utilities (benchmark & calibration signal only).

NOT betting advice. Bookmaker odds are the strongest publicly available
benchmark for match probabilities, so we use them two ways:
  1. De-vig decimal odds into implied probabilities.
  2. Compare the model's probabilities against the market's (log-loss /
     Brier) to see how far off we are - a sanity check and a calibration
     reference, never a recommendation to bet.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

WDL = Tuple[float, float, float]


def implied_probabilities(home_odds: float, draw_odds: float,
                          away_odds: float) -> Optional[WDL]:
    """De-vig three decimal odds into a probability distribution.

    The raw 1/odds sum to >1 (the bookmaker margin / "overround"); we remove
    it proportionally so the result sums to 1. Returns None on bad input.
    """
    try:
        raw = [1.0 / home_odds, 1.0 / draw_odds, 1.0 / away_odds]
    except (ZeroDivisionError, TypeError):
        return None
    total = sum(raw)
    if total <= 0:
        return None
    return (raw[0] / total, raw[1] / total, raw[2] / total)


def overround(home_odds: float, draw_odds: float, away_odds: float) -> float:
    """Bookmaker margin = (sum of 1/odds) - 1. ~0.05 is a typical 5% margin."""
    return (1.0 / home_odds + 1.0 / draw_odds + 1.0 / away_odds) - 1.0


def _metrics(pairs: List[Tuple[WDL, int]]) -> Dict:
    if not pairs:
        return {"n": 0}
    brier = log_loss = 0.0
    for probs, idx in pairs:
        brier += sum((probs[k] - (1.0 if k == idx else 0.0)) ** 2 for k in range(3))
        log_loss += -math.log(max(1e-12, probs[idx]))
    n = len(pairs)
    return {"n": n, "brier": brier / n, "log_loss": log_loss / n}


def market_comparison(records: List[Dict]) -> Dict:
    """Compare model vs market on matches where both have probabilities.

    `records`: list of {"model": (h,d,a), "market": (h,d,a), "actual": "home|draw|away"}.
    Returns model and market Brier/log-loss plus the gap. Lower is better; if
    the model approaches the market it is doing well.
    """
    regions = ("home", "draw", "away")
    model_pairs, market_pairs = [], []
    for r in records:
        if not r.get("market"):
            continue
        idx = regions.index(r["actual"])
        model_pairs.append((tuple(r["model"]), idx))
        market_pairs.append((tuple(r["market"]), idx))
    model_m = _metrics(model_pairs)
    market_m = _metrics(market_pairs)
    out = {"n": model_m.get("n", 0), "model": model_m, "market": market_m}
    if model_m.get("n"):
        out["log_loss_gap"] = model_m["log_loss"] - market_m["log_loss"]
        out["brier_gap"] = model_m["brier"] - market_m["brier"]
    return out
