"""Shared probability utilities for the rating-based sub-models.

Both the Elo and Form models produce an *expected score share* (≈ win
probability plus half the draw probability, the classic Elo quantity) and a
*separation* measure (how far apart the two sides are). This module turns
that pair into a proper win/draw/loss distribution, and blends several
distributions into one. Keeping it here avoids duplicating the maths in
each model and keeps the draw-handling consistent across the ensemble.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

WDL = Tuple[float, float, float]   # (home_win, draw, away_win)

DRAW_BASE = 0.28        # draw probability for two evenly matched sides
DRAW_SCALE = 250.0      # rating-point separation at which draws thin out
DRAW_MIN, DRAW_MAX = 0.05, 0.45


def expected_to_wdl(expected_share: float, separation: float,
                    draw_base: float = DRAW_BASE,
                    draw_scale: float = DRAW_SCALE) -> WDL:
    """Convert (expected score share, separation) into (home, draw, away).

    `expected_share` is the Elo expectation E = P(win) + 0.5*P(draw), in
    [0, 1]. `separation` is the signed strength gap in rating points; bigger
    magnitude => fewer draws. We model the draw probability as a Gaussian in
    the separation, then solve P(win)/P(loss) from the identity
    E = P(win) + 0.5*P(draw).
    """
    expected_share = min(1.0, max(0.0, expected_share))
    p_draw = draw_base * math.exp(-(separation / draw_scale) ** 2)
    p_draw = min(DRAW_MAX, max(DRAW_MIN, p_draw))

    p_home = expected_share - 0.5 * p_draw
    p_away = (1.0 - expected_share) - 0.5 * p_draw
    p_home = max(0.0, p_home)
    p_away = max(0.0, p_away)

    total = p_home + p_draw + p_away
    if total <= 0:
        return (1 / 3, 1 / 3, 1 / 3)
    return (p_home / total, p_draw / total, p_away / total)


def logistic_expected(diff: float, scale: float) -> float:
    """Logistic expected-score share from a strength difference."""
    return 1.0 / (1.0 + math.pow(10.0, -diff / scale))


def confidence_from(top_prob: float, margin: float) -> str:
    """Canonical confidence label from the leading outcome probability and
    its margin over the runner-up. Single source of truth used by the engine,
    the UI and the backtester."""
    if top_prob >= 0.55 and margin >= 0.12:
        return "High"
    if top_prob >= 0.42 or margin >= 0.10:
        return "Medium"
    return "Low"


def blend_wdl(weighted: List[Tuple[float, WDL]]) -> WDL:
    """Weighted average of several W/D/L vectors, renormalised.

    `weighted` is a list of (weight, (h, d, a)). Zero/negative total weight
    falls back to a uniform blend.
    """
    total_w = sum(max(0.0, w) for w, _ in weighted)
    if total_w <= 0:
        return (1 / 3, 1 / 3, 1 / 3)
    h = sum(max(0.0, w) * v[0] for w, v in weighted) / total_w
    d = sum(max(0.0, w) * v[1] for w, v in weighted) / total_w
    a = sum(max(0.0, w) * v[2] for w, v in weighted) / total_w
    s = h + d + a
    return (h / s, d / s, a / s)
