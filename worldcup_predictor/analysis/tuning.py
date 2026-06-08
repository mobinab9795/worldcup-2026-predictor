"""Parameter optimisation against proper scoring rules (log-loss / Brier).

The ensemble weights are the highest-leverage tunable parameter. Rather than
the inverse-log-loss heuristic, this fits the weight simplex that minimises
log-loss on a walk-forward backtest - a small stacking step. We deliberately
optimise log-loss (a proper scoring rule that rewards calibrated confidence),
not accuracy, which is what the user asked for.

The result is persisted and used by the live engine via the store.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from ..model.ensemble import MODEL_NAMES
from .backtest import backtest

# Shrink tuned weights toward equal by sample size: with few matches the grid
# optimum overfits (e.g. 100% on one model), so we only trust it as data grows.
SHRINK_K = 40


def _blend(components: Dict[str, List[float]], weights: Dict[str, float]) -> List[float]:
    present = {m: weights.get(m, 0.0) for m in components}
    tot = sum(present.values()) or 1.0
    out = [0.0, 0.0, 0.0]
    for m, w in present.items():
        for k in range(3):
            out[k] += (w / tot) * components[m][k]
    s = sum(out) or 1.0
    return [x / s for x in out]


def _log_loss(component_records: List[Dict], weights: Dict[str, float]) -> float:
    if not component_records:
        return float("inf")
    total = 0.0
    for rec in component_records:
        probs = _blend(rec["components"], weights)
        total += -math.log(max(1e-12, probs[rec["actual_idx"]]))
    return total / len(component_records)


def _simplex(step: float = 0.1) -> List[Tuple[float, float, float]]:
    """All 3-weight combinations on a grid that sum to 1."""
    pts, n = [], round(1.0 / step)
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            pts.append((i * step, j * step, k * step))
    return pts


def optimize_ensemble_weights(provider, step: float = 0.1) -> Dict:
    """Grid-search ensemble weights to minimise backtest log-loss.

    Returns the tuned weights and the log-loss before (equal weights) vs after.
    """
    report = backtest(provider)
    recs = report.component_records
    if not recs:
        return {"n": 0, "weights": {m: 1 / 3 for m in MODEL_NAMES}}

    equal = {m: 1 / 3 for m in MODEL_NAMES}
    baseline_ll = _log_loss(recs, equal)

    raw_w, raw_ll = equal, baseline_ll
    for (wa, wb, wc) in _simplex(step):
        weights = dict(zip(MODEL_NAMES, (wa, wb, wc)))
        ll = _log_loss(recs, weights)
        if ll < raw_ll:
            raw_ll, raw_w = ll, weights

    # Shrink toward equal by sample size to avoid overfitting the grid optimum
    # on a small backtest (e.g. a spurious 100%-on-one-model solution).
    n = len(recs)
    shrink = n / (n + SHRINK_K)
    shrunk = {m: shrink * raw_w[m] + (1 - shrink) * equal[m] for m in MODEL_NAMES}
    tot = sum(shrunk.values())
    shrunk = {m: w / tot for m, w in shrunk.items()}
    shrunk_ll = _log_loss(recs, shrunk)

    return {
        "n": report.n,
        "weights": shrunk,                 # what we actually use (regularised)
        "raw_optimum": raw_w,              # unregularised grid optimum (overfits)
        "shrink": shrink,
        "baseline_log_loss": baseline_ll,
        "tuned_log_loss": shrunk_ll,
        "raw_log_loss": raw_ll,
        "improvement": baseline_ll - shrunk_ll,
    }
