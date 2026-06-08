"""Calibration & confidence-reliability analysis (requirements 7 & 10).

Calibration asks: when the model says "30%", does it happen ~30% of the
time? We pool every (predicted_probability, did_it_happen) pair across the
three outcomes, bin them, and compare mean predicted probability to observed
frequency. The **Expected Calibration Error (ECE)** is the average gap.

Confidence reliability asks: are the High/Medium/Low confidence labels
meaningful — i.e. is accuracy genuinely higher for "High" than for "Low"?
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

Pair = Tuple[float, float]   # (predicted_prob, indicator 0/1)
_REGIONS = ("home", "draw", "away")


def _probs_list(probs) -> List[float]:
    if isinstance(probs, dict):
        return [probs["home"], probs["draw"], probs["away"]]
    return list(probs)


def reliability_bins(pairs: List[Pair], n_bins: int = 10) -> List[Dict]:
    """Bin (predicted_prob, indicator) pairs into reliability buckets."""
    bins: List[Dict] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        chosen = [(p, y) for p, y in pairs
                  if (p >= lo and (p < hi or (b == n_bins - 1 and p <= hi)))]
        if not chosen:
            bins.append({"lo": lo, "hi": hi, "count": 0,
                         "mean_pred": None, "obs_freq": None})
            continue
        mean_pred = sum(p for p, _ in chosen) / len(chosen)
        obs = sum(y for _, y in chosen) / len(chosen)
        bins.append({"lo": lo, "hi": hi, "count": len(chosen),
                     "mean_pred": mean_pred, "obs_freq": obs})
    return bins


def expected_calibration_error(pairs: List[Pair], n_bins: int = 10) -> float:
    """Sample-weighted average |observed - predicted| across bins."""
    if not pairs:
        return 0.0
    total = len(pairs)
    ece = 0.0
    for b in reliability_bins(pairs, n_bins):
        if b["count"]:
            ece += (b["count"] / total) * abs(b["obs_freq"] - b["mean_pred"])
    return ece


def _pairs_from_records(records: List[Dict]) -> List[Pair]:
    """Expand match records into per-class (prob, indicator) pairs."""
    pairs: List[Pair] = []
    for r in records:
        probs = _probs_list(r["probs"])
        actual = r["actual"]
        for i, region in enumerate(_REGIONS):
            pairs.append((probs[i], 1.0 if region == actual else 0.0))
    return pairs


def calibration_report(records: List[Dict], n_bins: int = 10) -> Dict:
    """Full calibration summary for a set of probabilistic predictions.

    `records`: list of {"probs": [h,d,a] or {home,draw,away}, "actual": region}.
    Returns ECE, Brier, log-loss and the reliability bins.
    """
    if not records:
        return {"n": 0}
    pairs = _pairs_from_records(records)
    brier = log_loss = 0.0
    for r in records:
        probs = _probs_list(r["probs"])
        idx = _REGIONS.index(r["actual"])
        brier += sum((probs[k] - (1.0 if k == idx else 0.0)) ** 2 for k in range(3))
        log_loss += -math.log(max(1e-12, probs[idx]))
    n = len(records)
    return {
        "n": n,
        "ece": expected_calibration_error(pairs, n_bins),
        "mean_brier": brier / n,
        "mean_log_loss": log_loss / n,
        "bins": reliability_bins(pairs, n_bins),
    }


def _apply_temperature(probs: List[float], temperature: float) -> List[float]:
    """Temperature-scale a probability vector: p_k^(1/T), renormalised.

    T>1 softens over-confident predictions; T<1 sharpens under-confident ones.
    Monotone, so it never changes which outcome is most likely - it only fixes
    *how sure* the model is, which is exactly what calibration should do.
    """
    powed = [max(p, 1e-12) ** (1.0 / temperature) for p in probs]
    s = sum(powed)
    return [p / s for p in powed]


def _mean_log_loss(records: List[Dict], temperature: float) -> float:
    total = 0.0
    for r in records:
        probs = _apply_temperature(_probs_list(r["probs"]), temperature)
        idx = _REGIONS.index(r["actual"])
        total += -math.log(max(1e-12, probs[idx]))
    return total / max(1, len(records))


class TemperatureCalibrator:
    """Single-parameter probability calibrator (temperature scaling).

    Fit on historical (predicted_probs, actual_outcome) pairs by minimising
    log-loss over the temperature. Apply to future predictions to make the
    stated probabilities trustworthy. One parameter => robust on the small
    samples a tournament provides.
    """

    MIN_RECORDS = 10

    def __init__(self, temperature: float = 1.0, n: int = 0):
        self.temperature = temperature
        self.n = n
        self.fitted = n >= self.MIN_RECORDS

    @classmethod
    def fit(cls, records: List[Dict]) -> "TemperatureCalibrator":
        if len(records) < cls.MIN_RECORDS:
            return cls(1.0, len(records))      # not enough data -> identity
        # Coarse grid then local refinement (log-loss is smooth & convex-ish in T).
        best_t, best_ll = 1.0, float("inf")
        grid = [0.5 + 0.1 * i for i in range(36)]        # 0.5 .. 4.0
        for t in grid:
            ll = _mean_log_loss(records, t)
            if ll < best_ll:
                best_ll, best_t = ll, t
        for t in [best_t + d for d in (-0.08, -0.04, 0.04, 0.08)]:
            if t > 0:
                ll = _mean_log_loss(records, t)
                if ll < best_ll:
                    best_ll, best_t = ll, t
        return cls(best_t, len(records))

    def transform(self, probs) -> List[float]:
        if not self.fitted:
            return _probs_list(probs)
        return _apply_temperature(_probs_list(probs), self.temperature)


def calibration_comparison(records: List[Dict],
                           calibrator: "TemperatureCalibrator" = None) -> Dict:
    """Raw vs calibrated ECE / Brier / log-loss for a set of predictions.

    If no calibrator is given, one is fit on these same records (in practice
    fit on a train split and evaluate on held-out data for an honest number).
    """
    if not records:
        return {"n": 0}
    if calibrator is None:
        calibrator = TemperatureCalibrator.fit(records)
    raw = calibration_report(records)
    cal_records = [{"probs": calibrator.transform(r["probs"]), "actual": r["actual"]}
                   for r in records]
    cal = calibration_report(cal_records)
    return {
        "n": len(records),
        "temperature": calibrator.temperature,
        "fitted": calibrator.fitted,
        "raw": {"ece": raw["ece"], "brier": raw["mean_brier"],
                "log_loss": raw["mean_log_loss"]},
        "calibrated": {"ece": cal["ece"], "brier": cal["mean_brier"],
                       "log_loss": cal["mean_log_loss"]},
    }


def confidence_reliability(records: List[Dict]) -> List[Dict]:
    """Accuracy grouped by confidence label (should rise High > Med > Low).

    `records`: list of {"confidence": "High|Medium|Low", "correct": bool}.
    """
    order = {"High": 0, "Medium": 1, "Low": 2}
    groups: Dict[str, List[bool]] = {}
    for r in records:
        groups.setdefault(r["confidence"], []).append(bool(r["correct"]))
    rows = [{"confidence": label,
             "count": len(vals),
             "accuracy": (sum(vals) / len(vals)) if vals else 0.0}
            for label, vals in groups.items()]
    rows.sort(key=lambda x: order.get(x["confidence"], 9))
    return rows
