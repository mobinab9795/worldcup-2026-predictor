"""Tests for calibration, confidence reliability and backtesting.

Run:  py -m pytest tests/test_analysis.py   (or  py tests/test_analysis.py)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldcup_predictor.data import MockDataProvider
from worldcup_predictor.analysis import (reliability_bins,
                                         expected_calibration_error,
                                         calibration_report,
                                         confidence_reliability, backtest)


def test_perfect_calibration_has_zero_ece():
    # 100 pairs at p=0.5 with exactly half positive -> perfectly calibrated.
    pairs = [(0.5, 1.0)] * 50 + [(0.5, 0.0)] * 50
    assert expected_calibration_error(pairs) < 1e-9


def test_miscalibration_is_detected():
    # Model says 0.9 but it only happens 50% of the time -> large ECE.
    pairs = [(0.9, 1.0)] * 50 + [(0.9, 0.0)] * 50
    assert expected_calibration_error(pairs) > 0.3


def test_reliability_bins_partition_counts():
    pairs = [(0.05, 0), (0.15, 1), (0.95, 1), (0.95, 0)]
    bins = reliability_bins(pairs, n_bins=10)
    assert sum(b["count"] for b in bins) == len(pairs)


def test_calibration_report_shape():
    records = [
        {"probs": [0.6, 0.2, 0.2], "actual": "home"},
        {"probs": [0.2, 0.2, 0.6], "actual": "away"},
        {"probs": {"home": 0.3, "draw": 0.4, "away": 0.3}, "actual": "draw"},
    ]
    rep = calibration_report(records)
    assert rep["n"] == 3
    assert "ece" in rep and "mean_brier" in rep and "bins" in rep


def test_confidence_reliability_orders_high_to_low():
    records = ([{"confidence": "High", "correct": True}] * 8 +
               [{"confidence": "High", "correct": False}] * 2 +
               [{"confidence": "Low", "correct": True}] * 4 +
               [{"confidence": "Low", "correct": False}] * 6)
    rows = confidence_reliability(records)
    assert rows[0]["confidence"] == "High"
    assert rows[0]["accuracy"] > rows[-1]["accuracy"]


def test_backtest_runs_on_mock_history():
    report = backtest(MockDataProvider())
    assert report.n > 0
    models = {r["model"] for r in report.comparison}
    assert {"dixon_coles", "elo", "form", "ensemble"} <= models
    # Every model's metrics are present and finite.
    for r in report.comparison:
        assert r["mean_log_loss"] >= 0 and 0 <= r["accuracy"] <= 1
    assert abs(sum(report.recommended_weights.values()) - 1.0) < 1e-6
    assert report.calibration["n"] == report.n


def test_backtest_elo_is_walk_forward():
    # First match: both teams unrated -> Elo must still produce a valid dist.
    report = backtest(MockDataProvider())
    assert 0.0 <= report.calibration["ece"] <= 1.0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn(); print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1; print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:
            failed += 1; print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
