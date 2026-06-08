"""Offline analysis: calibration, backtesting and model comparison.

These tools assess prediction *quality* (not just accuracy): are the stated
probabilities trustworthy, how do the sub-models compare, and is the
confidence label meaningful. Nothing here changes a live prediction; it
reports on past/simulated predictions.
"""

from .calibration import (reliability_bins, expected_calibration_error,
                          calibration_report, confidence_reliability,
                          TemperatureCalibrator, calibration_comparison)
from .backtest import backtest, BacktestReport
from .tuning import optimize_ensemble_weights
from .market import implied_probabilities, market_comparison
from .scorer_backtest import backtest_scorers, ScorerBacktestReport

__all__ = [
    "reliability_bins",
    "expected_calibration_error",
    "calibration_report",
    "confidence_reliability",
    "TemperatureCalibrator",
    "calibration_comparison",
    "backtest",
    "BacktestReport",
    "optimize_ensemble_weights",
    "implied_probabilities",
    "market_comparison",
    "backtest_scorers",
    "ScorerBacktestReport",
]
