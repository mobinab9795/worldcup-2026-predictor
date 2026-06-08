"""Tests for the World-Cup-forecasting upgrades: applied calibration,
knockout projection, odds/market benchmarking, weight tuning, availability,
and data-quality warnings.

Run:  py -m pytest tests/test_forecasting.py   (or  py tests/test_forecasting.py)
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldcup_predictor.data import MockDataProvider, Team, Player
from worldcup_predictor.engine import MatchPredictor
from worldcup_predictor.learning import PredictionStore
from worldcup_predictor.model.knockout import knockout_projection
from worldcup_predictor.model.scorer import rank_scorers
from worldcup_predictor.analysis.calibration import (TemperatureCalibrator,
                                                     calibration_comparison)
from worldcup_predictor.analysis.market import (implied_probabilities,
                                                overround, market_comparison)
from worldcup_predictor.analysis.tuning import optimize_ensemble_weights


# ---- Applied calibration -------------------------------------------------
def _record_results(store, predictor, n=15):
    pairs = [("Brazil", "Japan", 2, 1), ("France", "South Korea", 3, 0),
             ("Argentina", "France", 1, 1), ("Japan", "Argentina", 0, 2),
             ("Brazil", "Czech Republic", 2, 0), ("Czech Republic", "South Korea", 1, 1),
             ("France", "Japan", 2, 2), ("Brazil", "France", 1, 0),
             ("Argentina", "Japan", 3, 1), ("South Korea", "Japan", 0, 1),
             ("Czech Republic", "France", 0, 3), ("Brazil", "South Korea", 4, 0),
             ("Japan", "Czech Republic", 2, 1), ("France", "Argentina", 1, 2),
             ("Brazil", "Argentina", 1, 1)]
    for i, (a, b, ga, gb) in enumerate(pairs[:n]):
        store.save_prediction(predictor.predict(a, b, fixture_id=f"R{i}").to_snapshot())
        store.record_result(f"R{i}", ga, gb)


def test_temperature_calibrator_identity_below_min():
    cal = TemperatureCalibrator.fit([{"probs": [0.5, 0.3, 0.2], "actual": "home"}])
    assert not cal.fitted
    assert cal.transform([0.5, 0.3, 0.2]) == [0.5, 0.3, 0.2]


def test_calibration_is_applied_to_live_predictions():
    with tempfile.TemporaryDirectory() as d:
        store = PredictionStore(path=f"{d}/s.json")
        predictor = MatchPredictor(MockDataProvider(), store=store)
        assert not predictor.predict("Brazil", "Japan", fixture_id="pre").calibrated
        _record_results(store, predictor)
        f = predictor.predict("Brazil", "Japan", fixture_id="post")
        assert f.calibrated
        # Calibrated probs differ from raw (temperature != 1) but still sum to 1.
        assert abs(sum([f.prob_home, f.prob_draw, f.prob_away]) - 1.0) < 1e-6


def test_calibration_comparison_reports_raw_and_calibrated():
    with tempfile.TemporaryDirectory() as d:
        store = PredictionStore(path=f"{d}/s.json")
        predictor = MatchPredictor(MockDataProvider(), store=store)
        _record_results(store, predictor)
        m = store.calibration_metrics()
        assert m["n"] == 15 and m["fitted"]
        for k in ("ece", "brier", "log_loss"):
            assert k in m["raw"] and k in m["calibrated"]


# ---- Knockout projection -------------------------------------------------
def test_knockout_projection_advances_favourite_and_sums():
    k = knockout_projection("A", "B", 0.55, 0.25, 0.20)
    assert abs(k.prob_a_advance + k.prob_b_advance - 1.0) < 1e-9
    assert k.team_to_advance == "A"
    assert k.prob_a_advance > 0.55       # ET/pens add to the 90-min lead
    assert abs(k.extra_time_prob - 0.25) < 1e-9
    assert k.shootout_prob < k.extra_time_prob


def test_knockout_coinflip_when_even():
    k = knockout_projection("A", "B", 0.40, 0.20, 0.40)
    assert abs(k.prob_a_advance - 0.5) < 1e-6


def test_engine_knockout_flag_produces_projection():
    f = MatchPredictor(MockDataProvider()).predict("Brazil", "France",
                                                   fixture_id="WC26-K-01", knockout=True)
    assert f.knockout is not None
    assert f.knockout.team_to_advance in ("Brazil", "France")


# ---- Market / odds -------------------------------------------------------
def test_implied_probabilities_devig_sums_to_one():
    p = implied_probabilities(2.0, 3.5, 4.0)
    assert p is not None and abs(sum(p) - 1.0) < 1e-9
    assert overround(2.0, 3.5, 4.0) > 0      # there is a margin


def test_implied_probabilities_bad_input():
    assert implied_probabilities(0, 3.5, 4.0) is None


def test_market_comparison_metrics():
    recs = [{"model": (0.5, 0.3, 0.2), "market": (0.45, 0.3, 0.25), "actual": "home"},
            {"model": (0.2, 0.3, 0.5), "market": (0.25, 0.3, 0.45), "actual": "away"}]
    out = market_comparison(recs)
    assert out["n"] == 2
    assert "log_loss_gap" in out


def test_engine_attaches_market_when_odds_available():
    f = MatchPredictor(MockDataProvider()).predict("Brazil", "Japan",
                                                   fixture_id="WC26-G-02")
    assert f.market is not None
    assert abs(sum(f.market["implied"]) - 1.0) < 1e-9


# ---- Weight tuning (regularised) -----------------------------------------
def test_tuning_is_regularised_not_extreme():
    res = optimize_ensemble_weights(MockDataProvider())
    assert res["n"] > 0
    # Regularised weights must not collapse to a single model on small data.
    assert max(res["weights"].values()) < 0.95
    assert abs(sum(res["weights"].values()) - 1.0) < 1e-6
    assert res["tuned_log_loss"] <= res["baseline_log_loss"] + 1e-9


# ---- Availability + data-quality warnings --------------------------------
def test_unavailable_players_are_excluded_from_scorers():
    team = Team("T", "T", squad=[
        Player("Star", "FWD", 10, 10, 900, available=False, status="injured"),
        Player("Backup", "FWD", 2, 10, 900)])
    ranked = rank_scorers(team, 1.5)
    names = {r.player for r in ranked}
    assert "Star" not in names and "Backup" in names


def test_data_quality_warnings_present_for_mock():
    f = MatchPredictor(MockDataProvider()).predict("Brazil", "Japan",
                                                   fixture_id="WC26-G-02")
    text = " ".join(f.data_quality_warnings).lower()
    assert "not live" in text                    # not-live warning
    assert "lineup" in text                      # no confirmed lineup
    assert f.updated_at is not None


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
