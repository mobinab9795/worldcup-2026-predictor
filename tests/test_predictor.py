"""Sanity tests for the prediction model.

Run with:  py -m pytest   (or just  py tests/test_predictor.py)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile

from worldcup_predictor.data import MockDataProvider
from worldcup_predictor.engine import MatchPredictor
from worldcup_predictor.model.poisson import predict_scoreline
from worldcup_predictor.learning import PredictionStore


def test_outcome_probabilities_sum_to_one():
    pred = predict_scoreline(1.6, 1.1)
    total = pred.prob_home_win + pred.prob_draw + pred.prob_away_win
    assert abs(total - 1.0) < 1e-6


def test_stronger_attack_is_favoured():
    pred = predict_scoreline(2.2, 0.8)
    assert pred.prob_home_win > pred.prob_away_win
    assert pred.prob_home_win > pred.prob_draw


def test_equal_lambdas_are_symmetric():
    pred = predict_scoreline(1.4, 1.4)
    assert abs(pred.prob_home_win - pred.prob_away_win) < 1e-9


def test_full_forecast_runs_and_is_normalised():
    predictor = MatchPredictor(MockDataProvider())
    f = predictor.predict("Czech Republic", "South Korea")
    p = f.score
    assert abs(p.prob_home_win + p.prob_draw + p.prob_away_win - 1.0) < 1e-6
    assert f.predicted_winner in {"Czech Republic", "South Korea", "Draw"}
    assert 0.0 <= f.top_scorer.prob_to_score <= 1.0


def test_name_resolution_is_fuzzy():
    predictor = MatchPredictor(MockDataProvider())
    f = predictor.predict("korea", "czech republic")
    assert {f.team_a, f.team_b} == {"South Korea", "Czech Republic"}


def test_home_advantage_helps_host():
    predictor = MatchPredictor(MockDataProvider())
    neutral = predictor.predict("Japan", "Brazil")
    at_home = predictor.predict("Japan", "Brazil", host="Japan")
    assert at_home.score.prob_home_win > neutral.score.prob_home_win


def test_primary_and_alternative_are_scorelines_in_same_outcome():
    f = MatchPredictor(MockDataProvider()).predict("Brazil", "South Korea")
    # Both scorelines belong to the SAME (most likely) outcome category.
    assert f.conservative.region == f.alternative.region
    # They are two DIFFERENT scorelines, primary the more probable.
    assert f.conservative.score != f.alternative.score
    assert f.conservative.score_prob >= f.alternative.score_prob
    # Each scoreline is consistent with the outcome category.
    region = f.conservative.region
    for sc in (f.conservative.score, f.alternative.score):
        if region == "home":
            assert sc[0] > sc[1]
        elif region == "away":
            assert sc[0] < sc[1]
        else:
            assert sc[0] == sc[1]
    assert f.outcome_label in {"Home Win", "Draw", "Away Win"}


def test_top3_scorelines_and_coverage():
    f = MatchPredictor(MockDataProvider()).predict("Brazil", "South Korea")
    opts = f.scoreline_options
    assert len(opts) == 3
    # All within the same outcome region, strictly descending probability.
    assert len({s.region for s in opts}) == 1
    assert opts[0].score_prob >= opts[1].score_prob >= opts[2].score_prob
    # Distinct scorelines.
    assert len({s.score for s in opts}) == 3
    # Coverage equals the sum of the three scoreline probabilities.
    assert abs(f.displayed_coverage - sum(s.score_prob for s in opts)) < 1e-9
    assert f.displayed_coverage <= f.outcome_prob + 1e-9   # subset of the outcome


def test_upcoming_fixtures_are_suggested():
    fx = MockDataProvider().upcoming_fixtures()
    assert len(fx) > 0
    assert all(f.team_a and f.team_b and f.fixture_id for f in fx)


def test_feedback_loop_moves_corrections_and_predictions():
    with tempfile.TemporaryDirectory() as d:
        store = PredictionStore(path=f"{d}/store.json")
        predictor = MatchPredictor(MockDataProvider(), store=store)

        # Baseline prediction (no learning yet).
        before = predictor.predict("South Korea", "Japan", fixture_id="T1")
        store.save_prediction(before.to_snapshot())

        # Feed several results where Korea hugely outscores expectation.
        for i in range(4):
            store.save_prediction(
                predictor.predict("South Korea", "Japan",
                                  fixture_id=f"T{i}").to_snapshot())
            store.record_result(f"T{i}", 5, 0)

        corr = store.get_corrections("South Korea")
        assert corr["attack"] > 1.0          # learned that Korea scores more
        assert corr["n"] == 4

        after = predictor.predict("South Korea", "Japan", fixture_id="T9")
        assert after.score.lambda_a > before.score.lambda_a  # prediction shifted up
        assert after.corrections_applied


def test_evaluation_metrics_are_sane():
    with tempfile.TemporaryDirectory() as d:
        store = PredictionStore(path=f"{d}/store.json")
        predictor = MatchPredictor(MockDataProvider(), store=store)
        store.save_prediction(
            predictor.predict("Brazil", "Japan", fixture_id="E1").to_snapshot())
        ev = store.record_result("E1", 2, 0, scorers=["Vinicius Junior"])
        assert ev.actual_region == "home"
        assert 0.0 <= ev.brier <= 2.0
        assert ev.scorer_correct in (True, False)
        agg = store.aggregate_metrics()
        assert agg["n"] == 1


if __name__ == "__main__":
    # Lightweight runner if pytest isn't installed.
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
