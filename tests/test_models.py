"""Tests for the new modelling components: probs, Elo, Form, Ensemble,
xG/xA integration and opponent-adjusted strength.

Run:  py -m pytest tests/test_models.py   (or  py tests/test_models.py)
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldcup_predictor.data import MockDataProvider, Team, Player, MatchResult
from worldcup_predictor.model.probs import (expected_to_wdl, blend_wdl,
                                            confidence_from)
from worldcup_predictor.model.elo import EloModel
from worldcup_predictor.model import form as form_model
from worldcup_predictor.model import ensemble
from worldcup_predictor.model.strength import estimate_strength
from worldcup_predictor.engine import MatchPredictor
from worldcup_predictor.learning import PredictionStore


# ---- probs ---------------------------------------------------------------
def test_expected_to_wdl_sums_to_one_and_favours_stronger():
    h, d, a = expected_to_wdl(0.75, 200)
    assert abs(h + d + a - 1.0) < 1e-9
    assert h > a
    even = expected_to_wdl(0.5, 0)
    assert abs(even[0] - even[2]) < 1e-9          # symmetric when even


def test_blend_wdl_weights():
    blended = blend_wdl([(1.0, (0.8, 0.1, 0.1)), (1.0, (0.0, 0.2, 0.8))])
    assert abs(sum(blended) - 1.0) < 1e-9
    assert abs(blended[0] - 0.4) < 0.05           # average of 0.8 and 0.0


def test_confidence_thresholds():
    assert confidence_from(0.62, 0.2) == "High"
    assert confidence_from(0.45, 0.05) == "Medium"
    assert confidence_from(0.36, 0.02) == "Low"


# ---- Elo -----------------------------------------------------------------
def test_elo_winner_gains_rating_and_is_opponent_adjusted():
    elo = EloModel()
    elo.update("A", "B", 3, 0)
    assert elo.rating("A") > 1500 > elo.rating("B")
    # Beating a much weaker side moves you less than beating a peer.
    strong, weak = EloModel(), EloModel()
    strong.ratings["X"] = 1500; strong.ratings["Y"] = 1900   # Y much stronger
    weak.ratings["X"] = 1500; weak.ratings["Y"] = 1100       # Y much weaker
    before = 1500
    strong.update("X", "Y", 1, 0)   # X beats a strong side
    gain_vs_strong = strong.rating("X") - before
    weak.update("X", "Y", 1, 0)     # X beats a weak side
    gain_vs_weak = weak.rating("X") - before
    assert gain_vs_strong > gain_vs_weak


def test_elo_probs_favour_higher_rating():
    elo = EloModel()
    elo.ratings["A"] = 1800
    elo.ratings["B"] = 1400
    elo._games["A"] = elo._games["B"] = 5
    h, d, a = elo.outcome_probs("A", "B")
    assert h > a and abs(h + d + a - 1) < 1e-9


def test_elo_fits_from_history():
    elo = EloModel().fit(MockDataProvider().historical_matches())
    assert elo.has_rating("Brazil") and elo.has_rating("Japan")


# ---- Form ----------------------------------------------------------------
def test_form_model_rewards_better_recent_form():
    hot = Team("Hot", "HOT", recent_matches=[
        MatchResult("2026-01-01", "x", 3, 0), MatchResult("2026-02-01", "y", 2, 0),
        MatchResult("2026-03-01", "z", 4, 1)])
    cold = Team("Cold", "COL", recent_matches=[
        MatchResult("2026-01-01", "x", 0, 3), MatchResult("2026-02-01", "y", 0, 2),
        MatchResult("2026-03-01", "z", 1, 4)])
    h, d, a = form_model.outcome_probs(hot, cold)
    assert h > a


# ---- Ensemble + auto-weighting ------------------------------------------
def test_ensemble_combine_normalises_and_drops_missing():
    comps = {"dixon_coles": (0.5, 0.3, 0.2), "form": (0.3, 0.3, 0.4)}
    blended, eff = ensemble.combine(comps, ensemble.equal_weights())
    assert abs(sum(blended) - 1.0) < 1e-9
    assert "elo" not in eff                       # missing model dropped
    assert abs(sum(eff.values()) - 1.0) < 1e-9


def test_auto_weights_reward_lower_logloss():
    perf = {
        "dixon_coles": {"sum_logloss": 10.0, "n": 10},
        "elo": {"sum_logloss": 20.0, "n": 10},      # worse
        "form": {"sum_logloss": 10.0, "n": 10},
    }
    w = ensemble.auto_weights(perf)
    assert w["elo"] < w["dixon_coles"]
    assert abs(sum(w.values()) - 1.0) < 1e-9
    # Warm-up: not enough data -> fall back to the tuned default weights.
    assert ensemble.auto_weights({"dixon_coles": {"sum_logloss": 1, "n": 1}}) \
        == ensemble.default_weights()


# ---- xG / xA integration -------------------------------------------------
def test_xg_blend_changes_strength_estimate():
    base = [MatchResult("2026-01-01", "x", 4, 0),  # fluke big win, low xG
            MatchResult("2026-02-01", "y", 4, 0, xg_for=1.5, xg_against=1.5)]
    no_xg = Team("NoXG", "NOX", recent_matches=[base[0]])
    with_xg = Team("XG", "XG", recent_matches=[base[1]])
    s_noxg = estimate_strength(no_xg, 1.4)
    s_xg = estimate_strength(with_xg, 1.4)
    # xG drags the inflated 4-0 attack rating down toward reality.
    assert s_xg.attack < s_noxg.attack


def test_opponent_adjustment_rewards_scoring_vs_strong_defence():
    matches = [MatchResult("2026-01-01", "StrongD", 2, 0)]
    team = Team("T", "T", recent_matches=matches)
    # StrongD concedes little -> defence multiplier < 1.
    plain = estimate_strength(team, 1.4)
    adjusted = estimate_strength(team, 1.4, opp_lookup={"StrongD": (1.0, 0.6)})
    assert adjusted.attack > plain.attack


# ---- Engine integration --------------------------------------------------
def test_engine_exposes_ensemble_components():
    f = MatchPredictor(MockDataProvider()).predict("Brazil", "Japan")
    assert set(f.components) == {"dixon_coles", "elo", "form"}
    assert abs(f.prob_home + f.prob_draw + f.prob_away - 1.0) < 1e-6
    assert abs(sum(f.ensemble_weights.values()) - 1.0) < 1e-6
    assert f.confidence in {"High", "Medium", "Low"}


def test_store_learns_model_weights_from_results():
    with tempfile.TemporaryDirectory() as d:
        store = PredictionStore(path=f"{d}/s.json")
        predictor = MatchPredictor(MockDataProvider(), store=store)
        # Record enough results to leave the warm-up and compute model perf.
        for i in range(10):
            store.save_prediction(
                predictor.predict("Brazil", "Japan", fixture_id=f"B{i}").to_snapshot())
            store.record_result(f"B{i}", 2, 0)
        comp = store.model_comparison()
        assert any(r["model"] == "ensemble" for r in comp)
        w = store.get_model_weights()
        assert abs(sum(w.values()) - 1.0) < 1e-6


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
