"""Tests for the pure UI helper functions (no Streamlit needed).

Run:  py -m pytest tests/test_ui_helpers.py   (or  py tests/test_ui_helpers.py)
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldcup_predictor import ui_helpers as ui
from worldcup_predictor.data import MockDataProvider
from worldcup_predictor.data.errors import (RateLimitError, NetworkError,
                                            TeamNotFoundError, PlayerDataUnavailable,
                                            MatchNotFinishedError)
from worldcup_predictor.engine import MatchPredictor
from worldcup_predictor.learning import PredictionStore


def test_confidence_levels():
    assert ui.confidence_level(0.62, 0.20)["label"] == "High"
    assert ui.confidence_level(0.45, 0.05)["label"] == "Medium"
    assert ui.confidence_level(0.36, 0.03)["label"] == "Low"


def test_friendly_error_covers_all_required_cases():
    assert "rate limit" in ui.friendly_error(RateLimitError("x")).lower()
    assert "network" in ui.friendly_error(NetworkError("x")).lower()
    assert "not found" in ui.friendly_error(TeamNotFoundError("Atlantis")).lower()
    assert "player data" in ui.friendly_error(PlayerDataUnavailable("x")).lower()
    assert "isn't finished" in ui.friendly_error(MatchNotFinishedError("PST"))
    # Generic fallback still returns a string.
    assert isinstance(ui.friendly_error(ValueError("boom")), str)


def test_source_warning_detects_fallback():
    assert ui.source_warning("mock (fallback: no API key set)") is not None
    assert ui.source_warning("api-football (host, season 2026)") is None
    assert ui.source_warning("mock") is None


def test_forecast_to_view_shape():
    f = MatchPredictor(MockDataProvider()).predict("Brazil", "Japan",
                                                   fixture_id="V1")
    view = ui.forecast_to_view(f)
    assert view["match"] == "Brazil vs Japan"
    assert 0.0 <= view["prob_a"] <= 1.0
    assert "outcome" in view["conservative"] and "score" in view["alternative"]
    assert view["top_scorer"]["name"]
    assert view["confidence"]["label"] in {"High", "Medium", "Low"}
    assert len(view["scorer_board"]) >= 1


def test_fixtures_to_rows():
    rows = ui.fixtures_to_rows(MockDataProvider().upcoming_fixtures())
    assert rows and all({"id", "label", "team_a", "team_b"} <= set(r) for r in rows)


def test_history_and_evaluation_views():
    with tempfile.TemporaryDirectory() as d:
        store = PredictionStore(path=f"{d}/store.json")
        predictor = MatchPredictor(MockDataProvider(), store=store)
        store.save_prediction(
            predictor.predict("Brazil", "Japan", fixture_id="H1").to_snapshot())

        # Before result: history row is pending.
        rows = ui.history_rows(store)
        assert rows[0]["result"] == "⏳ pending"

        ev = store.record_result("H1", 2, 0, scorers=["Vinicius Junior"])
        view = ui.evaluation_to_view(ev)
        assert view["actual_score"] == "2-0"
        assert isinstance(view["either_correct"], bool)

        rows2 = ui.history_rows(store)
        assert rows2[0]["actual"] == "2-0"
        assert rows2[0]["result"] != "⏳ pending"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
