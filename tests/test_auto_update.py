"""Tests for the automatic post-match update workflow."""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldcup_predictor.data.csv_provider import CSVHistoricalProvider
from worldcup_predictor.engine import MatchPredictor
from worldcup_predictor.learning import PredictionStore, auto_evaluate

_COMPLETED = """date,home_team,away_team,home_score,away_score,tournament,city,country,neutral
2023-01-01,Atlantis,Wakanda,2,1,Friendly,X,X,FALSE
2023-06-01,Wakanda,Atlantis,0,3,Friendly,X,X,FALSE
2024-01-01,Atlantis,Genovia,1,1,Friendly,X,X,FALSE
2024-06-01,Wakanda,Genovia,2,0,Friendly,X,X,FALSE
"""
_UPCOMING_ROW = "2026-07-01,Atlantis,Wakanda,NA,NA,FIFA World Cup,X,X,TRUE\n"
_PLAYED_ROW = "2026-07-01,Atlantis,Wakanda,2,0,FIFA World Cup,X,X,TRUE\n"


def _write(path, body):
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)


def test_auto_update_evaluates_when_fixture_completes():
    d = tempfile.mkdtemp()
    rp = os.path.join(d, "results.csv")
    store = PredictionStore(path=os.path.join(d, "store.json"))

    # 1) Fixture is upcoming (NA score): predict + store it.
    _write(rp, _COMPLETED + _UPCOMING_ROW)
    prov = CSVHistoricalProvider(rp)
    fx = next(f for f in prov.upcoming_fixtures() if f.team_a == "Atlantis")
    store.save_prediction(
        MatchPredictor(prov, store=store).predict(
            fx.team_a, fx.team_b, fixture_id=fx.fixture_id).to_snapshot())

    # Nothing to evaluate yet — the match hasn't been played.
    s1 = auto_evaluate(prov, store)
    assert s1["n_evaluated"] == 0 and s1["n_pending"] == 1

    # 2) The match is played -> dataset row now has a score. Rebuild + update.
    _write(rp, _COMPLETED + _PLAYED_ROW)
    prov2 = CSVHistoricalProvider(rp)
    s2 = auto_evaluate(prov2, store)
    assert s2["n_evaluated"] == 1
    assert s2["evaluated"][0]["score"] == "2-0"
    assert s2["metrics"]["n"] == 1
    # Running again is idempotent (already evaluated).
    assert auto_evaluate(prov2, store)["n_evaluated"] == 0


def test_get_result_raises_when_not_played():
    from worldcup_predictor.data.errors import MatchNotFinishedError
    d = tempfile.mkdtemp()
    rp = os.path.join(d, "results.csv")
    _write(rp, _COMPLETED + _UPCOMING_ROW)
    prov = CSVHistoricalProvider(rp)
    try:
        prov.get_result("2026-07-01_Atlantis_Wakanda", "Atlantis", "Wakanda")
        assert False, "expected MatchNotFinishedError"
    except MatchNotFinishedError:
        pass
    # A completed historical match resolves fine.
    res = prov.get_result("2023-01-01_Atlantis_Wakanda", "Atlantis", "Wakanda")
    assert (res.goals_a, res.goals_b) == (2, 1)


def test_store_export_import_roundtrip():
    d = tempfile.mkdtemp()
    s = PredictionStore(path=os.path.join(d, "s.json"))
    s.data["corrections"]["Atlantis"] = {"attack": 1.2, "defence": 0.9, "n": 3}
    blob = s.export_str()
    s2 = PredictionStore(path=os.path.join(d, "s2.json"))
    s2.import_str(blob)
    assert s2.get_corrections("Atlantis")["attack"] == 1.2
    # Defaults are present after import (no KeyErrors downstream).
    assert "calibration_data" in s2.data and "model_performance" in s2.data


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
