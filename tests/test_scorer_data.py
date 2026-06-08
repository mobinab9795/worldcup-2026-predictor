"""Tests for real goal-scorer prediction (scoring_weight path, CSV profiles,
confidence, and the scorer backtest). Uses a small temp CSV pair so it runs
offline with no dependency on the downloaded dataset.

Run:  py -m pytest tests/test_scorer_data.py   (or  py tests/test_scorer_data.py)
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldcup_predictor.data import Team, Player
from worldcup_predictor.data.csv_provider import CSVHistoricalProvider
from worldcup_predictor.model.scorer import rank_scorers, scorer_confidence
from worldcup_predictor.analysis.scorer_backtest import backtest_scorers


_RESULTS = """date,home_team,away_team,home_score,away_score,tournament,city,country,neutral
2023-01-01,Atlantis,Wakanda,2,1,Friendly,X,X,FALSE
2023-06-01,Wakanda,Atlantis,0,3,Friendly,X,X,FALSE
2024-01-01,Atlantis,Wakanda,1,1,FIFA World Cup,X,X,TRUE
2024-06-01,Atlantis,Genovia,4,0,Friendly,X,X,FALSE
2026-07-01,Atlantis,Wakanda,NA,NA,FIFA World Cup,X,X,TRUE
"""

# Striker scores often & recently; Veteran scored a lot long ago; Penny takes pens.
_GOALS = """date,home_team,away_team,team,scorer,minute,own_goal,penalty
2023-01-01,Atlantis,Wakanda,Atlantis,Striker,10,FALSE,FALSE
2023-01-01,Atlantis,Wakanda,Atlantis,Veteran,20,FALSE,FALSE
2023-06-01,Wakanda,Atlantis,Atlantis,Striker,30,FALSE,FALSE
2024-01-01,Atlantis,Wakanda,Atlantis,Striker,40,FALSE,FALSE
2024-06-01,Atlantis,Genovia,Atlantis,Striker,50,FALSE,FALSE
2024-06-01,Atlantis,Genovia,Atlantis,Penny,60,FALSE,TRUE
2024-06-01,Atlantis,Genovia,Atlantis,Penny,70,FALSE,TRUE
2024-06-01,Atlantis,Genovia,Atlantis,Veteran,80,FALSE,FALSE
2023-06-01,Wakanda,Atlantis,Wakanda,OwnGoalGuy,85,TRUE,FALSE
"""


def _provider():
    d = tempfile.mkdtemp()
    rp = os.path.join(d, "results.csv")
    gp = os.path.join(d, "goalscorers.csv")
    with open(rp, "w", encoding="utf-8") as f:
        f.write(_RESULTS)
    with open(gp, "w", encoding="utf-8") as f:
        f.write(_GOALS)
    return CSVHistoricalProvider(rp)


def test_scoring_weight_overrides_rate_path():
    # A player with scoring_weight but no minutes still gets ranked.
    team = Team("T", "T", squad=[
        Player("A", "", goals=5, matches=0, minutes=0, scoring_weight=5.0),
        Player("B", "", goals=1, matches=0, minutes=0, scoring_weight=1.0)])
    ranked = rank_scorers(team, 1.5)
    assert ranked[0].player == "A"
    assert ranked[0].prob_to_score > ranked[1].prob_to_score


def test_csv_provider_loads_scorers_and_excludes_own_goals():
    p = _provider()
    assert p.has_scorer_data
    squad = p.build_squad("Atlantis")
    names = {pl.name for pl in squad}
    assert "Striker" in names and "OwnGoalGuy" not in names   # own goal excluded
    striker = next(pl for pl in squad if pl.name == "Striker")
    assert striker.goals == 4
    penny = next(pl for pl in squad if pl.name == "Penny")
    assert penny.is_penalty_taker


def test_recency_weighting_ranks_recent_scorer_above_old_one():
    p = _provider()
    squad = p.build_squad("Atlantis")
    # Striker (frequent + recent) should outrank Veteran (older goals).
    order = [pl.name for pl in squad]
    assert order.index("Striker") < order.index("Veteran")


def test_as_of_profile_excludes_future_goals():
    p = _provider()
    # Before 2024 Striker had 3 goals (2023-01, 2023-06, ... actually 2 in 2023).
    early = p.build_squad("Atlantis", before_date="2024-01-01")
    striker_early = next(pl for pl in early if pl.name == "Striker")
    full = p.build_squad("Atlantis")
    striker_full = next(pl for pl in full if pl.name == "Striker")
    assert striker_early.goals < striker_full.goals     # future goals excluded


def test_scorer_confidence_levels():
    board = rank_scorers(Team("T", "T", squad=[
        Player("A", "", 30, 0, 0, scoring_weight=30.0),
        Player("B", "", 3, 0, 0, scoring_weight=3.0)]), 1.6)
    assert scorer_confidence(board, total_records=50) in {"High", "Medium"}
    assert scorer_confidence(board, total_records=3) == "Low"   # too few records
    assert scorer_confidence([], total_records=100) == "Low"


def test_scorer_backtest_runs():
    p = _provider()
    r = backtest_scorers(p, limit=50)
    assert r.n_matches >= 1
    assert 0.0 <= r.top1_hit_rate <= 1.0
    assert 0.0 <= r.top3_hit_rate <= 1.0


def test_csv_odds_loading_and_market_attach():
    import os as _os
    from worldcup_predictor.engine import MatchPredictor
    d = tempfile.mkdtemp()
    rp = _os.path.join(d, "results.csv")
    op = _os.path.join(d, "odds.csv")
    with open(rp, "w", encoding="utf-8") as f:
        f.write(_RESULTS)
    with open(op, "w", encoding="utf-8") as f:
        f.write("date,home_team,away_team,home_odds,draw_odds,away_odds,bookmaker\n"
                "2026-07-01,Atlantis,Wakanda,1.80,3.50,4.50,test\n")
    prov = CSVHistoricalProvider(rp)
    assert prov.has_odds
    fid = prov._fixture_id("2026-07-01", "Atlantis", "Wakanda")
    odds = prov.get_odds(fid)
    assert odds is not None and odds.home == 1.80
    # Engine attaches de-vigged market probabilities (sum to 1).
    f = MatchPredictor(prov).predict("Atlantis", "Wakanda", fixture_id=fid)
    assert f.market is not None
    assert abs(sum(f.market["implied"]) - 1.0) < 1e-9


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
