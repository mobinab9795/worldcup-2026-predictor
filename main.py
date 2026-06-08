"""World Cup 2026 Match Prediction Bot - command-line interface.

The bot suggests upcoming fixtures so you don't have to type team names,
gives TWO predictions per match (a conservative call and an uncertainty-aware
alternative), and learns from results you feed back in.

Usage:
    py main.py                              # suggest fixtures, pick one, predict
    py main.py fixtures                     # list upcoming fixtures
    py main.py predict "Brazil" "Japan"     # ad-hoc prediction
    py main.py predict --host Brazil "Brazil" "France"
    py main.py result WC26-G-02 3 1         # record a played match -> evaluate + learn
    py main.py result WC26-G-02 3 1 --scorers "Vinicius Junior, Raphinha"
    py main.py report                       # accuracy + learned corrections so far
    py main.py teams                         # list known teams

Data source (mock by default, real API when configured):
    py main.py --source mock predict "Brazil" "Japan"
    py main.py --source api fixtures                 # live upcoming fixtures
    py main.py --source api result 12345 --fetch     # pull real final score + scorers
    py main.py --source auto ...                      # api if a key is set, else mock

The prediction is PROBABILISTIC - it reports the chance of each outcome,
it does not claim to know what will happen.
"""

from __future__ import annotations

import argparse
import sys
import textwrap

from worldcup_predictor.config import build_provider
from worldcup_predictor.data.errors import (ProviderError, RateLimitError,
                                            TeamNotFoundError, MatchNotFinishedError)
from worldcup_predictor.engine import MatchPredictor, MatchForecast
from worldcup_predictor.learning import PredictionStore


def format_forecast(f: MatchForecast) -> str:
    c, a = f.conservative, f.alternative
    L = []
    L.append("=" * 64)
    L.append(f"Match:                 {f.team_a} vs {f.team_b}"
             + (f"   (fixture {f.fixture_id})" if f.fixture_id else ""))
    L.append(f"Predicted Winner:      {f.predicted_winner}   "
             f"(confidence: {f.confidence})")
    cal_tag = "calibrated" if f.calibrated else "uncalibrated"
    L.append(f"90-min probabilities ({cal_tag}):")
    L.append(f"{f.team_a} Win Probability:".ljust(25) + f"{f.prob_home*100:5.1f}%")
    L.append("Draw Probability:".ljust(25) + f"{f.prob_draw*100:5.1f}%")
    L.append(f"{f.team_b} Win Probability:".ljust(25) + f"{f.prob_away*100:5.1f}%")
    if f.market:
        mh, md, ma = f.market["implied"]
        L.append(f"Bookmaker implied (benchmark): {mh*100:.0f}/{md*100:.0f}/"
                 f"{ma*100:.0f}%  ({f.market['bookmaker']})")
    L.append("")
    L.append("--- Ensemble breakdown (home/draw/away %) --------------------")
    for name in ("dixon_coles", "elo", "form"):
        if name in f.components:
            h, d, a2 = f.components[name]
            w = f.ensemble_weights.get(name, 0.0)
            L.append(f"  {name.replace('_','-'):<12} {h*100:4.0f} / {d*100:4.0f} "
                     f"/ {a2*100:4.0f}   (weight {w*100:.0f}%)")
    L.append("")
    L.append(f"Most likely outcome:   {f.outcome_label} ({f.outcome_prob*100:.0f}%)")
    L.append("--- Top 3 scorelines (within the most likely outcome) --------")
    labels = ["Primary:       ", "Alternative #1:", "Alternative #2:"]
    for lab, s in zip(labels, f.scoreline_options[:3]):
        L.append(f"  {lab} {f.team_a} {s.score[0]}-{s.score[1]} {f.team_b}"
                 f"    (P = {s.score_prob*100:.1f}%)")
    L.append(f"  Displayed scoreline coverage: {f.displayed_coverage*100:.1f}%")
    if f.knockout:
        k = f.knockout
        L.append("")
        L.append("--- Knockout projection (90' draw -> ET -> penalties) --------")
        L.append(f"  Team to advance:   {k.team_to_advance}  "
                 f"({k.advance_prob*100:.0f}%)")
        L.append(f"  Goes to extra time: {k.extra_time_prob*100:.0f}%   "
                 f"penalty shootout: {k.shootout_prob*100:.0f}%")
        L.append(f"  Advance: {f.team_a} {k.prob_a_advance*100:.0f}% / "
                 f"{f.team_b} {k.prob_b_advance*100:.0f}%")
    L.append("")
    if f.top_scorer.player == "(no player data)":
        L.append("Likely Goal Scorer:    not available (insufficient player data)")
    else:
        L.append(f"Likely Goal Scorer:    {f.top_scorer.player} "
                 f"({f.top_scorer.team}, ~{f.top_scorer.percent:.0f}% to score)  "
                 f"[confidence: {f.scorer_confidence}]")
        if f.corrections_applied:
            L.append("                       (expected goals adjusted by learned feedback)")
        L.append("Top 3 likely scorers:")
        for s in f.scorer_board[:3]:
            pk = " [PK]" if s.is_penalty_taker else ""
            hg = f"  ({s.historical_goals} career goals)" if s.historical_goals else ""
            L.append(f"   {s.player:<22} {s.team:<16} {s.percent:4.1f}%{pk}{hg}")
    L.append("")
    L.append("Explanation:")
    L.append(textwrap.fill(f.explanation, width=72))
    L.append("")
    if f.data_quality_warnings:
        L.append("")
        L.append("Data-quality warnings:")
        for w in f.data_quality_warnings:
            L.append(textwrap.fill(w, width=70, initial_indent="  ! ",
                                   subsequent_indent="    "))
    L.append("")
    if f.updated_at:
        L.append(f"Last updated: {f.updated_at}")
    L.append(textwrap.fill(
        "NOTE: These are probabilities, not guarantees. The conservative call "
        "is merely more likely; the alternative is there precisely because "
        "football is high-variance. Even the single most likely exact score "
        "usually has well under a 1-in-4 chance.", width=72))
    L.append("=" * 64)
    return "\n".join(L)


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def cmd_fixtures(provider, _store, _args):
    fixtures = provider.upcoming_fixtures()
    if not fixtures:
        print("No upcoming fixtures available.")
        return 0
    print("Upcoming fixtures:")
    for i, fx in enumerate(fixtures, 1):
        print(f"  [{i}] {fx.label()}")
    return 0


def _predict_and_show(predictor, store, team_a, team_b, host, fixture_id,
                      save=True, knockout=False):
    forecast = predictor.predict(team_a, team_b, host=host,
                                 fixture_id=fixture_id, knockout=knockout)
    if save and store is not None:
        store.save_prediction(forecast.to_snapshot())
    print(format_forecast(forecast))
    if save and store is not None and forecast.fixture_id:
        print(f"\nPrediction stored. After the match, run:\n"
              f"  py main.py result {forecast.fixture_id} <goalsA> <goalsB> "
              f"[--scorers \"Name, ...\"]")
    return forecast


def cmd_interactive(provider, store, predictor):
    """Default flow: suggest fixtures, let the user pick one, predict it."""
    fixtures = provider.upcoming_fixtures()
    print("World Cup 2026 Match Predictor")
    if fixtures:
        print("\nSuggested upcoming fixtures:")
        for i, fx in enumerate(fixtures, 1):
            print(f"  [{i}] {fx.label()}")
        print("  [0] Enter teams manually")
        choice = input("\nSelect a fixture number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(fixtures):
            fx = fixtures[int(choice) - 1]
            _predict_and_show(predictor, store, fx.team_a, fx.team_b,
                              fx.host, fx.fixture_id, knockout=fx.is_knockout)
            return 0
    # Manual fallback.
    print("Known teams:", ", ".join(provider.list_teams()))
    team_a = input("Team A: ").strip()
    team_b = input("Team B: ").strip()
    try:
        _predict_and_show(predictor, store, team_a, team_b, None,
                          f"{team_a}__{team_b}")
    except KeyError as e:
        print(f"Error: {e}")
        return 1
    return 0


def cmd_predict(provider, store, predictor, args):
    fixture_id = args.fixture_id or f"{args.team_a}__{args.team_b}"
    try:
        _predict_and_show(predictor, store, args.team_a, args.team_b,
                          args.host, fixture_id, save=not args.no_store,
                          knockout=args.knockout)
    except TeamNotFoundError as e:
        print(f"Team not found: {e}. Try 'py main.py teams' or check the spelling.")
        return 1
    except KeyError as e:
        print(f"Error: {e}\nUse 'py main.py teams' to see available teams.")
        return 1
    except RateLimitError as e:
        print(f"API rate limit hit: {e}\nTry again later or use --source mock.")
        return 1
    except ProviderError as e:
        print(f"Data source error: {e}\nTip: fall back with --source mock.")
        return 1
    return 0


def cmd_result(provider, store, predictor, args):
    goals_a, goals_b = args.goals_a, args.goals_b
    scorers = None
    if args.scorers:
        scorers = [s.strip() for s in args.scorers.split(",") if s.strip()]

    # --fetch: pull the real final score + scorers from the data provider.
    if args.fetch:
        snap = store.get_prediction(args.fixture_id)
        ta = snap.get("team_a") if snap else None
        tb = snap.get("team_b") if snap else None
        try:
            res = provider.get_result(args.fixture_id, ta, tb)
        except MatchNotFinishedError as e:
            print(f"Cannot evaluate yet: {e}")
            return 1
        except NotImplementedError:
            print("This data source can't fetch results. Pass the score manually, "
                  "e.g. 'result <id> 2 1', or use --source api.")
            return 1
        except RateLimitError as e:
            print(f"API rate limit hit: {e}\nTry again later.")
            return 1
        except ProviderError as e:
            print(f"Data source error fetching result: {e}")
            return 1
        goals_a, goals_b = res.goals_a, res.goals_b
        if scorers is None and res.scorers:
            scorers = res.scorers
        print(f"Fetched final result from source: {goals_a}-{goals_b} "
              f"(status {res.status}); scorers: {', '.join(scorers or []) or 'n/a'}")

    if goals_a is None or goals_b is None:
        print("Provide the score (e.g. 'result <id> 2 1') or use --fetch with "
              "--source api to pull it automatically.")
        return 1

    try:
        ev = store.record_result(args.fixture_id, goals_a, goals_b, scorers)
    except KeyError as e:
        print(f"Error: {e}")
        return 1

    print("=" * 64)
    print(f"Result recorded: {ev.team_a} {ev.actual_score[0]}-"
          f"{ev.actual_score[1]} {ev.team_b}  ({ev.actual_region} win)")
    print("-" * 64)
    print(f"  Conservative outcome correct : {ev.conservative_outcome_correct}")
    print(f"  Alternative outcome correct  : {ev.alternative_outcome_correct}")
    print(f"  Either prediction correct    : {ev.either_outcome_correct}")
    print(f"  Exact score correct          : {ev.conservative_score_correct}")
    print(f"  Brier score (lower=better)   : {ev.brier:.3f}")
    print(f"  Log loss (lower=better)      : {ev.log_loss:.3f}")
    print(f"  Goal MAE                     : {ev.goal_mae:.2f}")
    if ev.scorer_correct is not None:
        print(f"  Predicted scorer scored      : {ev.scorer_correct}")
    print("-" * 64)
    print("Feedback applied: per-team attack/defence corrections updated.")
    print("Future predictions for these teams will reflect this result.")
    print("=" * 64)
    return 0


def cmd_report(provider, store, _args):
    m = store.aggregate_metrics()
    print("=" * 64)
    print("PREDICTION PERFORMANCE REPORT")
    print("-" * 64)
    if m["n"] == 0:
        print("No matches evaluated yet. Record results with 'py main.py result ...'.")
        print("=" * 64)
        return 0
    print(f"  Matches evaluated              : {m['n']}")
    print(f"  Conservative outcome accuracy  : {m['conservative_outcome_accuracy']*100:.0f}%")
    print(f"  Alternative outcome accuracy   : {m['alternative_outcome_accuracy']*100:.0f}%")
    print(f"  Either-prediction accuracy     : {m['either_outcome_accuracy']*100:.0f}%")
    print(f"  Exact-score accuracy           : {m['exact_score_accuracy']*100:.0f}%")
    print(f"  Mean Brier score (lower=better): {m['mean_brier']:.3f}")
    print(f"  Mean log loss   (lower=better) : {m['mean_log_loss']:.3f}")
    print(f"  Mean goal MAE                  : {m['mean_goal_mae']:.2f}")
    if m["scorer_accuracy"] is not None:
        print(f"  Goal-scorer hit rate           : {m['scorer_accuracy']*100:.0f}%")
    corr = store.all_corrections()
    if corr:
        print("-" * 64)
        print("Learned per-team corrections (1.00 = no change):")
        for team, c in sorted(corr.items()):
            print(f"   {team:<18} attack x{c['attack']:.2f}  "
                  f"defence x{c['defence']:.2f}   ({c.get('n',0)} matches)")
    comp = store.model_comparison()
    if comp:
        print("-" * 64)
        print("Model comparison on recorded results (sorted by log-loss):")
        for r in comp:
            print(f"   {r['model']:<12} acc {r['accuracy']*100:3.0f}%  "
                  f"log-loss {r['mean_log_loss']:.3f}  Brier {r['mean_brier']:.3f}  "
                  f"(n={r['n']})")
        w = store.get_model_weights()
        print("   learned ensemble weights: "
              + ", ".join(f"{k}={v*100:.0f}%" for k, v in w.items()))
    print("=" * 64)
    return 0


def cmd_backtest(provider, _store, _args):
    from worldcup_predictor.analysis import backtest
    r = backtest(provider)
    print("=" * 64)
    print(f"BACKTEST  ({r.n} historical matches"
          + (f", {r.skipped} skipped" if r.skipped else "") + ")")
    if r.n == 0:
        print("No historical matches among known teams to backtest.")
        print("(The API provider supplies none by default; use --source mock.)")
        print("=" * 64)
        return 0
    print("-" * 64)
    print("Model comparison (sorted by log-loss; lower is better):")
    print(f"   {'model':<12} {'acc':>5} {'log-loss':>9} {'Brier':>7}")
    for row in r.comparison:
        print(f"   {row['model']:<12} {row['accuracy']*100:4.0f}% "
              f"{row['mean_log_loss']:9.3f} {row['mean_brier']:7.3f}")
    print("-" * 64)
    cal = r.calibration
    print(f"Ensemble calibration: ECE={cal['ece']:.3f}  "
          f"Brier={cal['mean_brier']:.3f}  log-loss={cal['mean_log_loss']:.3f}")
    print("  (ECE = avg gap between stated probability and observed frequency)")
    print("Reliability (predicted -> observed):")
    for b in cal["bins"]:
        if b["count"]:
            print(f"   {b['lo']*100:3.0f}-{b['hi']*100:3.0f}%  "
                  f"predicted {b['mean_pred']*100:4.0f}%  "
                  f"observed {b['obs_freq']*100:4.0f}%  (n={b['count']})")
    print("-" * 64)
    cc = r.calibration_comparison
    if cc and cc.get("n"):
        print(f"Calibration raw vs applied (temperature {cc['temperature']:.2f}):")
        print(f"   {'metric':<10}{'raw':>9}{'calibrated':>13}")
        for key, label in (("ece", "ECE"), ("brier", "Brier"), ("log_loss", "LogLoss")):
            print(f"   {label:<10}{cc['raw'][key]:>9.3f}{cc['calibrated'][key]:>13.3f}")
        print("-" * 64)
    print("Confidence reliability (accuracy should rise High > Med > Low):")
    for c in r.confidence:
        print(f"   {c['confidence']:<7} accuracy {c['accuracy']*100:3.0f}%  (n={c['count']})")
    print("-" * 64)
    print("Recommended ensemble weights from this backtest: "
          + ", ".join(f"{k}={v*100:.0f}%" for k, v in r.recommended_weights.items()))
    print("=" * 64)
    return 0


def cmd_calibrate(provider, store, _args):
    """Fit probability calibration on recorded results; show raw vs calibrated."""
    m = store.calibration_metrics()
    print("=" * 64)
    print("PROBABILITY CALIBRATION")
    print("-" * 64)
    if m["n"] == 0:
        print("No recorded results yet. Record match results first "
              "('py main.py result ...'), then calibrate.")
        print("=" * 64)
        return 0
    print(f"  Records: {m['n']}   fitted: {m['fitted']}   "
          f"temperature: {m['temperature']:.2f}")
    if not m["fitted"]:
        print(f"  Need >= {10} results to calibrate; collecting more.")
    print(f"  {'metric':<10}{'raw':>10}{'calibrated':>14}")
    for key, label in (("ece", "ECE"), ("brier", "Brier"), ("log_loss", "LogLoss")):
        print(f"  {label:<10}{m['raw'][key]:>10.3f}{m['calibrated'][key]:>14.3f}")
    print("  (lower is better; calibration is applied automatically to live "
          "predictions once fitted)")
    print("=" * 64)
    return 0


def cmd_tune(provider, store, _args):
    """Optimise ensemble weights against backtest log-loss and persist them."""
    from worldcup_predictor.analysis import optimize_ensemble_weights
    res = optimize_ensemble_weights(provider)
    print("=" * 64)
    print("ENSEMBLE WEIGHT OPTIMISATION (minimising log-loss)")
    print("-" * 64)
    if res.get("n", 0) == 0:
        print("No historical matches to tune on (try --source mock).")
        print("=" * 64)
        return 0
    print(f"  Backtest matches: {res['n']}  (shrink toward equal: "
          f"{res['shrink']*100:.0f}% data trust)")
    print(f"  Log-loss  equal-weights : {res['baseline_log_loss']:.4f}")
    print(f"  Log-loss  raw optimum   : {res['raw_log_loss']:.4f}  "
          "(overfits small samples)")
    print(f"  Log-loss  regularised   : {res['tuned_log_loss']:.4f}  "
          f"(improvement {res['improvement']:+.4f})")
    print("  Saved (regularised) weights: "
          + ", ".join(f"{k}={v*100:.0f}%" for k, v in res["weights"].items()))
    store.set_tuned_weights(res["weights"])
    print("  -> live predictions now use these weights.")
    print("=" * 64)
    return 0


def cmd_scorer_backtest(provider, _store, _args):
    """Walk-forward backtest of goal-scorer predictions vs a career baseline."""
    from worldcup_predictor.analysis import backtest_scorers
    if not getattr(provider, "has_scorer_data", False):
        print("This data source has no goal-scorer records. Use '--source csv' "
              "with datasets/goalscorers.csv present.")
        return 1
    r = backtest_scorers(provider, limit=600)
    print("=" * 64)
    print(f"GOAL-SCORER BACKTEST  ({r.n_matches} matches, {r.skipped} skipped)")
    print("-" * 64)
    if r.n_matches == 0:
        print("Not enough scorer history to backtest.")
        print("=" * 64)
        return 0
    print("  (hit = a player we predicted actually scored in the match)")
    print(f"  {'':<22}{'top-1':>8}{'top-3':>8}")
    print(f"  {'Recency-weighted model':<22}{r.top1_hit_rate*100:7.0f}%{r.top3_hit_rate*100:7.0f}%")
    print(f"  {'Career-totals baseline':<22}{r.baseline_top1*100:7.0f}%{r.baseline_top3*100:7.0f}%")
    print("-" * 64)
    print("  Recency weighting + form should beat the career-totals baseline.")
    print("=" * 64)
    return 0


def cmd_update(provider, store, _args):
    """Auto-evaluate stored predictions whose fixtures are now completed."""
    from worldcup_predictor.learning import auto_evaluate
    summary = auto_evaluate(provider, store)
    print("=" * 64)
    print("AUTO-UPDATE FROM LATEST RESULTS")
    print("-" * 64)
    if summary["n_evaluated"] == 0:
        print(f"No predicted fixtures have new results yet "
              f"({summary['n_pending']} pending, {summary['n_errors']} errors).")
        print("Tip: refresh the dataset first, e.g.")
        print("  curl -o datasets/results.csv https://raw.githubusercontent.com/"
              "martj42/international_results/master/results.csv")
        print("=" * 64)
        return 0
    print(f"Evaluated {summary['n_evaluated']} newly completed match(es) "
          f"({summary['n_pending']} pending):")
    for r in summary["evaluated"]:
        print(f"  {r['match']:<34} {r['score']:<6} outcome={r['outcome_correct']} "
              f"exact={r['exact_score_correct']} Brier={r['brier']:.2f}")
    m = summary["metrics"]
    print("-" * 64)
    print(f"  Outcome accuracy {m['conservative_outcome_accuracy']*100:.0f}%  "
          f"Brier {m['mean_brier']:.3f}  log-loss {m['mean_log_loss']:.3f}  "
          f"(n={m['n']})")
    print("=" * 64)
    return 0


def cmd_teams(provider, _store, _args):
    print("Teams available in the sample dataset:")
    for name in provider.list_teams():
        print(f"  - {name}")
    return 0


# --------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description="World Cup 2026 match prediction bot (probabilistic, self-learning).")
    p.add_argument("--source", choices=["mock", "api", "auto", "csv"],
                   help="Data source: mock | api | auto | csv (real historical "
                        "+ WC2026 fixtures). Default: mock, or $WORLDCUP_PROVIDER")
    p.add_argument("--api-key", help="API key override (else read from env)")
    sub = p.add_subparsers(dest="command")

    sub.add_parser("fixtures", help="List suggested upcoming fixtures")
    sub.add_parser("teams", help="List known teams")
    sub.add_parser("report", help="Show accuracy + learned corrections + model comparison")
    sub.add_parser("backtest", help="Backtest models on historical data + calibration")
    sub.add_parser("scorer-backtest", help="Backtest goal-scorer predictions (CSV source)")
    sub.add_parser("calibrate", help="Fit probability calibration; show raw vs calibrated")
    sub.add_parser("tune", help="Optimise ensemble weights against log-loss")
    sub.add_parser("update", help="Auto-evaluate stored predictions now completed (CSV)")

    pp = sub.add_parser("predict", help="Predict a match")
    pp.add_argument("team_a")
    pp.add_argument("team_b")
    pp.add_argument("--host", help="Team playing at home (default: neutral)")
    pp.add_argument("--fixture-id", help="Stable id to store under")
    pp.add_argument("--knockout", action="store_true",
                    help="Knockout tie: also project extra-time/penalties/advancement")
    pp.add_argument("--no-store", action="store_true", help="Don't persist this prediction")

    rp = sub.add_parser("result", help="Record a played match and learn from it")
    rp.add_argument("fixture_id")
    rp.add_argument("goals_a", type=int, nargs="?", help="Goals for team A (omit with --fetch)")
    rp.add_argument("goals_b", type=int, nargs="?", help="Goals for team B (omit with --fetch)")
    rp.add_argument("--fetch", action="store_true",
                    help="Fetch the real final score + scorers from the data source")
    rp.add_argument("--scorers", help='Comma-separated actual scorers, e.g. "Son Heung-min, Lee Kang-in"')
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    provider, source_desc = build_provider(args.source, api_key=args.api_key)
    print(f"[data source: {source_desc}]")
    store = PredictionStore()
    predictor = MatchPredictor(provider, store=store)

    dispatch = {
        "fixtures": cmd_fixtures,
        "teams": cmd_teams,
        "report": cmd_report,
        "backtest": cmd_backtest,
        "scorer-backtest": cmd_scorer_backtest,
        "calibrate": cmd_calibrate,
        "tune": cmd_tune,
        "update": cmd_update,
        "predict": cmd_predict,
        "result": cmd_result,
    }

    try:
        if args.command is None:
            return cmd_interactive(provider, store, predictor)
        if args.command in ("predict", "result"):
            return dispatch[args.command](provider, store, predictor, args)
        return dispatch[args.command](provider, store, args)
    except RateLimitError as e:
        print(f"API rate limit hit: {e}\nTry again later or use --source mock.")
        return 1
    except ProviderError as e:
        print(f"Data source error: {e}\nTip: fall back with --source mock.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
