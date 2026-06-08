"""Generate a full World Cup 2026 prediction report from the REAL CSV data.

Runs the ensemble predictor over every upcoming World Cup 2026 fixture in
datasets/results.csv (the martj42 dataset), and writes:
  * reports/wc2026_predictions.md   - human-readable report (tables + detail)
  * reports/wc2026_predictions.csv  - one machine-readable row per fixture

No mock data, no learning store (so predictions are shown uncalibrated/honest).
Run:  py generate_wc2026_report.py
"""

from __future__ import annotations

import csv
import os
from datetime import datetime, timezone

from worldcup_predictor.config import build_provider
from worldcup_predictor.engine import MatchPredictor

_KO_HINTS = ("knockout", "final", "round of", "quarter", "semi", "play-off", "playoff")
_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")


def _is_knockout(fx):
    return fx.is_knockout or any(h in fx.competition.lower() for h in _KO_HINTS)


def _top3(f):
    if f.top_scorer.player == "(no player data)" or not f.scorer_board:
        return []
    return f.scorer_board[:3]


def _top3_str(f):
    board = _top3(f)
    if not board:
        return "n/a (insufficient player data)"
    return "; ".join(f"{s.player} ({s.team}, {s.percent:.0f}%)" for s in board)


def predict_fixtures(provider):
    """Run the model over every upcoming fixture -> (items, skipped)."""
    predictor = MatchPredictor(provider)        # no store => honest/uncalibrated
    items, skipped = [], []
    for fx in provider.upcoming_fixtures():
        ko = _is_knockout(fx)
        try:
            f = predictor.predict(fx.team_a, fx.team_b, host=fx.host,
                                  fixture_id=fx.fixture_id, knockout=ko)
        except Exception as e:                  # team not in historical data
            skipped.append((fx, str(e)))
            continue
        items.append((fx, f, ko))
    return items, skipped


def build_reports(provider, desc="csv"):
    """Return (markdown_str, csv_str, n_fixtures, n_skipped) in memory.

    Importable by the Streamlit app so reports work in the cloud without
    writing to disk.
    """
    items, skipped = predict_fixtures(provider)
    return (build_markdown(items, skipped, desc), build_csv(items),
            len(items), len(skipped))


def main():
    provider, desc = build_provider("csv")
    md, csv_str, n, sk = build_reports(provider, desc)
    os.makedirs(_OUT_DIR, exist_ok=True)
    with open(os.path.join(_OUT_DIR, "wc2026_predictions.md"), "w",
              encoding="utf-8") as fh:
        fh.write(md)
    with open(os.path.join(_OUT_DIR, "wc2026_predictions.csv"), "w",
              encoding="utf-8", newline="") as fh:
        fh.write(csv_str)
    print(f"Generated predictions for {n} fixtures ({sk} skipped).")
    print("Saved:")
    print(f"  {os.path.join(_OUT_DIR, 'wc2026_predictions.md')}")
    print(f"  {os.path.join(_OUT_DIR, 'wc2026_predictions.csv')}")


# --------------------------------------------------------------------------
def build_csv(items) -> str:
    import io
    buf = io.StringIO()
    if True:
        w = csv.writer(buf)
        w.writerow(["date", "stage", "team_a", "team_b",
                    "prob_a_%", "prob_draw_%", "prob_b_%",
                    "outcome_category", "outcome_prob_%",
                    "primary_score", "primary_prob_%",
                    "alternative1_score", "alternative1_prob_%",
                    "alternative2_score", "alternative2_prob_%",
                    "displayed_coverage_%",
                    "match_confidence", "expected_goals", "top_scorer",
                    "scorer_confidence", "warnings",
                    "extra_time_%", "penalties_%", "team_to_advance"])
        for fx, f, ko in items:
            opts = f.scoreline_options[:3]
            cells = []
            for k in range(3):
                if k < len(opts):
                    s = opts[k]
                    cells += [f"{s.score[0]}-{s.score[1]}", f"{s.score_prob*100:.1f}"]
                else:
                    cells += ["", ""]
            xg = f.score.lambda_a + f.score.lambda_b
            top = "" if f.top_scorer.player == "(no player data)" else \
                f"{f.top_scorer.player} ({f.top_scorer.percent:.0f}%)"
            w.writerow([
                fx.date, "Knockout" if ko else "Group stage", fx.team_a, fx.team_b,
                f"{f.prob_home*100:.0f}", f"{f.prob_draw*100:.0f}", f"{f.prob_away*100:.0f}",
                f.outcome_label, f"{f.outcome_prob*100:.0f}",
                *cells, f"{f.displayed_coverage*100:.1f}",
                f.confidence, f"{xg:.2f}", top, f.scorer_confidence,
                len(f.data_quality_warnings),
                f"{f.knockout.extra_time_prob*100:.0f}" if ko and f.knockout else "",
                f"{f.knockout.shootout_prob*100:.0f}" if ko and f.knockout else "",
                f.knockout.team_to_advance if ko and f.knockout else "",
            ])
    return buf.getvalue()


def _md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def build_markdown(items, skipped, desc):
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    L = [f"# World Cup 2026 — Prediction Report",
         "",
         f"_Generated {stamp} · data source: {desc} · {len(items)} fixtures._",
         "",
         "> Probabilistic forecasts from real international data (martj42 "
         "dataset). Not guarantees. Probabilities are **uncalibrated** (no "
         "recorded results yet) and reflect long-run form, not match-day team "
         "news (lineups/injuries are not in this feed).",
         ""]

    # ---- summary ranking tables -----------------------------------------
    def topp(f):
        return max(f.prob_home, f.prob_draw, f.prob_away)

    def underdog_win(f):
        return min(f.prob_home, f.prob_away)

    L.append("## Summary rankings\n")

    # 1. Highest confidence
    rows = sorted(items, key=lambda it: topp(it[1]), reverse=True)[:10]
    L.append("### 1. Highest-confidence predictions")
    L.append(_md_table(
        ["Match", "Pick", "Win %", "Conf"],
        [[f"{fx.team_a} vs {fx.team_b}", f[1].conservative.outcome,
          f"{topp(f[1])*100:.0f}%", f[1].confidence] for fx, f, ko in
         [(i[0], i, i[2]) for i in rows]]))
    L.append("")

    # 2. Most balanced (smallest gap between top two outcomes)
    def gap(f):
        ps = sorted([f.prob_home, f.prob_draw, f.prob_away], reverse=True)
        return ps[0] - ps[1]
    rows = sorted(items, key=lambda it: gap(it[1]))[:10]
    L.append("### 2. Most balanced matches")
    L.append(_md_table(
        ["Match", "A / Draw / B", "Top-2 gap"],
        [[f"{fx.team_a} vs {fx.team_b}",
          f"{f.prob_home*100:.0f}/{f.prob_draw*100:.0f}/{f.prob_away*100:.0f}",
          f"{gap(f)*100:.0f} pts"] for fx, f, ko in rows]))
    L.append("")

    # 3. Biggest upsets (underdog still has the best winning chance)
    rows = sorted(items, key=lambda it: underdog_win(it[1]), reverse=True)[:10]
    L.append("### 3. Biggest potential upsets")
    L.append("_Matches where the less-favoured side has the highest win probability._")
    L.append(_md_table(
        ["Match", "A win %", "B win %", "Underdog win %"],
        [[f"{fx.team_a} vs {fx.team_b}", f"{f.prob_home*100:.0f}%",
          f"{f.prob_away*100:.0f}%", f"{underdog_win(f)*100:.0f}%"]
         for fx, f, ko in rows]))
    L.append("")

    # 4. Most likely draws
    rows = sorted(items, key=lambda it: it[1].prob_draw, reverse=True)[:10]
    L.append("### 4. Most likely draws")
    L.append(_md_table(
        ["Match", "Draw %", "A / B win %"],
        [[f"{fx.team_a} vs {fx.team_b}", f"{f.prob_draw*100:.0f}%",
          f"{f.prob_home*100:.0f}/{f.prob_away*100:.0f}"] for fx, f, ko in rows]))
    L.append("")

    # 5. Highest-scoring
    def xg(f):
        return f.score.lambda_a + f.score.lambda_b
    rows = sorted(items, key=lambda it: xg(it[1]), reverse=True)[:10]
    L.append("### 5. Most likely high-scoring matches")
    L.append(_md_table(
        ["Match", "Expected goals", "Predicted score"],
        [[f"{fx.team_a} vs {fx.team_b}", f"{xg(f):.2f}",
          f"{f.conservative.score[0]}-{f.conservative.score[1]}"]
         for fx, f, ko in rows]))
    L.append("")

    # 6. Top tournament scorers (sum of per-match scoring probability)
    agg = {}
    for fx, f, ko in items:
        for s in f.scorer_board:
            if s.player == "(no player data)":
                continue
            key = (s.player, s.team)
            agg[key] = agg.get(key, 0.0) + s.prob_to_score
    top_scorers = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)[:15]
    L.append("### 6. Top predicted goal scorers (tournament-wide)")
    L.append("_Expected number of fixtures each player scores in (sum of "
             "per-match scoring probability across their team's games)._")
    L.append(_md_table(
        ["Player", "Team", "Exp. scoring matches"],
        [[p, t, f"{v:.2f}"] for (p, t), v in top_scorers]))
    L.append("")

    # 7. Model vs bookmaker market (benchmark only, where odds were supplied)
    withodds = [(fx, f) for fx, f, ko in items if f.market]
    if withodds:
        def maxgap(f):
            m = f.market["implied"]
            return max(abs(f.prob_home - m[0]), abs(f.prob_draw - m[1]),
                       abs(f.prob_away - m[2]))
        rows = sorted(withodds, key=lambda t: maxgap(t[1]), reverse=True)
        L.append("### 7. Model vs bookmaker market (benchmark, not advice)")
        L.append("_Where the model's probabilities differ most from the "
                 "de-vigged market. Odds price in lineups/injuries/news the "
                 "free data lacks, so large gaps flag lower-confidence calls._")
        L.append(_md_table(
            ["Match", "Model A/D/B", "Market A/D/B", "Max gap"],
            [[f"{fx.team_a} vs {fx.team_b}",
              f"{f.prob_home*100:.0f}/{f.prob_draw*100:.0f}/{f.prob_away*100:.0f}",
              "/".join(f"{x*100:.0f}" for x in f.market["implied"]),
              f"{maxgap(f)*100:.0f} pts"] for fx, f in rows]))
        L.append("")

    # ---- per-fixture detail ---------------------------------------------
    L.append("## Fixture-by-fixture predictions\n")
    for fx, f, ko in sorted(items, key=lambda it: it[0].date):
        c, a = f.conservative, f.alternative
        L.append(f"### {fx.team_a} vs {fx.team_b}")
        L.append(f"- **Date / stage:** {fx.date} · "
                 f"{'Knockout' if ko else 'Group stage'} ({fx.competition})")
        L.append(f"- **90-min W/D/L:** {fx.team_a} {f.prob_home*100:.0f}% · "
                 f"Draw {f.prob_draw*100:.0f}% · {fx.team_b} {f.prob_away*100:.0f}%")
        L.append(f"- **Most likely outcome:** {f.outcome_label} "
                 f"({f.outcome_prob*100:.0f}%)")
        opt_labels = ["Primary", "Alternative #1", "Alternative #2"]
        for lab, s in zip(opt_labels, f.scoreline_options[:3]):
            L.append(f"- **{lab} scoreline:** {fx.team_a} {s.score[0]}-{s.score[1]} "
                     f"{fx.team_b}  (P = {s.score_prob*100:.1f}%)")
        L.append(f"- **Displayed scoreline coverage:** "
                 f"{f.displayed_coverage*100:.1f}%")
        L.append(f"- **Top 3 likely scorers:** {_top3_str(f)}")
        L.append(f"- **Confidence:** match {f.confidence} · scorer {f.scorer_confidence}")
        if f.market:
            m = f.market["implied"]
            L.append(f"- **Bookmaker (benchmark, {f.market['bookmaker']}):** "
                     f"{m[0]*100:.0f}/{m[1]*100:.0f}/{m[2]*100:.0f}%")
        if ko and f.knockout:
            k = f.knockout
            L.append(f"- **Knockout:** extra time {k.extra_time_prob*100:.0f}% · "
                     f"penalties {k.shootout_prob*100:.0f}% · "
                     f"**advances: {k.team_to_advance}** ({k.advance_prob*100:.0f}%)")
        if f.data_quality_warnings:
            L.append(f"- **Data-quality warnings:** "
                     + "; ".join(f.data_quality_warnings))
        L.append("")

    if skipped:
        L.append("## Skipped fixtures (teams absent from historical data)\n")
        for fx, err in skipped:
            L.append(f"- {fx.team_a} vs {fx.team_b} ({fx.date})")
        L.append("")

    return "\n".join(L)


if __name__ == "__main__":
    main()
