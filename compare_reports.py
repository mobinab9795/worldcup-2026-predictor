"""Diff the optimized WC2026 predictions against the pre-optimization model.

Runs the REAL engine over every World Cup 2026 fixture twice on the same CSV
data: once with the current (optimized) defaults, once with the old settings
(equal ensemble weights, Elo K=32, strength decay=0.85). Writes a change
report and prints the requested lists. Only the optimized model is "live" —
the old one is reconstructed in-memory purely for comparison.

Run:  py compare_reports.py
"""

from __future__ import annotations

import os

import worldcup_predictor.engine as engine
import worldcup_predictor.model.ensemble as ens
from worldcup_predictor.model.strength import estimate_strength as _orig_strength
from worldcup_predictor.model.elo import EloModel as _OrigElo
from worldcup_predictor.config import build_provider
from worldcup_predictor.engine import MatchPredictor

_KO_HINTS = ("knockout", "final", "round of", "quarter", "semi", "play-off")
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports",
                    "wc2026_changes.md")


def _ko(fx):
    return fx.is_knockout or any(h in fx.competition.lower() for h in _KO_HINTS)


def predict_all(provider, fixtures):
    pred = MatchPredictor(provider)
    out = {}
    for fx in fixtures:
        try:
            out[fx.fixture_id] = pred.predict(fx.team_a, fx.team_b, host=fx.host,
                                              fixture_id=fx.fixture_id, knockout=_ko(fx))
        except Exception:
            pass
    return out


def topprob(f):
    return max(f.prob_home, f.prob_draw, f.prob_away)


def scorer_table(forecasts):
    agg = {}
    for f in forecasts.values():
        for s in f.scorer_board:
            if s.player == "(no player data)":
                continue
            agg[(s.player, s.team)] = agg.get((s.player, s.team), 0.0) + s.prob_to_score
    return agg


def main():
    provider, _ = build_provider("csv")
    fixtures = provider.upcoming_fixtures()

    # AFTER = current optimized model (must run before patching globals).
    after = predict_all(provider, fixtures)

    # BEFORE = pre-optimization: equal weights, Elo K=32, decay=0.85.
    ens.DEFAULT_WEIGHTS = {"dixon_coles": 1/3, "elo": 1/3, "form": 1/3}
    engine.estimate_strength = lambda *a, **k: _orig_strength(*a, decay=0.85, **k)
    engine.EloModel = lambda: _OrigElo(32, 65)
    before = predict_all(provider, fixtures)

    common = [fx for fx in fixtures if fx.fixture_id in before and fx.fixture_id in after]

    # --- winner changes ---
    winner_changes = []
    conf_changes = []
    for fx in common:
        b, a = before[fx.fixture_id], after[fx.fixture_id]
        if b.predicted_winner != a.predicted_winner:
            winner_changes.append((fx, b, a))
        dtop = abs(topprob(a) - topprob(b))
        if a.confidence != b.confidence or dtop >= 0.07:
            conf_changes.append((fx, b, a, dtop))

    L = ["# World Cup 2026 — Optimized vs Previous Model", "",
         f"_Comparison over {len(common)} fixtures. BEFORE = equal weights, "
         "Elo K=32, decay=0.85. AFTER = optimized (Elo-heavy weights, K=20, "
         "decay=0.95)._", ""]

    L.append(f"## Predicted-winner changes ({len(winner_changes)})\n")
    if winner_changes:
        L.append("| Match | Before | After |")
        L.append("|---|---|---|")
        for fx, b, a in winner_changes:
            L.append(f"| {fx.team_a} vs {fx.team_b} | {b.predicted_winner} "
                     f"({topprob(b)*100:.0f}%) | {a.predicted_winner} ({topprob(a)*100:.0f}%) |")
    else:
        L.append("_None — the optimization sharpened probabilities without "
                 "flipping the favourite in any fixture._")
    L.append("")

    L.append(f"## Significant confidence changes ({len(conf_changes)})\n")
    L.append("_Confidence label changed, or the leading probability moved ≥7 points._\n")
    L.append("| Match | Before (pick %, conf) | After (pick %, conf) | Δ pts |")
    L.append("|---|---|---|---|")
    for fx, b, a, d in sorted(conf_changes, key=lambda t: t[3], reverse=True):
        L.append(f"| {fx.team_a} vs {fx.team_b} | {topprob(b)*100:.0f}%, {b.confidence} "
                 f"| {topprob(a)*100:.0f}%, {a.confidence} | {d*100:+.0f} |")
    L.append("")

    # --- top scorers before/after ---
    sb, sa = scorer_table(before), scorer_table(after)
    rank_b = {k: i for i, (k, _) in enumerate(sorted(sb.items(), key=lambda x: -x[1]))}
    top_after = sorted(sa.items(), key=lambda x: -x[1])[:15]
    L.append("## Updated top scorer projections (after)\n")
    L.append("| # | Player | Team | Exp. scoring matches | Prev rank |")
    L.append("|---|---|---|---|---|")
    for i, ((p, t), v) in enumerate(top_after, 1):
        pr = rank_b.get((p, t))
        L.append(f"| {i} | {p} | {t} | {v:.2f} | {('#'+str(pr+1)) if pr is not None else '—'} |")
    L.append("")

    # --- ranking tables (after) ---
    def gap(f):
        ps = sorted([f.prob_home, f.prob_draw, f.prob_away], reverse=True)
        return ps[0] - ps[1]

    def underdog(f):
        return min(f.prob_home, f.prob_away)

    fa = [after[fx.fixture_id] for fx in common]

    def line(f):
        return f"{f.team_a} vs {f.team_b}"

    L.append("## Highest-confidence predictions (after)\n")
    L.append("| Match | Pick | Win % | Conf |")
    L.append("|---|---|---|---|")
    for f in sorted(fa, key=topprob, reverse=True)[:10]:
        L.append(f"| {line(f)} | {f.predicted_winner} | {topprob(f)*100:.0f}% | {f.confidence} |")
    L.append("")

    L.append("## Most balanced matches (after)\n")
    L.append("| Match | A/D/B | Top-2 gap |")
    L.append("|---|---|---|")
    for f in sorted(fa, key=gap)[:10]:
        L.append(f"| {line(f)} | {f.prob_home*100:.0f}/{f.prob_draw*100:.0f}/"
                 f"{f.prob_away*100:.0f} | {gap(f)*100:.0f} pts |")
    L.append("")

    L.append("## Biggest upset risks (after)\n")
    L.append("| Match | A/D/B | Underdog win % |")
    L.append("|---|---|---|")
    for f in sorted(fa, key=underdog, reverse=True)[:10]:
        L.append(f"| {line(f)} | {f.prob_home*100:.0f}/{f.prob_draw*100:.0f}/"
                 f"{f.prob_away*100:.0f} | {underdog(f)*100:.0f}% |")
    L.append("")

    os.makedirs(os.path.dirname(_OUT), exist_ok=True)
    with open(_OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))

    # console summary
    print(f"Compared {len(common)} fixtures.")
    print(f"Winner changes: {len(winner_changes)}")
    for fx, b, a in winner_changes:
        print(f"  {fx.team_a} vs {fx.team_b}: {b.predicted_winner} -> {a.predicted_winner}")
    print(f"Significant confidence changes: {len(conf_changes)}")
    print(f"Change report: {_OUT}")


if __name__ == "__main__":
    main()
