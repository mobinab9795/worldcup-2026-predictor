"""World Cup 2026 Predictor - Streamlit web UI.

A lightweight, non-technical front end over the SAME engine, providers,
store and evaluation logic used by the CLI. No model logic lives here - it
delegates to worldcup_predictor.* and formats results via ui_helpers.

Run:
    py -m pip install streamlit         # one-time
    py -m streamlit run app.py
    # then open the URL it prints (usually http://localhost:8501)

The CLI (main.py) is unaffected and continues to work independently.
"""

from __future__ import annotations

import os
import tempfile
import urllib.request

import streamlit as st

from worldcup_predictor.config import build_provider
from worldcup_predictor.engine import MatchPredictor
from worldcup_predictor.learning import PredictionStore
from worldcup_predictor import ui_helpers as ui


st.set_page_config(page_title="World Cup 2026 Predictor", page_icon="⚽",
                   layout="centered")

# --------------------------------------------------------------------------
# Cloud bootstrap: bridge Streamlit secrets -> env (so the API key, if set in
# the Streamlit Cloud dashboard, reaches the config layer), and fetch the free
# real-data CSVs at runtime (they're gitignored, so absent from the repo).
# --------------------------------------------------------------------------
try:
    for _k, _v in st.secrets.items():
        os.environ.setdefault(_k, str(_v))
except Exception:
    pass  # no secrets configured -> fine (the app runs on free CSV data)

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
_DATA_FILES = {
    "results.csv": "https://raw.githubusercontent.com/martj42/international_results/master/results.csv",
    "goalscorers.csv": "https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv",
}


@st.cache_resource
def _resolve_data_dir() -> str:
    """Pick a writable data dir (repo datasets/ locally, temp on the cloud)."""
    target = _DATA_DIR
    try:
        os.makedirs(target, exist_ok=True)
        if not os.access(target, os.W_OK):
            raise OSError("not writable")
    except OSError:
        target = os.path.join(tempfile.gettempdir(), "wc2026_datasets")
        os.makedirs(target, exist_ok=True)
    if os.path.abspath(target) != os.path.abspath(_DATA_DIR):
        os.environ["WORLDCUP_CSV"] = os.path.join(target, "results.csv")
    return target


def _download_datasets(force: bool) -> bool:
    target = _resolve_data_dir()
    ok = True
    for name, url in _DATA_FILES.items():
        path = os.path.join(target, name)
        if force or not os.path.exists(path):
            try:
                urllib.request.urlretrieve(url, path)
            except Exception:
                ok = False
    return ok


@st.cache_resource(show_spinner="Fetching the football dataset (first run only)…")
def ensure_datasets() -> bool:
    """Download the free martj42 datasets once if not already present."""
    return _download_datasets(force=False)


def refresh_datasets() -> bool:
    """Re-download the latest results.csv + goalscorers.csv (overwrite)."""
    return _download_datasets(force=True)


# --------------------------------------------------------------------------
# Sidebar: data source selection (CSV / real data is the public default)
# --------------------------------------------------------------------------
st.sidebar.title("⚽ Settings")
source_label = st.sidebar.radio(
    "Data source",
    ["CSV", "Mock", "API", "Auto"],
    help="CSV = real historical internationals + World Cup 2026 fixtures "
         "(downloaded automatically, free). Mock = tiny offline sample. "
         "API = live API-Football (needs a key). Auto = API if a key is set.",
)
api_key_input = st.sidebar.text_input(
    "API key (optional)", type="password",
    help="API-Football key for the API source. Leave blank for the free CSV "
         "data. On Streamlit Cloud, set API_FOOTBALL_KEY in app secrets instead.",
)

if source_label == "CSV":
    if not ensure_datasets():
        st.sidebar.error("Could not download the dataset. Falling back to Mock.")
        source_label = "Mock"

# Store on the cloud is ephemeral; keep it in a writable temp location.
_store_path = os.path.join(tempfile.gettempdir(), "wc2026_prediction_store.json")
provider, source_desc = build_provider(source_label.lower(),
                                       api_key=api_key_input or None)
store = PredictionStore(path=_store_path)
predictor = MatchPredictor(provider, store=store)

st.sidebar.caption(f"Active source: **{source_desc}**")
warn = ui.source_warning(source_desc)
if warn:
    st.sidebar.warning(warn)

st.title("World Cup 2026 Match Predictor")
st.caption("Probabilistic predictions — the model reports how *likely* each "
           "result is, never a guarantee.")


def _render_forecast(view: dict) -> None:
    """Render a forecast view dict (from ui.forecast_to_view)."""
    st.subheader(view["match"])

    c1, c2, c3 = st.columns(3)
    c1.metric(f"{view['team_a']} win", f"{view['prob_a']*100:.0f}%")
    c2.metric("Draw", f"{view['prob_draw']*100:.0f}%")
    c3.metric(f"{view['team_b']} win", f"{view['prob_b']*100:.0f}%")

    cal_tag = "✅ calibrated" if view.get("calibrated") else "⚠️ uncalibrated"
    st.caption(f"90-minute probabilities · {cal_tag}")
    if view.get("market"):
        mh, md, ma = view["market"]["implied"]
        st.caption(f"Bookmaker implied (benchmark, not advice): "
                   f"{mh:.0f}/{md:.0f}/{ma:.0f}%  ({view['market']['bookmaker']})")

    conf = view["confidence"]
    badge = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(conf["label"], "⚪")
    st.markdown(f"**Predicted winner:** {view['predicted_winner']}  "
                f"&nbsp;&nbsp; **Confidence:** {badge} {conf['label']} "
                f"— _{conf['detail']}_")

    if view.get("knockout"):
        k = view["knockout"]
        st.markdown("#### 🏆 Knockout projection")
        kc1, kc2, kc3 = st.columns(3)
        kc1.metric("Team to advance", k["team_to_advance"], f"{k['advance_prob']:.0f}%")
        kc2.metric("Extra time", f"{k['extra_time_prob']:.0f}%")
        kc3.metric("Penalty shootout", f"{k['shootout_prob']:.0f}%")
        st.caption(f"Advance — {view['team_a']}: {k['prob_a_advance']:.0f}% · "
                   f"{view['team_b']}: {k['prob_b_advance']:.0f}%")

    with st.expander("Ensemble breakdown (Dixon-Coles + Elo + Form)"):
        st.caption("Each model's home/draw/away % and its blend weight. "
                   "The headline numbers above are the weighted blend.")
        st.dataframe(view["components"], hide_index=True)
        if view.get("elo_a") and view.get("elo_b"):
            st.caption(f"Elo ratings — {view['team_a']}: {view['elo_a']:.0f} · "
                       f"{view['team_b']}: {view['elo_b']:.0f}")
        else:
            st.caption("Elo: provisional rating used (no history for one side).")

    st.markdown(f"#### 🥅 Most likely outcome: {view['outcome_label']} "
                f"({view['outcome_prob']*100:.0f}%)")
    st.caption("The three most likely scorelines within this outcome.")
    opts = view["scoreline_options"]
    titles = ["🛡️ Primary", "🎲 Alternative #1", "🎲 Alternative #2"]
    cols = st.columns(len(opts))
    for col, title, s in zip(cols, titles, opts):
        with col:
            st.markdown(f"#### {title}")
            st.markdown(f"**{view['team_a']} {s['score']} {view['team_b']}**")
            st.caption(f"Scoreline probability {s['score_prob']*100:.1f}%")
    st.caption(f"**Displayed scoreline coverage: "
               f"{view['displayed_coverage']*100:.1f}%** "
               "(combined probability of the three scorelines shown)")

    ts = view["top_scorer"]
    st.markdown("#### 🎯 Likely goal scorer")
    if not ts["available"]:
        st.caption("Not available — insufficient player data for this match.")
    else:
        pk = " (penalty taker)" if ts["is_penalty_taker"] else ""
        st.markdown(f"**{ts['name']}** ({ts['team']}){pk} — ~{ts['percent']:.0f}% "
                    f"to score  ·  confidence: **{view['scorer_confidence']}**")
        st.caption("Top 3 likely scorers:")
        st.dataframe(view["scorer_board"], hide_index=True)

    st.markdown("#### 📝 Explanation")
    st.write(view["explanation"])
    if view["corrections_applied"]:
        st.caption("Expected goals include learned corrections from past results.")

    if view.get("data_quality_warnings"):
        st.warning("**Data-quality warnings**\n\n"
                   + "\n".join(f"- {w}" for w in view["data_quality_warnings"]))
    if view.get("updated_at"):
        st.caption(f"🕒 Last updated: {view['updated_at']}  ·  "
                   "re-run near kickoff to refresh lineups/team news.")

    st.info("These are probabilities, not guarantees. Even the most likely "
            "exact score usually has well under a 1-in-4 chance.")


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
(tab_about, tab_predict, tab_fullreport, tab_result, tab_history,
 tab_report, tab_models) = st.tabs(
    ["ℹ️ About", "🔮 Predict", "📄 Full report", "✅ Submit result",
     "📜 History", "📊 Performance", "📈 Models"])


# ---- About / landing -----------------------------------------------------
with tab_about:
    st.subheader("About this predictor")
    st.markdown(
        """
This is a **probabilistic** forecasting tool for the 2026 FIFA World Cup.
For each match it estimates how *likely* each result is — it does **not**
claim to know what will happen.

**How it works** — an ensemble of three models, weighted by their historical
accuracy (log-loss):
- **Elo** — opponent-adjusted team strength from match history (the strongest component);
- **Dixon-Coles** — a bivariate-Poisson goal model that produces the scorelines;
- **Form** — recent momentum.

Parameters were tuned on a ~5,000-match walk-forward backtest. The model is
well-calibrated on historical data (a stated 60% happens ~60% of the time).

**Data sources (free, no paid API):**
- Match results & goal scorers — the public
  [martj42 international-results dataset](https://github.com/martj42/international_results)
  (CC-BY), covering ~49,000 internationals plus the World Cup 2026 fixtures.
- Bookmaker odds (optional) — used **only** as a benchmark, never as advice.

**Limitations — please read:**
- Predictions are **probabilistic**, not guarantees; football is high-variance.
- No team news: **lineups, injuries, suspensions and xG are not in the free
  data**, so they are not reflected. Each prediction lists its data-quality
  warnings.
- Probabilities shown here are **uncalibrated** in the public app (no live
  results are recorded), though they are well-calibrated historically.
- This is an analytics project, **not betting advice**.
        """
    )
    st.info("Pick a fixture in the **Predict** tab, or download the full "
            "tournament report in **Full report**.")


# ---- Predict -------------------------------------------------------------
with tab_predict:
    st.subheader("Upcoming fixtures")
    try:
        fixtures = ui.fixtures_to_rows(provider.upcoming_fixtures())
    except Exception as e:                       # noqa: BLE001 - show friendly msg
        fixtures = []
        st.error(ui.friendly_error(e))

    chosen = None
    if fixtures:
        labels = [f["label"] for f in fixtures]
        idx = st.selectbox("Select a fixture", range(len(labels)),
                           format_func=lambda i: labels[i])
        chosen = fixtures[idx]
    else:
        st.caption("No fixtures available from this source.")

    with st.expander("…or enter teams manually"):
        m_a = st.text_input("Team A")
        m_b = st.text_input("Team B")
        m_host = st.text_input("Host (optional)")
        m_ko = st.checkbox("Knockout tie (project extra-time / penalties / advance)")

    if st.button("Generate prediction", type="primary"):
        try:
            if m_a and m_b:
                team_a, team_b, host = m_a, m_b, (m_host or None)
                fixture_id = f"{team_a}__{team_b}"
                knockout = m_ko
            elif chosen:
                team_a, team_b = chosen["team_a"], chosen["team_b"]
                host, fixture_id = chosen["host"], chosen["id"]
                knockout = chosen.get("knockout", False)
            else:
                st.warning("Pick a fixture or enter two teams.")
                st.stop()
            forecast = predictor.predict(team_a, team_b, host=host,
                                         fixture_id=fixture_id, knockout=knockout)
            store.save_prediction(forecast.to_snapshot())
            _render_forecast(ui.forecast_to_view(forecast))
        except Exception as e:                   # noqa: BLE001
            st.error(ui.friendly_error(e))


# ---- Full report ---------------------------------------------------------
with tab_fullreport:
    st.subheader("Full World Cup 2026 report")
    st.caption("Generates predictions for every available fixture: most likely "
               "outcome, top-3 scorelines + coverage, top scorers, confidence, "
               "and data-quality warnings. Download as Markdown or CSV.")
    if not getattr(provider, "upcoming_fixtures", None) or not provider.upcoming_fixtures():
        st.info("No upcoming fixtures from this data source — use the **CSV** source.")
    elif st.button("Generate full report", type="primary"):
        try:
            from generate_wc2026_report import build_reports
            with st.spinner("Predicting every fixture…"):
                md, csv_str, n, sk = build_reports(provider, source_desc)
            st.success(f"Generated {n} fixtures ({sk} skipped).")
            c1, c2 = st.columns(2)
            c1.download_button("⬇️ Download Markdown", md,
                               file_name="wc2026_predictions.md", mime="text/markdown")
            c2.download_button("⬇️ Download CSV", csv_str,
                               file_name="wc2026_predictions.csv", mime="text/csv")
            with st.expander("Preview (Markdown)"):
                st.markdown(md[:6000] + ("\n\n… (truncated — download for full)"
                                         if len(md) > 6000 else ""))
        except Exception as e:                   # noqa: BLE001
            st.error(ui.friendly_error(e))


# ---- Results: auto-update, manual entry, export/import -------------------
with tab_result:
    st.subheader("🔄 Auto-update from the latest results")
    st.caption("Re-downloads the dataset, finds your stored predictions whose "
               "fixtures are now completed, evaluates them, and updates the "
               "learning + calibration store. Safe to run repeatedly.")
    if source_label != "CSV":
        st.info("Auto-update uses the **CSV** data source — select it in the sidebar.")
    elif st.button("🔄 Refresh latest results", type="primary"):
        with st.spinner("Downloading latest results & evaluating…"):
            ok = refresh_datasets()
            if not ok:
                st.error("Could not download the latest data (network?). Try again.")
            else:
                from worldcup_predictor.learning import auto_evaluate
                fresh_provider, _ = build_provider("csv")   # reads updated files
                summary = auto_evaluate(fresh_provider, store)
        if ok:
            ev = summary["evaluated"]
            if not ev:
                st.info(f"No predicted fixtures have new results yet "
                        f"({summary['n_pending']} still pending).")
            else:
                st.success(f"Evaluated {summary['n_evaluated']} newly completed "
                           f"match(es). {summary['n_pending']} still pending.")
                st.markdown("**Newly evaluated matches**")
                st.dataframe(
                    [{"match": r["match"], "score": r["score"],
                      "outcome ✓": r["outcome_correct"],
                      "exact ✓": r["exact_score_correct"],
                      "scorer ✓": r["scorer_correct"], "Brier": round(r["brier"], 3)}
                     for r in ev], hide_index=True)
                m, cal = summary["metrics"], summary["calibration"]
                if m.get("n"):
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Matches evaluated", m["n"])
                    c2.metric("Outcome accuracy",
                              f"{m['conservative_outcome_accuracy']*100:.0f}%")
                    c3.metric("Mean Brier", f"{m['mean_brier']:.3f}")
                    c4, c5, c6 = st.columns(3)
                    c4.metric("Mean log-loss", f"{m['mean_log_loss']:.3f}")
                    if m.get("scorer_accuracy") is not None:
                        c5.metric("Scorer hit rate", f"{m['scorer_accuracy']*100:.0f}%")
                    if cal.get("n"):
                        c6.metric("Calibrated ECE", f"{cal['calibrated']['ece']:.3f}")

    st.divider()
    st.subheader("💾 Learning history (export / import)")
    st.caption("Free hosting is **ephemeral** — the learning/calibration history "
               "resets when the app restarts. Export it to keep it, and re-import "
               "it later to restore your accumulated learning.")
    e1, e2 = st.columns(2)
    e1.download_button("⬇️ Export history (JSON)", store.export_str(),
                       file_name="wc2026_learning_history.json", mime="application/json")
    up = e2.file_uploader("⬆️ Import history (JSON)", type="json")
    if up is not None and st.button("Import this file"):
        try:
            store.import_str(up.getvalue().decode("utf-8"))
            st.success("Imported. Your learning history is restored.")
        except Exception as e:                   # noqa: BLE001
            st.error(f"Import failed: {e}")

    st.divider()
    st.subheader("✍️ Submit a result manually")
    preds = store.data.get("predictions", {})
    if not preds:
        st.caption("No predictions stored yet — make one in the Predict tab first.")
    else:
        ids = list(preds.keys())
        fid = st.selectbox(
            "Stored prediction", ids,
            format_func=lambda k: f'{k} — {preds[k]["team_a"]} vs {preds[k]["team_b"]}')
        fetch = st.checkbox("Fetch final result from the data source (API only)")
        col1, col2 = st.columns(2)
        ga = col1.number_input(f'{preds[fid]["team_a"]} goals', 0, 20, 0, disabled=fetch)
        gb = col2.number_input(f'{preds[fid]["team_b"]} goals', 0, 20, 0, disabled=fetch)
        scorers_txt = st.text_input("Scorers (optional, comma-separated)")

        if st.button("Record result & evaluate", type="primary"):
            try:
                scorers = ([s.strip() for s in scorers_txt.split(",") if s.strip()]
                           or None)
                goals_a, goals_b = int(ga), int(gb)
                if fetch:
                    res = provider.get_result(fid, preds[fid]["team_a"],
                                              preds[fid]["team_b"])
                    goals_a, goals_b = res.goals_a, res.goals_b
                    if scorers is None and res.scorers:
                        scorers = res.scorers
                    st.success(f"Fetched: {goals_a}-{goals_b} (status {res.status})")
                ev = store.record_result(fid, goals_a, goals_b, scorers)
                v = ui.evaluation_to_view(ev)
                st.markdown(f"**{v['match']}** — actual **{v['actual_score']}** "
                            f"({v['actual_region']} win)")
                m1, m2, m3 = st.columns(3)
                m1.metric("Conservative", "✅" if v["conservative_correct"] else "❌")
                m2.metric("Alternative", "✅" if v["alternative_correct"] else "❌")
                m3.metric("Brier", f"{v['brier']:.3f}")
                if v["scorer_correct"] is not None:
                    st.caption(f"Predicted scorer scored: {v['scorer_correct']}")
                st.success("Result stored and per-team corrections updated — "
                           "future predictions for these teams will reflect it.")
            except Exception as e:               # noqa: BLE001
                st.error(ui.friendly_error(e))


# ---- History -------------------------------------------------------------
with tab_history:
    st.subheader("Prediction history")
    rows = ui.history_rows(store)
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.caption("No predictions yet.")


# ---- Report --------------------------------------------------------------
with tab_report:
    st.subheader("Model performance")
    m = store.aggregate_metrics()
    if m["n"] == 0:
        st.caption("No evaluated matches yet. Submit a result to populate this.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Matches", m["n"])
        c2.metric("Conservative acc.", f"{m['conservative_outcome_accuracy']*100:.0f}%")
        c3.metric("Either-prediction acc.", f"{m['either_outcome_accuracy']*100:.0f}%")
        c4, c5, c6 = st.columns(3)
        c4.metric("Exact score acc.", f"{m['exact_score_accuracy']*100:.0f}%")
        c5.metric("Mean Brier", f"{m['mean_brier']:.3f}")
        if m["scorer_accuracy"] is not None:
            c6.metric("Scorer hit rate", f"{m['scorer_accuracy']*100:.0f}%")
        corr = store.all_corrections()
        if corr:
            st.markdown("#### Learned per-team corrections (1.00 = no change)")
            st.dataframe(
                [{"team": t, "attack": round(c["attack"], 2),
                  "defence": round(c["defence"], 2), "matches": c.get("n", 0)}
                 for t, c in sorted(corr.items())],
                hide_index=True)
        comp = store.model_comparison()
        if comp:
            st.markdown("#### Model comparison on recorded results")
            st.dataframe(
                [{"model": r["model"], "accuracy %": round(r["accuracy"] * 100, 1),
                  "log-loss": round(r["mean_log_loss"], 3),
                  "Brier": round(r["mean_brier"], 3), "n": r["n"]} for r in comp],
                hide_index=True)


# ---- Models (backtest + calibration + comparison dashboard) --------------
with tab_models:
    st.subheader("Model comparison & calibration dashboard")
    st.caption("Backtests Dixon-Coles, Elo, Form and the Ensemble on the "
               "provider's historical matches, with calibration and "
               "confidence-reliability analysis.")
    if st.button("Run backtest", type="primary"):
        try:
            from worldcup_predictor.analysis import backtest as run_backtest
            report = run_backtest(provider)
            view = ui.backtest_to_view(report)
        except Exception as e:                   # noqa: BLE001
            st.error(ui.friendly_error(e))
            view = None

        if view and view["n"] == 0:
            st.warning("No historical matches among known teams "
                       "(the API source supplies none by default — try Mock).")
        elif view:
            st.markdown(f"**{view['n']} matches backtested** "
                        f"(skipped {view['skipped']}).")
            st.markdown("##### Model comparison (sorted by log-loss, lower = better)")
            st.dataframe(view["comparison"], hide_index=True)

            st.markdown(f"##### Calibration — ECE = {view['ece']} "
                        "(lower = better-calibrated probabilities)")
            st.caption("Predicted probability vs how often it actually happened.")
            st.dataframe(view["reliability"], hide_index=True)

            st.markdown("##### Confidence reliability")
            st.caption("Accuracy should increase from Low → High if the "
                       "confidence label is meaningful.")
            st.dataframe(view["confidence"], hide_index=True)

            st.markdown("##### Recommended ensemble weights (from this backtest)")
            st.json(view["recommended_weights"])

    st.divider()
    st.markdown("#### Probability calibration (applied to live predictions)")
    cm = store.calibration_metrics()
    if cm.get("n", 0) == 0:
        st.caption("No recorded results yet — calibration activates once you "
                   "submit real results in the 'Submit result' tab.")
    else:
        st.caption(f"Fit on {cm['n']} recorded results · temperature "
                   f"{cm['temperature']:.2f} · {'active' if cm['fitted'] else 'warming up'}")
        st.dataframe([
            {"metric": "ECE", "raw": cm["raw"]["ece"], "calibrated": cm["calibrated"]["ece"]},
            {"metric": "Brier", "raw": cm["raw"]["brier"], "calibrated": cm["calibrated"]["brier"]},
            {"metric": "LogLoss", "raw": cm["raw"]["log_loss"], "calibrated": cm["calibrated"]["log_loss"]},
        ], hide_index=True)

    st.divider()
    st.markdown("#### Goal-scorer backtest")
    if not getattr(provider, "has_scorer_data", False):
        st.caption("Switch to the **CSV** data source (with goalscorers.csv) to "
                   "backtest scorer predictions.")
    elif st.button("Run scorer backtest"):
        try:
            from worldcup_predictor.analysis import backtest_scorers
            r = backtest_scorers(provider, limit=600)
            if r.n_matches == 0:
                st.warning("Not enough scorer history to backtest.")
            else:
                st.caption(f"{r.n_matches} matches (hit = a predicted player scored)")
                st.dataframe([
                    {"model": "Recency-weighted", "top-1 %": round(r.top1_hit_rate * 100, 1),
                     "top-3 %": round(r.top3_hit_rate * 100, 1)},
                    {"model": "Career-totals baseline", "top-1 %": round(r.baseline_top1 * 100, 1),
                     "top-3 %": round(r.baseline_top3 * 100, 1)},
                ], hide_index=True)
        except Exception as e:                   # noqa: BLE001
            st.error(ui.friendly_error(e))

    st.divider()
    st.markdown("#### Tune ensemble weights (minimise log-loss)")
    if st.button("Optimise & save weights"):
        try:
            from worldcup_predictor.analysis import optimize_ensemble_weights
            res = optimize_ensemble_weights(provider)
            if res.get("n", 0) == 0:
                st.warning("No historical matches to tune on (try Mock source).")
            else:
                store.set_tuned_weights(res["weights"])
                st.success(f"Saved. Log-loss {res['baseline_log_loss']:.3f} "
                           f"(equal) → {res['tuned_log_loss']:.3f} (tuned, "
                           f"regularised; raw optimum {res['raw_log_loss']:.3f}).")
                st.json({k: round(v, 3) for k, v in res["weights"].items()})
        except Exception as e:                   # noqa: BLE001
            st.error(ui.friendly_error(e))
