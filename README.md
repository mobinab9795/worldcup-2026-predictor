# World Cup 2026 Match Prediction Bot ⚽

A **probabilistic, self-learning** match predictor. It suggests upcoming
fixtures (so you don't type team names), returns the chance of each outcome,
the most likely scoreline, and the most likely goal scorer, gives **two
predictions per match** (a conservative call and an uncertainty-aware
alternative), and **learns from results** you feed back in.

> Predictions are probabilities, **not guarantees**. The model tells you which
> result is *more likely*, never which result *will* happen.

```
py main.py                              # suggest fixtures -> pick one -> predict
py main.py fixtures                     # list suggested upcoming fixtures
py main.py predict "Brazil" "Japan"     # ad-hoc prediction
py main.py predict --host Brazil "Brazil" "France"
py main.py result WC26-G-02 3 1         # record a played match -> evaluate + learn
py main.py result WC26-G-02 3 1 --scorers "Vinicius Junior, Raphinha"
py main.py report                       # accuracy + learned corrections so far
py main.py teams                        # list known teams
py demo_learning.py                     # watch the predict->evaluate->learn loop
```

The core model uses **only the Python standard library** — no install needed.
(`pytest` is optional, for the test suite.)

## Two ways to use it

### Command line (zero install)

```
py main.py                              # suggest fixtures -> pick one -> predict
py main.py predict "Brazil" "Japan"     # ad-hoc prediction (ensemble)
py main.py predict "Brazil" "France" --knockout   # + extra-time/penalties/advance
py main.py result WC26-G-02 3 1         # record a played match -> evaluate + learn
py main.py calibrate                    # fit probability calibration (raw vs calibrated)
py main.py tune                         # optimise ensemble weights on log-loss
py main.py report                       # accuracy + learned corrections + model comparison
py main.py backtest                     # backtest all models + calibration + reliability
py main.py --source csv fixtures        # REAL World Cup 2026 fixtures (free dataset)
py main.py --source csv predict "Argentina" "Brazil"   # real-data prediction + scorers
py main.py --source csv scorer-backtest # validate goal-scorer predictions
```

(Full CLI reference is the command block above and the API section below.)

### Web UI (for non-technical users)

A point-and-click [Streamlit](https://streamlit.io) front end over the *same*
engine, providers, store and evaluation logic — no model logic is duplicated.

```bash
py -m pip install streamlit      # one-time
py -m streamlit run app.py       # opens http://localhost:8501
```

In the browser you can:

- pick the **data source** (Mock / API / Auto) and enter an API key in the sidebar;
- **view upcoming fixtures** and **select one** (or type two teams);
- **generate a prediction** and see the win/draw/win probabilities, the
  **conservative** and **alternative** predictions, the **predicted score**,
  the **likely goal scorer**, a **confidence level** badge, and the explanation;
- **submit an actual result** (typed in, or **fetched from the API**) to
  **trigger post-match evaluation** and learning;
- browse **prediction history** and the **model performance report**;
- open the **Models** tab to run a **backtest** and see the model-comparison
  table, calibration (reliability) and confidence-reliability analysis.

The UI surfaces clear messages for a missing API key, rate limits, network
failures, missing player data, and not-yet-finished matches. The CLI keeps
working independently — the two share the same `prediction_store.json`.

---

## Deploy as a public web app

The app is deployment-ready: it auto-downloads the free dataset at runtime
(the data is gitignored), bridges Streamlit secrets to the config layer, and
keeps all writes in a writable temp dir so it works on a read-only/ephemeral
cloud filesystem. **It needs no API key — it runs on free CSV data by default.**

### Test locally first (Windows / Command Prompt)

```cmd
cd /d C:\Users\m.barati\worldcup-predictor
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

Open the printed URL (usually http://localhost:8501). Confirm the **About**,
**Predict**, and **Full report** tabs work, then deploy.

### Option A — Streamlit Community Cloud (recommended, free)

Step by step (no coding):

1. **Put the project on GitHub** (public repo). In Command Prompt:
   ```cmd
   cd /d C:\Users\m.barati\worldcup-predictor
   git init
   git add .
   git commit -m "World Cup 2026 predictor"
   ```
   Create an empty repo on github.com, then run the two `git remote add` /
   `git push` lines GitHub shows you. (The dataset and secrets are gitignored,
   so nothing large or private is uploaded.)
2. Go to **https://share.streamlit.io** and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Pick your repo, branch `main` (or `master`), and set **Main file path** to
   `app.py`. Under *Advanced settings* choose **Python 3.12**.
5. *(Optional)* If you want the live API source, open **Advanced settings →
   Secrets** and paste:
   ```toml
   API_FOOTBALL_KEY = "your_key_here"
   ```
   Skip this to run on free CSV data.
6. Click **Deploy**. First build takes a few minutes (it installs Streamlit
   and downloads the dataset on first load).

**Your URL** will look like:
`https://<your-app-name>.streamlit.app` (you choose the name; it's public).

### Option B — Render (free web service)

1. Push to GitHub (as above).
2. https://render.com → **New → Web Service** → connect the repo.
3. **Build command:** `pip install -r requirements.txt`
   **Start command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
   (a `Procfile` with this is already included).
4. Add `API_FOOTBALL_KEY` under **Environment** only if you want the API source.
5. Deploy. URL looks like `https://<name>.onrender.com`.

### Option C — Railway

1. Push to GitHub. 2. https://railway.app → **New Project → Deploy from GitHub**.
3. Railway uses the included `Procfile` automatically. 4. Add `API_FOOTBALL_KEY`
under **Variables** if desired. URL looks like `https://<name>.up.railway.app`.

### Secrets management

- **Never commit keys.** `.streamlit/secrets.toml` is gitignored; use the
  committed `.streamlit/secrets.toml.example` as a template.
- **Local:** copy it to `.streamlit/secrets.toml` and fill in, or set an env
  var (`setx API_FOOTBALL_KEY "…"`).
- **Cloud:** paste the keys into the host's Secrets/Environment box. The app
  bridges them into the config layer automatically.

### Free-hosting limitations

- **Streamlit Cloud:** the app **sleeps after inactivity** (first visit then
  takes ~30s to wake), ~1 GB RAM, and is **public**. Writes (recorded results,
  learning) are **ephemeral** — they reset when the container restarts. The
  prediction model and reports are unaffected.
- **Render/Railway free tiers** similarly sleep and have limited hours/RAM.
- The dataset is fetched on first load (a few MB); if GitHub is unreachable the
  app falls back to the Mock source with a warning.

---

## How the model learns after matches are played

When a fixture you predicted is played, the dataset row flips from "no score"
to a real result. The bot detects this and learns from it — in two ways.

### Automatic (recommended)

**Web app:** open the **✅ Results** tab → click **🔄 Refresh latest results**.
It re-downloads `results.csv` + `goalscorers.csv`, finds every stored
prediction whose fixture is now completed, evaluates it, and updates the
learning + calibration store. It then shows the newly evaluated matches and
the updated **accuracy, Brier, log-loss and calibration ECE**. Safe to click
repeatedly (already-evaluated matches are skipped).

**Command line:**
```cmd
:: refresh the dataset, then auto-evaluate every now-completed prediction
curl -o datasets\results.csv      https://raw.githubusercontent.com/martj42/international_results/master/results.csv
curl -o datasets\goalscorers.csv  https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv
py main.py --source csv update
```

> Only predictions you **stored** are auto-evaluated — i.e. ones made in the
> **Predict** tab (or `py main.py --source csv predict … --fixture-id …`). The
> downloadable Full report does not store predictions.

### What "learning" actually does

Each evaluated result updates two things:
1. **Per-team corrections** — the model nudges each team's attack/defence
   toward what actually happened (a low-rate EWMA), so future expected goals
   improve.
2. **Probability calibration** — once ≥10 results are recorded, a temperature
   calibrator is fit on the raw vs actual outcomes and **applied** to future
   predictions; `calibrate` shows raw vs calibrated ECE/Brier/log-loss.

### Manual entry (still available)

If you know a score the dataset hasn't published yet, the **✅ Results** tab's
**✍️ Submit a result manually** section (or `py main.py result <id> <a> <b>
--scorers "…"`) records it the same way.

### Ephemeral cloud storage — keep your history

On free hosting the learning store is **wiped when the app restarts**. To keep
it: in the **✅ Results** tab use **⬇️ Export history (JSON)** to download it,
and **⬆️ Import history** to restore it after a restart. Locally the store
persists in `prediction_store.json`.

## Three headline capabilities

1. **Suggested fixtures.** `py main.py` lists upcoming matches and lets you
   pick one by number — no need to know or type team names. (`upcoming_fixtures()`
   on the data provider; swap in a real schedule endpoint later.)
2. **Two predictions per match.** A **conservative** call (the single most
   likely outcome + score) and an **alternative** (the second-most-likely
   outcome — typically the upset or the draw) so the genuine uncertainty is
   visible, not hidden behind one number.
3. **Learn from results.** After a match, `result` compares the prediction to
   reality, stores an evaluation (outcome hit, exact-score hit, Brier, log-loss,
   goal MAE, scorer hit), and updates per-team corrections that feed back into
   future predictions. `report` shows accumulated accuracy and the learned
   corrections.

---

## Output format

```
Match:                 Czech Republic vs South Korea
Predicted Winner:      Draw
Czech Republic Win Probability:  33.4%
Draw Probability:                36.0%
South Korea Win Probability:     30.6%
Predicted Score:       0-0
Likely Goal Scorer:    Patrik Schick (Czech Republic, ~30% to score)
Explanation:           ...
```

---

## Architecture

The code is layered so that **real data can replace the mock data without
touching the model**:

```
worldcup_predictor/
├── data/
│   ├── provider.py        # DataProvider interface + models (Team/Player/MatchResult/Fixture)
│   └── mock_provider.py   # sample data + sample fixtures; swap for an API later
├── model/
│   ├── strength.py        # recency-weighted, shrinkage-regularised, xG-blended,
│   │                      #   opponent-adjusted attack/defence ratings
│   ├── poisson.py         # Dixon-Coles bivariate Poisson scoreline model
│   ├── elo.py             # football Elo (margin-of-victory, opponent-adjusted)
│   ├── form.py            # recent-momentum model
│   ├── ensemble.py        # blend Dixon-Coles + Elo + Form, auto-weighting
│   ├── probs.py           # shared W/D/L maths + confidence label (single source)
│   └── scorer.py          # per-player "probability to score" model (xG/xA aware)
├── analysis/
│   ├── calibration.py     # reliability bins, ECE, confidence-reliability
│   └── backtest.py        # walk-forward backtest + model comparison
├── learning/
│   ├── evaluation.py      # score a prediction vs the real result (Brier, log-loss, ...)
│   └── store.py           # predictions/results + per-team corrections + per-model perf
├── config.py              # provider selection from env/CLI + graceful fallback
├── ui_helpers.py          # pure, testable adapters for the web UI (no Streamlit import)
└── engine.py              # orchestrates data -> strengths -> goals -> dual scenarios
main.py                    # CLI: fixtures menu, predict, result, report
app.py                     # Streamlit web UI (thin layer over the same engine/store)
demo_learning.py           # end-to-end demo of the feedback loop
tests/                     # test_predictor.py, test_api_provider.py, test_ui_helpers.py
```

The engine depends **only** on the abstract `DataProvider`. Two concrete
implementations ship today:

- **`MockDataProvider`** — offline sample data; the default, used for tests
  and development.
- **`APIFootballProvider`** — live data from
  [API-Football](https://www.api-football.com) (api-sports.io / RapidAPI).

Both satisfy the same interface, so the model, learning loop and CLI are
identical regardless of source.

---

## Real football data (API-Football)

The bot runs on **mock data by default** and only calls the API when you opt
in, so you can develop and test entirely offline.

### Get and set an API key

1. Create a free account at <https://www.api-football.com> (api-sports.io) or
   subscribe via RapidAPI. Free tier ≈ 100 requests/day.
2. Set the key as an environment variable (the bot reads
   `API_FOOTBALL_KEY`, `APISPORTS_KEY`, or `RAPIDAPI_KEY`):

   ```bash
   # Windows (cmd)         setx API_FOOTBALL_KEY "your_key_here"
   # Git Bash / Linux      export API_FOOTBALL_KEY="your_key_here"
   ```

   Optional extra settings:

   | Variable | Default | Purpose |
   |---|---|---|
   | `WORLDCUP_PROVIDER` | `mock` | `mock` \| `api` \| `auto` (api if a key exists) |
   | `API_FOOTBALL_HOST` | `v3.football.api-sports.io` | use the RapidAPI host if subscribed there |
   | `API_FOOTBALL_SEASON` | `2026` | season used for player stats |
   | `API_FOOTBALL_LEAGUE` | _(unset)_ | league id to scope `fixtures`/`teams` (e.g. the World Cup) |
   | `API_FOOTBALL_CACHE` | `api_cache.json` | cache file path |

### Choose the provider

Per command with `--source`, or globally with `WORLDCUP_PROVIDER`:

```bash
py main.py --source mock predict "Brazil" "Japan"     # force offline
py main.py --source api  fixtures                     # live upcoming fixtures
py main.py --source api  predict "Brazil" "Japan"     # prediction from live data
py main.py --source api  result 868207 --fetch        # pull real final score + scorers -> evaluate + learn
py main.py --source auto ...                          # api if a key is set, else mock
```

If you request `--source api` without a key, the bot prints a notice and
**falls back to mock** rather than failing.

### Caching

Every API response is cached to `api_cache.json` with a per-endpoint TTL
(team ids ~7 days, player stats ~24h, recent results ~6h, upcoming fixtures
~1h, live results ~5 min). Re-running a command reuses cached data instead of
spending quota. Delete the file to force a refresh.

### Error handling

Typed exceptions (`worldcup_predictor/data/errors.py`) cover the real-world
failure modes, and the CLI degrades gracefully for each:

| Situation | Behaviour |
|---|---|
| Rate limit / quota (HTTP 429 or quota error) | `RateLimitError` → message suggesting retry or `--source mock` |
| Team can't be resolved | `TeamNotFoundError` (also a `KeyError`) → "team not found" hint |
| No squad/player data | `PlayerDataUnavailable` → surfaced; squad-based features degrade |
| Postponed / cancelled / not-yet-played | `MatchNotFinishedError` → "cannot evaluate yet" (status shown) |
| Network / DNS / timeout | `NetworkError` → reported; suggests offline fallback |

### Known limitations

- **Free-tier quota** (~100 req/day) is small. One full prediction touches
  several endpoints (team search ×2, recent results ×2, squads ×2); caching
  mitigates this but heavy use needs a paid plan.
- **`list_teams()` on the API** isn't a cheap "all teams" call — it returns the
  configured league's teams (if `API_FOOTBALL_LEAGUE` is set) or just the names
  resolved so far this session. The engine no longer needs it (it uses
  `population_baseline()`), but the `teams` command is therefore limited.
- **Population baseline** is supplied as a constant (~1.4, the long-run
  international average) rather than computed from a live league sample, to
  avoid fetching every team on each run.
- **Recent form for players** (`recent_goals`) isn't populated from the API
  (no single cheap endpoint); the goal-scorer model relies on season
  goals-per-90 and penalty duty, which the API does provide.
- **Squad-position / penalty-taker** flags are heuristics from season stats,
  not official team-sheet roles.
- World Cup 2026 fixtures may not be present in the API until the draw/schedule
  is published; until then use `--source mock` or another league id.

---

## Advanced modelling

The predictor is an **ensemble** with calibration tooling. All ten of the
following are implemented and tested:

| # | Capability | Where |
|---|---|---|
| 1 | **Expected Goals (xG)** | `MatchResult.xg_*`; `strength.py` blends goals↔xG (`XG_BLEND`) for a less noisy rating |
| 2 | **Expected Assists (xA)** | `Player.xa`; `scorer.py` lifts a creator's scoring share by xA/90 |
| 3 | **Football Elo** | `model/elo.py` — margin-of-victory multiplier, home advantage, trained on history |
| 4 | **Opponent-adjusted ratings** | Elo is opponent-adjusted by construction; its ratings also feed `strength.py`'s opponent adjustment (scoring vs a strong defence counts more) |
| 5 | **Ensemble** (Dixon-Coles + Elo + Form) | `model/ensemble.py` blends three independent W/D/L estimates |
| 6 | **Auto-weighting** | `store.get_model_weights()` ↔ `ensemble.auto_weights()` — inverse-log-loss weights learned from recorded results (equal during a warm-up) |
| 7 | **Calibration reports** | `analysis/calibration.py` — reliability bins + **ECE** (Expected Calibration Error), Brier, log-loss |
| 8 | **Backtesting** | `analysis/backtest.py` — walk-forward replay over historical matches |
| 9 | **Model-comparison dashboard** | `py main.py backtest` and the Streamlit **Models** tab compare every model side by side |
| 10 | **Confidence reliability** | `analysis/calibration.confidence_reliability` — verifies accuracy rises High → Medium → Low |

### How a prediction is built now

1. **Three component models** each produce a win/draw/loss distribution:
   - **Dixon-Coles** — bivariate Poisson on xG-blended, opponent-adjusted,
     recency-weighted goal rates (plus the learned per-team corrections).
   - **Elo** — opponent-adjusted quality from match history (provisional
     rating bootstrapped from team strength when a side is unrated).
   - **Form** — pure recent momentum (points + goal difference), decorrelated
     from the other two so it adds real signal.
2. The **ensemble** blends them. Weights are **equal until enough results are
   recorded**, then shift automatically toward whichever models have the
   lowest log-loss.
3. The exact scoreline and goal-scorer still come from the Dixon-Coles matrix
   (the only component with a full scoreline distribution), kept consistent
   with the ensemble's most likely outcome.
4. A **confidence** label (High/Medium/Low) is derived from the leading
   probability and its margin — and `backtest`/`report` let you *check* that
   label is honest.

### Why accuracy is expected to improve

- **Ensembles beat any single model** when the components are decorrelated:
  errors that are independent across Dixon-Coles, Elo and Form partly cancel,
  lowering variance and log-loss. The backtest reports each model so you can
  see the ensemble is competitive with (usually better than) the best single
  model on a representative sample.
- **xG is a leading indicator**: blending it in de-noises fluke scorelines
  (a 4-0 win that was really a 2-xG game stops inflating a rating), which
  improves out-of-sample calibration.
- **Opponent adjustment + Elo** stop a team's record being flattered by a
  weak schedule — beating Brazil counts more than beating a minnow.
- **Auto-weighting** means the system keeps shifting trust toward whatever is
  actually working on your data, instead of a fixed guess.
- **Calibration + confidence reliability** turn "accuracy" into *trustworthy
  probabilities*: a stated 70% should happen ~70% of the time. Lower ECE is
  the goal, and the tooling makes regressions visible.

> Honesty note: the offline mock dataset is tiny, so the backtest numbers are
> illustrative. The point is the *machinery* — on a full historical feed
> (via the API provider) the ensemble, calibration and auto-weighting are
> where measurable accuracy/calibration gains come from. The Elo component of
> the backtest is fully walk-forward; Dixon-Coles/Form read a current team
> snapshot (documented in `backtest.py`) and become fully point-in-time once a
> dated historical store is supplied.

---

## Built for real World Cup 2026 forecasting

The system is tuned for forecast *accuracy*, not feature count. The pieces
below are the ones that move log-loss / Brier / calibration.

### Applied calibration (not just measured)
A **temperature-scaling calibrator** (`analysis/calibration.py`) is fit on the
accumulated (prediction, result) pairs and **applied to every live
prediction** once enough results exist (min 10). It's fit on the *raw*
ensemble output (storing calibrated probabilities would create a feedback
loop), and `calibrate` / `backtest` show **raw vs calibrated ECE, Brier and
log-loss** side by side. On the bundled data calibration improves all three
(e.g. ECE 0.22 → 0.12). Each prediction is tagged `calibrated` / `uncalibrated`.

### World Cup-specific knockout logic
Group games use the 90-minute W/D/L. **Knockout** games (`--knockout`, or
auto-detected from a fixture's stage) additionally project, via
`model/knockout.py`:
- probability the tie goes to **extra time** (= P(draw after 90)),
- probability it goes to a **penalty shootout**,
- **P(each team advances)** and the **team most likely to advance**.
Extra time compresses the favourite's edge; shootouts are modelled as near
coin-flips — both grounded in how knockout football actually behaves.

### Tuned on history (component analysis + parameter optimisation)
`optimize_model.py` runs a leakage-free, ~5,000-match walk-forward
optimisation against log-loss. Findings baked into the defaults:
- **Elo is the dominant component** for international outcomes; **Dixon-Coles**
  adds a little (and supplies the scoreline + scorer); the **Form model was
  hurting** an equal-weight blend. Default weights are therefore Elo-heavy
  (`ensemble.DEFAULT_WEIGHTS` = DC 0.10 / Elo 0.85 / Form 0.05).
- **Elo K lowered 32 → 20** (more stable ratings over deep history) and
  **strength decay 0.85 → 0.95** (longer memory; international form is noisy).
- Net: ensemble log-loss **0.93 → ~0.87** and Brier **0.55 → 0.51** on the
  backtest; calibration is already near-perfect (ECE ≈ 0.01, temperature ≈ 1).
  Re-run `py optimize_model.py` to reproduce.

### Parameter optimisation on proper scoring rules
`tune` grid-searches the ensemble weights to **minimise backtest log-loss**
(not accuracy), then **shrinks toward equal weights by sample size** so a tiny
backtest can't overfit to a 100%-on-one-model solution. Tuned weights persist
and are used by live predictions.

### Match-day readiness & data-quality warnings
- **Player availability**: injured/suspended players are excluded from the
  goal-scorer model (the biggest single match-day swing). The API provider
  pulls the injuries endpoint; squads are flagged accordingly.
- **Warnings**: every prediction lists what to distrust — *"No confirmed
  lineup available yet"*, *"No xG data available for X"*, *"Using sample
  (mock) data"*, *"Limited recent-form data"*, *"Probabilities uncalibrated"*.
- **Last updated**: each prediction is timestamped (UTC). Re-running near
  kickoff refreshes lineups/injuries (short cache TTLs on the volatile
  endpoints) and updates the timestamp.

### Bookmaker odds as a benchmark (never advice)
When odds are available, decimal odds are **de-vigged** into implied
probabilities (`analysis/market.py`) and shown next to the model's, and
`market_comparison` scores model vs market on log-loss/Brier. Used purely as a
calibration reference and sanity check — **no betting recommendations**.

### Real data with no paid API (recommended): the CSV provider
`CSVHistoricalProvider` runs the whole system on the free public
[martj42 international-results dataset](https://github.com/martj42/international_results)
— ~49k real internationals (1872–present), the **real World Cup 2026 fixture
list**, plus ~47k goal-scorer records. Download once:

```bash
curl -o datasets/results.csv      https://raw.githubusercontent.com/martj42/international_results/master/results.csv
curl -o datasets/goalscorers.csv  https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv
```

then use `--source csv` (or pick **CSV** in the web app). It supplies real
recent form, Elo history, upcoming fixtures and goal-scorer profiles — the
practical way to run a genuine personal model without a paid API.

### Real goal-scorer prediction
With `goalscorers.csv` present, each team's scorers are profiled from real
historical goals, **recency-weighted** (recent goals count for more), with
penalty-taker detection. The output shows the **most likely scorer**, the
**top 3**, and a **scorer confidence** level; if a team has too few goal
records it shows a warning instead of an unreliable guess. The model carries
no minutes data in this feed, so the recency-weighted goal tally is used
directly as each player's scoring share (`Player.scoring_weight`); a
player-stats API instead supplies minutes and the per-90 path — both flow
through the same `rank_scorers`. `scorer-backtest` validates it walk-forward
against a career-totals baseline (the recency model roughly doubles top-3 hit
rate on real data). **Limitations:** no appearances/minutes (so no true
goals-per-90), no per-goal opponent-strength weighting, and the dataset has
some name inconsistencies (accented spellings can split one player).

### Free datasets: what's worth adding (and what isn't)
A review of free, legal data for **international** football (most public xG/
stats sources are club-only):

| Data | Free & legal? | Source | Verdict for WC2026 |
|---|---|---|---|
| Match results | ✅ CC-BY | [martj42](https://github.com/martj42/international_results) | **Core** (already used) |
| Goal scorers | ✅ CC-BY | martj42 `goalscorers.csv` | **Used** (scorer model) |
| Elo ratings | ✅ (we compute it) | in-house from results | **Used** — external Elo redundant |
| **Bookmaker odds** | ⚠️ free-tier/manual | [the-odds-api](https://the-odds-api.com) free tier (500 credits/mo) or any site → `odds.csv` | **Integrated** — the one free signal that adds new info (prices in lineups/injuries/news) |
| FIFA rankings | ✅ CC0 | [Dato-Futbol](https://github.com/Dato-Futbol/fifa-ranking) | Available but **redundant** with our up-to-date Elo (and the free CSV ends 2024) — deliberately not wired in |
| xG / xA | ⚠️ historical only | [StatsBomb open-data](https://github.com/statsbomb/open-data) (2018/2022 WC, attribution, non-commercial) | Past tournaments only — **no value for forecasting WC2026 squads**; not added |
| Appearances / minutes | ❌ no free intl bulk feed | (FBref scraping prohibited) | Not added |
| Lineups / injuries / team news | ❌ paid API or ToS-protected | — | Not freely available |
| Squad market values | ❌ Transfermarkt ToS | — | Not freely available |

Bottom line: with a deep results-based Elo already built from free data, the
**only** free, legal addition that genuinely improves WC2026 accuracy is
**bookmaker odds**, used as a calibration/benchmark signal.

### Bookmaker odds via free CSV (no paid API)
Drop a `datasets/odds.csv` next to the results file (the CSV provider loads it
automatically) and the model shows de-vigged market probabilities beside its
own and flags the biggest disagreements (`market_comparison`). Format:

```
date,home_team,away_team,home_odds,draw_odds,away_odds,bookmaker
2026-06-11,Mexico,South Africa,1.55,3.90,6.00,example
```

Fill it from any free odds site by hand, or from the-odds-api's free tier.
This is a **benchmark/calibration signal only — never betting advice**.

### Real-data readiness (live API)
`APIFootballProvider` implements the live hooks the model needs: recent
results, squads, **injuries → availability**, **confirmed-lineup** detection,
**odds**, and head-to-head — all cached with per-endpoint TTLs and degrading
gracefully (typed warnings) when a datum is missing or the plan lacks it.
xG/xA flow through when present; otherwise the model falls back to goals and
says so. **Note:** xG, lineups and odds require paid API-Football tiers.

### Final output (every match)
90-minute W/D/L, predicted score, alternative scenario, likely goal scorer,
confidence level, ensemble breakdown, **data-quality warnings**, **last
updated** time, bookmaker benchmark — plus, for knockouts, the **team
projected to advance** with extra-time and shootout probabilities.

> Validation caveat: the offline dataset is small and partly synthetic, so the
> bundled calibration/backtest numbers are illustrative. The accuracy gains are
> realised on a real historical feed via the API provider, where these
> mechanisms (calibration, log-loss tuning, availability, odds benchmarking)
> apply unchanged.

---

## Methodology

### 1. Which methodology was selected

A **Dixon–Coles bivariate Poisson model** driven by **recency-weighted team
strength ratings**, plus a **Poisson "anytime scorer" model** for the goal
scorer.

The pipeline:

1. **Team strength** — from recent results we estimate two dimensionless
   ratings per team: an **attack** multiplier and a **defence** multiplier
   (1.0 = average). Recent matches are weighted more heavily via exponential
   decay, and long-run output is blended with short-term form so a hot/cold
   streak shifts the estimate without dominating it.
2. **Expected goals (λ)** — the classic relation
   `λ = baseline × attack(team) × defence(opponent)`, where `baseline` is the
   average goals a team scores in the population (anchored to the long-run
   international average of ~1.4 so a small/biased sample can't distort it).
   A small head-to-head nudge and an optional home-venue boost are applied.
3. **Scoreline distribution** — model each team's goals as Poisson(λ) and build
   the full score matrix. Apply the **Dixon–Coles low-score correction**, which
   fixes Poisson's well-documented under-prediction of 0-0/1-0/0-1/1-1 results
   (and therefore of **draws**). From the normalised matrix we read off
   P(win)/P(draw)/P(loss) and the most likely exact score.
4. **Goal scorer** — distribute a team's λ across its players by their share of
   attacking output (goals-per-90, nudged by recent form and a penalty-taker
   bump). Each player's goals are Poisson(λ_player), so the probability they
   score at least once is `1 − e^(−λ_player)`. The highest across both squads
   is the predicted scorer.

**Regularisation note.** Team ratings are **shrunk toward the league average
(1.0)** by an empirical-Bayes factor that scales with sample size. Without
this, a small run of lopsided games (e.g. beating minnows) makes a team look
like it both scores a lot *and* concedes almost nothing, which unrealistically
collapses expected goals when two such teams meet. Shrinkage regresses those
estimates back to realism; with a large dataset the raw value dominates.

### The two predictions (conservative vs. alternative)

Both come from the *same* score matrix — they are not two different models, so
they stay mutually consistent:

- **Conservative** = the most probable outcome region (home/draw/away) and the
  most likely exact score *within* that region.
- **Alternative** = the **second** most probable outcome region and its most
  likely score. Because the favourite usually tops the list, the alternative is
  naturally the upset or the draw — exactly the "less likely but plausible"
  scenario, surfaced with its own probability so you see how live it is.

This directly communicates uncertainty: in a tight tie the two probabilities
are close (the result is a coin-flip); in a mismatch the alternative's
probability is visibly small.

### The learning loop (evaluate → store → improve)

When a result comes in, the system:

1. **Evaluates** the stored prediction — outcome hit (conservative *and*
   alternative), exact-score hit, **Brier score** and **log-loss** on the 3-way
   probability vector, **goal MAE**, and scorer hit. These are the standard
   forecasting-error metrics; lower Brier/log-loss/MAE = better calibration.
2. **Stores** the evaluation in `prediction_store.json` (full history).
3. **Improves** future predictions via **online, decayed bias-correction**: for
   each team it keeps `attack` and `defence` multipliers, nudged after every
   match toward the observed ratio of actual to *predicted* goals using an
   exponential moving average. If the model keeps under-rating a team's attack,
   that multiplier drifts above 1.0 and future expected goals scale up. A low
   learning rate and tight clamps stop a single fluke result from overfitting —
   corrections accrue over many matches. This is essentially online gradient
   correction on each team's scoring/conceding rate, and it requires no
   retraining pipeline.

### 2. Why this methodology

- **It is the field standard.** The Poisson / Dixon–Coles family is the basis of
  most public football models and many betting markets — it is well-studied,
  well-calibrated, and battle-tested for exactly this problem.
- **It is genuinely probabilistic.** It produces a full distribution over every
  scoreline, not a single guess. Win/draw/loss probabilities and "most likely
  score" fall out of the same matrix and are mutually consistent.
- **Dixon–Coles fixes the draw problem.** A naïve independent-Poisson model
  systematically under-predicts draws and low scores; the τ correction repairs
  exactly the scorelines that matter most in tight international ties.
- **It is interpretable.** Every number traces back to a cause — form, attack
  vs. defence, expected goals — which is why the bot can *explain* its pick
  rather than emit a black-box probability.
- **It degrades gracefully and needs little data.** It works from basic match
  results (goals for/against), so it runs today on mock data and scales up
  cleanly as richer data is added.
- **The scorer model reuses the same λ**, keeping the scorer prediction
  consistent with the match prediction (a striker on the favoured, higher-λ
  side is correctly more likely to score).

### 3. What would improve accuracy in the future

**Better data sources**
- A real match-results API (e.g. API-Football, football-data.org) for full,
  current results across all qualified teams — drop-in via a new `DataProvider`.
- **Expected-goals (xG) data** (Opta/StatsBomb/FBref) instead of raw goals — xG
  is far less noisy and a much better predictor of future scoring.
- Detailed **player data**: minutes, xG/xA, shot volume, set-piece/penalty
  duties, and **injury/suspension/availability** feeds (a key striker being out
  should collapse his scoring probability to zero).
- **Lineup data** once teams are announced.

**Better modelling**
- **Opponent-strength-adjusted ratings** — weight results by who they came
  against (an Elo/Glicko or **Bayesian hierarchical** layer) so beating Brazil
  counts more than beating Gibraltar.
- **Time-decay calibration** — fit the decay rate empirically rather than fixing
  it, and fit the Dixon–Coles ρ per dataset.
- **Tournament context** — group-stage vs. knockout intensity, fatigue/rest
  days, travel, altitude, and **host-nation** effects.
- **Market signal** — blend in bookmaker odds, which aggregate huge amounts of
  information and are hard to beat.
- **Backtesting & calibration** — score the model with log-loss / Brier score
  and **reliability curves** on historical tournaments, then calibrate so a
  stated "70%" really happens ~70% of the time.
- **Extra-time / penalty-shootout** sub-models for knockout ties where a draw
  isn't a final result.
- **Mature the feedback loop**: the current online bias-correction is a
  lightweight, robust starting point. With enough recorded results it can be
  upgraded to a periodic **full refit** of the rating system (or a proper
  Bayesian update of team priors), plus automatic recalibration of the win/
  draw/loss probabilities against observed hit rates from `report`.

---

## Tests

```
py -m pytest          # if pytest is installed
py tests/test_predictor.py   # zero-dependency fallback runner
```
