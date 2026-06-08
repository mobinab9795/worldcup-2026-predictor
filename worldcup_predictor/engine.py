"""Prediction engine - orchestrates data -> strengths -> goals -> output.

Pipeline:
  1. Pull both teams (+ population baseline) from the DataProvider.
  2. Estimate attack/defence strengths with recency-weighted form.
  3. Convert strengths -> expected goals (lambda) for each side, with an
     optional small head-to-head nudge and venue handling. This is the
     deterministic BASE lambda.
  4. Apply LEARNED per-team corrections (from the PredictionStore feedback
     loop, if one is attached) to get the lambda actually used.
  5. Run the Dixon-Coles scoreline model -> outcome probabilities + score.
  6. Build TWO scenarios: a conservative (most-likely) prediction and an
     alternative (second-most-likely / upset) prediction.
  7. Run the goal-scorer model and package everything into a MatchForecast
     with a plain-English explanation and an uncertainty statement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from .data.provider import DataProvider
from .model.strength import estimate_strength, global_baseline, TeamStrength
from .model.poisson import predict_scoreline, ScorePrediction
from .model.scorer import rank_scorers, ScorerProb, scorer_confidence
from .model.elo import EloModel, HOME_ELO
from .model import form as form_model
from .model import ensemble as ensemble_model
from .model.knockout import knockout_projection, KnockoutProjection
from .analysis.market import implied_probabilities


# How strongly head-to-head history tilts expected goals (kept deliberately
# small - H2H is a weak signal relative to current form).
H2H_WEIGHT = 0.15
HOME_ADVANTAGE = 1.25   # applied only to a genuine host/home side (Poisson)
ELO_PROVISIONAL_SCALE = 300.0   # strength gap -> provisional Elo points


@dataclass
class Scenario:
    """One predicted scenario (conservative or alternative)."""

    label: str                 # "Conservative" | "Alternative"
    region: str                # "home" | "draw" | "away"
    outcome: str               # team name or "Draw"
    score: Tuple[int, int]
    outcome_prob: float        # P(this outcome region)
    score_prob: float          # P(this exact scoreline)
    rationale: str


@dataclass
class MatchForecast:
    team_a: str
    team_b: str
    strength_a: TeamStrength
    strength_b: TeamStrength
    score: ScorePrediction
    conservative: Scenario
    alternative: Scenario
    top_scorer: ScorerProb
    scorer_board: List[ScorerProb]
    explanation: str
    lambda_base_a: float
    lambda_base_b: float
    corrections_applied: bool
    fixture_id: Optional[str] = None
    # Ensemble outputs (authoritative headline probabilities).
    prob_home: float = 0.0
    prob_draw: float = 0.0
    prob_away: float = 0.0
    components: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    ensemble_weights: Dict[str, float] = field(default_factory=dict)
    confidence: str = "Medium"
    scorer_confidence: str = "Low"
    scoreline_options: List[Scenario] = field(default_factory=list)
    elo_a: Optional[float] = None
    elo_b: Optional[float] = None
    # Calibration + real-world readiness.
    raw_prob: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # pre-calibration
    calibrated: bool = False
    data_quality_warnings: List[str] = field(default_factory=list)
    updated_at: Optional[str] = None
    knockout: Optional[KnockoutProjection] = None
    market: Optional[Dict] = None        # bookmaker implied probs (benchmark)

    @property
    def predicted_winner(self) -> str:
        return self.conservative.outcome

    @property
    def outcome_label(self) -> str:
        return {"home": "Home Win", "draw": "Draw",
                "away": "Away Win"}.get(self.conservative.region, "?")

    @property
    def outcome_prob(self) -> float:
        return self.conservative.outcome_prob

    @property
    def displayed_coverage(self) -> float:
        """Combined probability of the displayed (top-3) scorelines."""
        return sum(s.score_prob for s in self.scoreline_options[:3])

    def to_snapshot(self) -> Dict:
        """Plain-dict snapshot stored at prediction time for later scoring."""
        return {
            "fixture_id": self.fixture_id,
            "team_a": self.team_a,
            "team_b": self.team_b,
            "lambda_base_a": self.lambda_base_a,
            "lambda_base_b": self.lambda_base_b,
            "lambda_a": self.score.lambda_a,
            "lambda_b": self.score.lambda_b,
            # Presented (calibrated) probabilities - what the user was shown.
            "prob_home": self.prob_home,
            "prob_draw": self.prob_draw,
            "prob_away": self.prob_away,
            # Raw (pre-calibration) ensemble blend - used to FIT the calibrator
            # (storing calibrated probs here would create a feedback loop).
            "raw_ensemble": list(self.raw_prob),
            # Per-model probabilities power auto-weighting + model comparison.
            "model_probs": {k: list(v) for k, v in self.components.items()},
            "ensemble_weights": self.ensemble_weights,
            "confidence": self.confidence,
            "calibrated": self.calibrated,
            "updated_at": self.updated_at,
            "stage": "knockout" if self.knockout else "group",
            "conservative": {
                "region": self.conservative.region,
                "outcome": self.conservative.outcome,
                "score": list(self.conservative.score),
            },
            "alternative": {
                "region": self.alternative.region,
                "outcome": self.alternative.outcome,
                "score": list(self.alternative.score),
            },
            "top_scorer": self.top_scorer.player,
        }


class MatchPredictor:
    """High-level API: give it a provider (and optional learning store)."""

    def __init__(self, provider: DataProvider, store=None):
        self.provider = provider
        self.store = store           # optional PredictionStore (feedback loop)
        self._baseline: Optional[float] = None
        self._elo: Optional[EloModel] = None
        self._opp_lookup: Optional[Dict[str, Tuple[float, float]]] = None

    def _elo_model(self) -> EloModel:
        if self._elo is None:
            self._elo = EloModel().fit(self.provider.historical_matches())
        return self._elo

    def _opponent_lookup(self) -> Dict[str, Tuple[float, float]]:
        """Opponent (attack, defence) proxy from Elo ratings, for opponent-
        strength-adjusted Poisson ratings. Empty when no Elo history."""
        if self._opp_lookup is None:
            strengths = self._elo_model().strength_lookup()
            # s>1 => strong: attacks more (attack=s) and concedes less (defence=2-s).
            self._opp_lookup = {name: (s, max(0.5, 2.0 - s))
                                for name, s in strengths.items()}
        return self._opp_lookup

    def _baseline_value(self) -> float:
        if self._baseline is None:
            # A provider may supply the league average directly (e.g. a remote
            # API, to avoid fetching every team). Otherwise compute it.
            supplied = self.provider.population_baseline()
            if supplied is not None:
                self._baseline = supplied
            else:
                teams = [self.provider.get_team(n) for n in self.provider.list_teams()]
                self._baseline = global_baseline(teams)
        return self._baseline

    def _h2h_adjustment(self, team_a: str, team_b: str) -> float:
        h2h = self.provider.head_to_head(team_a, team_b)
        if not h2h:
            return 1.0
        gf = sum(m.goals_for for m in h2h)
        ga = sum(m.goals_against for m in h2h)
        if gf + ga == 0:
            return 1.0
        share = gf / (gf + ga)
        return 1.0 + H2H_WEIGHT * (share - 0.5) * 2.0

    def _corrections(self, team: str) -> Dict[str, float]:
        if self.store is None:
            return {"attack": 1.0, "defence": 1.0, "n": 0}
        return self.store.get_corrections(team)

    def predict(self, team_a_name: str, team_b_name: str,
                host: Optional[str] = None,
                fixture_id: Optional[str] = None,
                knockout: bool = False) -> MatchForecast:
        a_canon = self.provider.resolve(team_a_name)
        b_canon = self.provider.resolve(team_b_name)
        if a_canon is None:
            raise KeyError(f"Team not found: {team_a_name!r}")
        if b_canon is None:
            raise KeyError(f"Team not found: {team_b_name!r}")

        team_a = self.provider.get_team(a_canon)
        team_b = self.provider.get_team(b_canon)
        baseline = self._baseline_value()

        # Opponent-strength-adjusted, xG-blended strength estimates.
        opp = self._opponent_lookup()
        sa = estimate_strength(team_a, baseline, opp_lookup=opp)
        sb = estimate_strength(team_b, baseline, opp_lookup=opp)

        # Deterministic BASE expected goals.
        lam_a = baseline * sa.attack * sb.defence
        lam_b = baseline * sb.attack * sa.defence

        h2h_a = self._h2h_adjustment(a_canon, b_canon)
        lam_a *= h2h_a
        lam_b *= (2.0 - h2h_a)

        if host == a_canon:
            lam_a *= HOME_ADVANTAGE
        elif host == b_canon:
            lam_b *= HOME_ADVANTAGE

        lam_base_a = max(0.15, min(5.0, lam_a))
        lam_base_b = max(0.15, min(5.0, lam_b))

        # Apply LEARNED corrections from the feedback loop.
        corr_a = self._corrections(a_canon)
        corr_b = self._corrections(b_canon)
        applied = self.store is not None and (corr_a["n"] > 0 or corr_b["n"] > 0)
        lam_used_a = lam_base_a * corr_a["attack"] * corr_b["defence"]
        lam_used_b = lam_base_b * corr_b["attack"] * corr_a["defence"]
        lam_used_a = max(0.15, min(5.0, lam_used_a))
        lam_used_b = max(0.15, min(5.0, lam_used_b))

        score = predict_scoreline(lam_used_a, lam_used_b)

        # ---- ENSEMBLE: blend Dixon-Coles + Elo + Form ----------------------
        components = self._component_probs(a_canon, b_canon, team_a, team_b,
                                          sa, sb, score, host)
        weights = (self.store.get_model_weights() if self.store is not None
                   else ensemble_model.default_weights())
        (rh, rd, ra2), eff_weights = ensemble_model.combine(components, weights)

        # ---- APPLY probability calibration (not just measure it) -----------
        calibrator = self.store.get_calibrator() if self.store is not None else None
        calibrated = bool(calibrator and calibrator.fitted)
        if calibrated:
            eh, ed, ea = calibrator.transform([rh, rd, ra2])
        else:
            eh, ed, ea = rh, rd, ra2

        # ---- top scorelines within the most likely outcome ----------------
        outcome_probs = {"home": eh, "draw": ed, "away": ea}
        options = self._build_scoreline_options(a_canon, b_canon, outcome_probs, score, n=3)
        conservative, alternative = options[0], options[1]
        confidence = self._confidence(conservative, alternative)

        # ---- World Cup knockout projection (90' -> ET -> shootout) ---------
        ko = (knockout_projection(a_canon, b_canon, eh, ed, ea)
              if knockout else None)

        # ---- data-quality warnings + bookmaker benchmark + timestamp -------
        warnings = self._data_quality_warnings(a_canon, b_canon, team_a, team_b,
                                              fixture_id, calibrated)
        market = self._market(fixture_id, warnings)
        updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        # ---- goal scorer ---------------------------------------------------
        scorers_a = rank_scorers(team_a, lam_used_a)
        scorers_b = rank_scorers(team_b, lam_used_b)
        board = sorted(scorers_a + scorers_b,
                       key=lambda r: r.prob_to_score, reverse=True)
        # No squad data (e.g. a results-only feed) -> placeholder, not a crash.
        top_scorer = board[0] if board else ScorerProb(
            player="(no player data)", team="", position="",
            prob_to_score=0.0, expected_goals=0.0, is_penalty_taker=False)
        scorer_records = (sum(p.goals or 0 for p in team_a.squad)
                          + sum(p.goals or 0 for p in team_b.squad))
        scorer_conf = scorer_confidence(board, scorer_records)

        elo = self._elo_model()
        explanation = self._explain(a_canon, b_canon, sa, sb, score,
                                    top_scorer, h2h_a, host, applied,
                                    conservative, alternative, eff_weights,
                                    (eh, ed, ea))

        return MatchForecast(
            team_a=a_canon, team_b=b_canon, strength_a=sa, strength_b=sb,
            score=score, conservative=conservative, alternative=alternative,
            top_scorer=top_scorer, scorer_board=board, explanation=explanation,
            lambda_base_a=lam_base_a, lambda_base_b=lam_base_b,
            corrections_applied=applied, fixture_id=fixture_id,
            prob_home=eh, prob_draw=ed, prob_away=ea,
            components=components, ensemble_weights=eff_weights,
            confidence=confidence, scoreline_options=options,
            elo_a=elo.rating(a_canon) if elo.has_rating(a_canon) else None,
            elo_b=elo.rating(b_canon) if elo.has_rating(b_canon) else None,
            raw_prob=(rh, rd, ra2), calibrated=calibrated,
            data_quality_warnings=warnings, updated_at=updated_at,
            knockout=ko, market=market, scorer_confidence=scorer_conf,
        )

    # ----------------------------------------------------------------------
    def _component_probs(self, a, b, team_a, team_b, sa, sb, score, host):
        """Per-model (home, draw, away) probabilities for the ensemble."""
        comps: Dict[str, Tuple[float, float, float]] = {}
        # 1) Dixon-Coles (goal-rate Poisson).
        comps["dixon_coles"] = (score.prob_home_win, score.prob_draw,
                                score.prob_away_win)
        # 2) Elo (opponent-adjusted quality); provisional rating if unrated.
        elo = self._elo_model()
        ra = (elo.rating(a) if elo.has_rating(a)
              else 1500.0 + ELO_PROVISIONAL_SCALE * (sa.attack - sa.defence))
        rb = (elo.rating(b) if elo.has_rating(b)
              else 1500.0 + ELO_PROVISIONAL_SCALE * (sb.attack - sb.defence))
        ra_eff = ra + (HOME_ELO if host == a else 0.0)
        rb_eff = rb + (HOME_ELO if host == b else 0.0)
        comps["elo"] = elo.probs_from_ratings(ra_eff, rb_eff)
        # 3) Form (recent momentum).
        comps["form"] = form_model.outcome_probs(team_a, team_b, host=host)
        return comps

    def _confidence(self, conservative: "Scenario",
                    alternative: "Scenario") -> str:
        from .model.probs import confidence_from
        return confidence_from(conservative.outcome_prob,
                               conservative.outcome_prob - alternative.outcome_prob)

    def _data_quality_warnings(self, a, b, team_a, team_b, fixture_id,
                               calibrated) -> List[str]:
        """Surface anything that should lower trust in this prediction."""
        w: List[str] = []
        if not self.provider.is_live():
            w.append("Not live data (historical/sample snapshot) - lineups, "
                     "injuries and team news are not reflected.")
        # Lineup / availability.
        try:
            confirmed = self.provider.lineup_confirmed(fixture_id)
        except Exception:
            confirmed = None
        if confirmed is False:
            w.append("No confirmed lineup available yet - predicted from the "
                     "full squad; refresh near kickoff for team news.")
        elif confirmed is None:
            w.append("Lineup / availability not confirmed.")
        # Per-team data gaps.
        for team in (team_a, team_b):
            if not team.squad:
                w.append(f"No player data for {team.name} - goal-scorer "
                         "prediction unavailable.")
            else:
                records = sum(p.goals or 0 for p in team.squad)
                if records < 8:
                    w.append(f"Insufficient scorer data for {team.name} "
                             f"({records} historical goals) - scorer prediction "
                             "is low-confidence.")
                unavailable = [p for p in team.squad if not getattr(p, "available", True)]
                if unavailable:
                    w.append(f"{team.name}: {len(unavailable)} player(s) "
                             "unavailable (injured/suspended).")
            if not any(m.xg_for is not None for m in team.recent_matches):
                w.append(f"No xG data available for {team.name} - using goals only.")
            if len(team.recent_matches) < 4:
                w.append(f"Limited recent-form data for {team.name} "
                         f"({len(team.recent_matches)} matches).")
        if not calibrated:
            w.append("Probabilities are uncalibrated - record more results to "
                     "calibrate (run 'calibrate').")
        return w

    def _market(self, fixture_id, warnings: List[str]) -> Optional[Dict]:
        """Bookmaker implied probabilities as a benchmark (never advice)."""
        try:
            odds = self.provider.get_odds(fixture_id)
        except Exception:
            odds = None
        if not odds:
            warnings.append("No bookmaker odds available for this match.")
            return None
        implied = implied_probabilities(odds.home, odds.draw, odds.away)
        if not implied:
            return None
        return {"implied": implied, "bookmaker": odds.bookmaker,
                "decimal": [odds.home, odds.draw, odds.away]}

    # ----------------------------------------------------------------------
    def _outcome_name(self, region: str, a: str, b: str) -> str:
        return {"home": a, "draw": "Draw", "away": b}[region]

    def _build_scoreline_options(self, a: str, b: str,
                                 outcome_probs: Dict[str, float],
                                 score: ScorePrediction,
                                 n: int = 3) -> List[Scenario]:
        """The n most likely SCORELINES within the most likely outcome
        category (from the ensemble). The scorelines come from the Dixon-Coles
        matrix; the outcome category and its probability come from the
        ensemble blend. options[0] is the primary, the rest are alternatives."""
        ranked = sorted(outcome_probs.items(), key=lambda kv: kv[1], reverse=True)
        region, region_prob = ranked[0]
        outcome_name = self._outcome_name(region, a, b)

        labels = ["Primary", "Alternative #1", "Alternative #2", "Alternative #3"]
        options: List[Scenario] = []
        for idx, (sc, p) in enumerate(score.top_scores_in(region, n)):
            options.append(Scenario(
                label=labels[idx] if idx < len(labels) else f"Alternative #{idx}",
                region=region, outcome=outcome_name, score=sc,
                outcome_prob=region_prob, score_prob=p,
                rationale=("Most likely exact scoreline within the most likely "
                           "outcome." if idx == 0 else
                           "Another plausible scoreline within the same outcome."),
            ))
        while len(options) < 2:        # guarantee primary + an alternative
            options.append(options[-1])
        return options

    def _explain(self, a, b, sa, sb, score, scorer, h2h_a, host, applied,
                 conservative, alternative, weights, ens_probs) -> str:
        parts: List[str] = []
        parts.append(
            f"{a} go in on {sa.form_label} form "
            f"({sa.form_points_per_game:.1f} pts/game over the last 5), "
            f"scoring {sa.avg_scored:.1f} and conceding {sa.avg_conceded:.1f} "
            f"per game; {b} are on {sb.form_label} form "
            f"({sb.form_points_per_game:.1f} pts/game), "
            f"scoring {sb.avg_scored:.1f} and conceding {sb.avg_conceded:.1f}."
        )
        parts.append(
            f"Dixon-Coles expects about {score.lambda_a:.1f} goals for {a} "
            f"and {score.lambda_b:.1f} for {b}."
        )
        wtxt = ", ".join(f"{k.replace('_', '-')} {v*100:.0f}%"
                         for k, v in weights.items())
        parts.append(f"The final numbers blend three models ({wtxt}): "
                     "Dixon-Coles, an opponent-adjusted Elo, and recent form.")
        if applied:
            parts.append("Expected goals include learned corrections from "
                         "past prediction errors.")
        if abs(h2h_a - 1.0) > 1e-6:
            favoured = a if h2h_a > 1.0 else b
            parts.append(f"Head-to-head history slightly favours {favoured} "
                         "and was folded in as a minor adjustment.")
        if host in (a, b):
            parts.append(f"{host} were treated as the home side (venue boost applied).")
        eh, ed, ea = ens_probs
        parts.append(
            f"That yields {eh*100:.0f}% / {ed*100:.0f}% / {ea*100:.0f}% "
            f"for {a} win / draw / {b} win. Conservative call: "
            f"{conservative.outcome} ({conservative.score[0]}-{conservative.score[1]}); "
            f"alternative to watch: {alternative.outcome} "
            f"({alternative.score[0]}-{alternative.score[1]}, "
            f"~{alternative.outcome_prob*100:.0f}%)."
        )
        pk = " (and the designated penalty taker)" if scorer.is_penalty_taker else ""
        parts.append(
            f"{scorer.player} is the most likely scorer at "
            f"~{scorer.percent:.0f}%: he has the highest goals-per-90 in his "
            f"squad, is in recent scoring form{pk}, and plays for the side the "
            f"model expects to create more."
        )
        return " ".join(parts)
