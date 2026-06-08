"""Persistent prediction store + online feedback learning.

Responsibilities:
  1. Save each prediction snapshot at prediction time (keyed by fixture id).
  2. When the real result arrives, evaluate the stored prediction, append
     the evaluation to history, and UPDATE the learned corrections.
  3. Expose the learned corrections to the engine so future predictions
     improve, and expose aggregate accuracy for reporting.

How the learning works (deliberately simple and robust to small samples):

  For every team we keep two multiplicative corrections, `attack` and
  `defence`, both starting at 1.0. After a match we compare the model's
  *uncorrected* expected goals (`lambda_base`) with what actually happened
  and nudge the corrections toward the observed ratio with an exponential
  moving average:

      target = (actual_goals + S) / (lambda_base + S)      # S = smoothing
      correction <- (1-alpha)*correction + alpha*target

  So if the model keeps under-rating a team's attack, its `attack`
  correction drifts above 1.0 and future predictions scale that team's
  expected goals up. Corrections are clamped to a tight band to prevent a
  few fluke results from overfitting. This is essentially online,
  decayed bias-correction on each team's scoring/conceding rate.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

from .evaluation import evaluate_prediction, MatchEvaluation
from ..model import ensemble as ensemble_model
from ..analysis.calibration import TemperatureCalibrator, calibration_comparison


# Store lives at the project root next to main.py by default.
_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_STORE_PATH = os.path.join(os.path.dirname(_PKG_DIR), "prediction_store.json")

# Learning hyper-parameters.
ALPHA = 0.15          # EMA learning rate (low = gradual, resists overfitting
                      # to a single fluke result; corrections build over many matches)
SMOOTHING = 0.40      # pseudo-goals so 0-0 results don't cause wild ratios
CORR_MIN = 0.70       # clamp each correction to a tight, anti-overfit band
CORR_MAX = 1.40


def _clamp(x: float) -> float:
    return max(CORR_MIN, min(CORR_MAX, x))


class PredictionStore:
    def __init__(self, path: str = DEFAULT_STORE_PATH):
        self.path = path
        self.data: Dict = {"predictions": {}, "evaluations": [], "corrections": {}}
        self._load()

    # -- persistence -------------------------------------------------------
    def _load(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    self.data = json.load(fh)
            except (json.JSONDecodeError, OSError):
                pass  # corrupt/empty -> start fresh
        self.data.setdefault("predictions", {})
        self.data.setdefault("evaluations", [])
        self.data.setdefault("corrections", {})
        self.data.setdefault("model_performance", {})
        self.data.setdefault("calibration_data", [])   # [{"probs":[h,d,a],"actual":region}]
        self.data.setdefault("tuned_weights", None)
        self._calibrator: Optional[TemperatureCalibrator] = None

    def _save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=2, ensure_ascii=False)

    # -- predictions -------------------------------------------------------
    def save_prediction(self, snapshot: Dict) -> None:
        key = snapshot.get("fixture_id") or f'{snapshot["team_a"]}__{snapshot["team_b"]}'
        snapshot["fixture_id"] = key
        snapshot.setdefault("updated_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.data["predictions"][key] = snapshot
        self._save()

    def get_prediction(self, fixture_id: str) -> Optional[Dict]:
        return self.data["predictions"].get(fixture_id)

    # -- learned corrections ----------------------------------------------
    def get_corrections(self, team: str) -> Dict[str, float]:
        c = self.data["corrections"].get(team)
        if not c:
            return {"attack": 1.0, "defence": 1.0, "n": 0}
        return c

    def _update_team(self, team: str, attack_target: float, defence_target: float) -> None:
        c = self.get_corrections(team).copy()
        c["attack"] = _clamp((1 - ALPHA) * c["attack"] + ALPHA * attack_target)
        c["defence"] = _clamp((1 - ALPHA) * c["defence"] + ALPHA * defence_target)
        c["n"] = c.get("n", 0) + 1
        self.data["corrections"][team] = c

    # -- result + feedback -------------------------------------------------
    def record_result(self, fixture_id: str, goals_a: int, goals_b: int,
                       scorers: Optional[List[str]] = None) -> MatchEvaluation:
        """Evaluate the stored prediction for `fixture_id` and learn from it.

        Raises KeyError if no prediction was stored for this fixture.
        """
        snap = self.get_prediction(fixture_id)
        if snap is None:
            raise KeyError(f"No stored prediction for fixture {fixture_id!r}. "
                           "Predict it first.")

        evaluation = evaluate_prediction(snap, goals_a, goals_b, scorers)

        # --- feedback: nudge per-team corrections toward observed ratios ---
        base_a = snap.get("lambda_base_a", snap["lambda_a"])
        base_b = snap.get("lambda_base_b", snap["lambda_b"])
        s = SMOOTHING

        # team_a scored goals_a (attack), conceded goals_b (defence)
        a_attack_target = (goals_a + s) / (base_a + s)
        a_defence_target = (goals_b + s) / (base_b + s)
        # team_b scored goals_b (attack), conceded goals_a (defence)
        b_attack_target = (goals_b + s) / (base_b + s)
        b_defence_target = (goals_a + s) / (base_a + s)

        self._update_team(snap["team_a"], a_attack_target, a_defence_target)
        self._update_team(snap["team_b"], b_attack_target, b_defence_target)

        # --- per-model scoring (powers auto-weighting + model comparison) ---
        self._score_models(snap, evaluation.actual_region)

        record = evaluation.to_dict()
        self.data["evaluations"].append(record)
        self._save()
        return evaluation

    # -- per-model performance --------------------------------------------
    _REGION_IDX = {"home": 0, "draw": 1, "away": 2}

    def _score_models(self, snap: Dict, actual_region: str) -> None:
        """Accumulate log-loss / Brier / hits for each ensemble component."""
        model_probs = snap.get("model_probs") or {}
        model_probs = dict(model_probs)
        # Compare on the RAW ensemble blend (apples-to-apples with components).
        raw_ensemble = snap.get("raw_ensemble") or [
            snap.get("prob_home", 1 / 3), snap.get("prob_draw", 1 / 3),
            snap.get("prob_away", 1 / 3)]
        model_probs["ensemble"] = raw_ensemble
        # Calibrator is fit on RAW probabilities (storing calibrated output here
        # would create a feedback loop driving temperature toward 1).
        self.data["calibration_data"].append(
            {"probs": list(raw_ensemble), "actual": actual_region})
        self._calibrator = None    # invalidate cached calibrator

        idx = self._REGION_IDX[actual_region]
        perf = self.data["model_performance"]
        for name, probs in model_probs.items():
            p_actual = max(1e-12, probs[idx])
            brier = sum((probs[k] - (1.0 if k == idx else 0.0)) ** 2
                        for k in range(3))
            predicted_region = max(range(3), key=lambda k: probs[k])
            rec = perf.setdefault(name, {"sum_logloss": 0.0, "sum_brier": 0.0,
                                         "correct": 0, "n": 0})
            rec["sum_logloss"] += -math.log(p_actual)
            rec["sum_brier"] += brier
            rec["correct"] += 1 if predicted_region == idx else 0
            rec["n"] += 1

    def get_model_weights(self) -> Dict[str, float]:
        """Ensemble weights for live prediction.

        Priority: tuned weights (from log-loss optimisation, if set) ->
        auto-weights (inverse log-loss) -> equal.
        """
        tuned = self.data.get("tuned_weights")
        if tuned:
            return dict(tuned)
        return ensemble_model.auto_weights(self.data.get("model_performance"))

    def set_tuned_weights(self, weights: Dict[str, float]) -> None:
        self.data["tuned_weights"] = dict(weights)
        self._save()

    # -- probability calibration ------------------------------------------
    def get_calibrator(self) -> TemperatureCalibrator:
        """Calibrator fit on accumulated (prediction, result) pairs.

        Returns an identity calibrator until enough results are recorded.
        """
        if self._calibrator is None:
            self._calibrator = TemperatureCalibrator.fit(
                self.data.get("calibration_data", []))
        return self._calibrator

    def calibration_metrics(self) -> Dict:
        """Raw vs calibrated ECE / Brier / log-loss on recorded predictions."""
        return calibration_comparison(self.data.get("calibration_data", []))

    def model_comparison(self) -> List[Dict]:
        """Per-model aggregate metrics, for the comparison dashboard."""
        rows: List[Dict] = []
        for name, rec in self.data.get("model_performance", {}).items():
            n = max(1, rec["n"])
            rows.append({
                "model": name,
                "n": rec["n"],
                "accuracy": rec["correct"] / n,
                "mean_log_loss": rec["sum_logloss"] / n,
                "mean_brier": rec["sum_brier"] / n,
            })
        rows.sort(key=lambda r: r["mean_log_loss"])
        return rows

    # -- reporting ---------------------------------------------------------
    def aggregate_metrics(self) -> Dict:
        evals = self.data["evaluations"]
        n = len(evals)
        if n == 0:
            return {"n": 0}

        def mean(key):
            return sum(e[key] for e in evals) / n

        scorer_evals = [e for e in evals if e.get("scorer_correct") is not None]
        scorer_acc = (sum(1 for e in scorer_evals if e["scorer_correct"])
                      / len(scorer_evals)) if scorer_evals else None

        return {
            "n": n,
            "conservative_outcome_accuracy": mean("conservative_outcome_correct"),
            "alternative_outcome_accuracy": mean("alternative_outcome_correct"),
            "either_outcome_accuracy": mean("either_outcome_correct"),
            "exact_score_accuracy": mean("conservative_score_correct"),
            "mean_brier": mean("brier"),
            "mean_log_loss": mean("log_loss"),
            "mean_goal_mae": mean("goal_mae"),
            "scorer_accuracy": scorer_acc,
        }

    def all_corrections(self) -> Dict[str, Dict]:
        return dict(self.data["corrections"])

    # -- export / import (survive ephemeral cloud storage) ----------------
    def export_str(self) -> str:
        """Serialise the whole learning history to a JSON string."""
        return json.dumps(self.data, indent=2, ensure_ascii=False)

    def import_str(self, text: str) -> None:
        """Replace the store from a previously exported JSON string."""
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Invalid store file (expected a JSON object).")
        self.data = data
        self._load_defaults()
        self._calibrator = None
        self._save()

    def _load_defaults(self) -> None:
        self.data.setdefault("predictions", {})
        self.data.setdefault("evaluations", [])
        self.data.setdefault("corrections", {})
        self.data.setdefault("model_performance", {})
        self.data.setdefault("calibration_data", [])
        self.data.setdefault("tuned_weights", None)
