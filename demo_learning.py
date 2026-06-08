"""Demonstration of the post-match evaluation + learning loop.

Runs a sequence of predict -> (play match) -> record-result cycles against a
temporary store, then shows how the model's accuracy metrics accumulate and
how the per-team corrections shift. This simulates "after each match is
played, compare prediction vs actual, store the evaluation, and learn".

Run:  py demo_learning.py
"""

from __future__ import annotations

import os
import tempfile

from worldcup_predictor.data import MockDataProvider
from worldcup_predictor.engine import MatchPredictor
from worldcup_predictor.learning import PredictionStore


# Pretend "actual" results for a handful of fixtures (fixture_id, A, B, ga, gb, scorers)
PLAYED = [
    ("WC26-G-02", "Brazil", "Japan", 3, 1, ["Vinicius Junior", "Raphinha"]),
    ("WC26-G-01", "Czech Republic", "South Korea", 1, 2, ["Son Heung-min"]),
    ("WC26-G-03", "Argentina", "France", 2, 2, ["Lionel Messi"]),
    ("WC26-G-06", "Japan", "Argentina", 0, 1, ["Julian Alvarez"]),
    ("WC26-G-04", "France", "South Korea", 4, 0, ["Kylian Mbappe"]),
]


def main():
    with tempfile.TemporaryDirectory() as d:
        store = PredictionStore(path=os.path.join(d, "store.json"))
        predictor = MatchPredictor(MockDataProvider(), store=store)

        print("Simulating predict -> play -> evaluate -> learn for "
              f"{len(PLAYED)} matches...\n")

        for fid, a, b, ga, gb, scorers in PLAYED:
            forecast = predictor.predict(a, b, fixture_id=fid)
            store.save_prediction(forecast.to_snapshot())
            ev = store.record_result(fid, ga, gb, scorers)
            tick = "OK " if ev.either_outcome_correct else "MISS"
            print(f"[{tick}] {a} {ga}-{gb} {b:<16}  "
                  f"predicted: {forecast.conservative.outcome} / "
                  f"alt {forecast.alternative.outcome}   "
                  f"Brier={ev.brier:.2f}")

        print("\n--- Aggregate performance ---")
        m = store.aggregate_metrics()
        print(f"  matches evaluated            : {m['n']}")
        print(f"  conservative outcome accuracy: {m['conservative_outcome_accuracy']*100:.0f}%")
        print(f"  either-prediction accuracy   : {m['either_outcome_accuracy']*100:.0f}%")
        print(f"  goal-scorer hit rate         : {m['scorer_accuracy']*100:.0f}%")
        print(f"  mean Brier score             : {m['mean_brier']:.3f}")

        print("\n--- Learned corrections (feedback) ---")
        for team, c in sorted(store.all_corrections().items()):
            print(f"  {team:<18} attack x{c['attack']:.2f}  defence x{c['defence']:.2f}")

        print("\nThese corrections now feed into all future predictions for "
              "those teams.")


if __name__ == "__main__":
    main()
