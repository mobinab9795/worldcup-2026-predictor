"""Automatic post-match evaluation.

Walks every stored prediction that hasn't been evaluated yet, asks the data
provider whether that fixture has been played, and if so records the real
result — which evaluates the prediction and updates the learning (per-team
corrections) and calibration store. Matches that aren't finished are skipped
silently so the workflow is safe to run repeatedly.

This is the engine behind the Streamlit "Refresh latest results" button and
the CLI `update` command. It is provider-agnostic: any provider implementing
`get_result(fixture_id, team_a, team_b)` works (the CSV provider does).
"""

from __future__ import annotations

from typing import Dict

from ..data.errors import MatchNotFinishedError, ProviderError


def auto_evaluate(provider, store) -> Dict:
    """Evaluate any stored predictions whose fixtures are now completed.

    Returns a summary: the newly-evaluated matches (with correctness), counts,
    and the refreshed aggregate + calibration metrics.
    """
    already = {e["fixture_id"] for e in store.data.get("evaluations", [])}
    newly_completed, errors, skipped = [], 0, 0

    for fid, snap in list(store.data.get("predictions", {}).items()):
        if fid in already:
            continue
        ta, tb = snap.get("team_a"), snap.get("team_b")
        try:
            res = provider.get_result(fid, ta, tb)
        except (MatchNotFinishedError,):
            skipped += 1                 # not played yet -> try again next time
            continue
        except (NotImplementedError, ProviderError, Exception):
            errors += 1
            continue
        if res is None:
            skipped += 1
            continue
        ev = store.record_result(fid, res.goals_a, res.goals_b,
                                 res.scorers or None)
        newly_completed.append({
            "fixture_id": fid,
            "match": f"{ta} vs {tb}",
            "score": f"{res.goals_a}-{res.goals_b}",
            "outcome_correct": ev.conservative_outcome_correct,
            "exact_score_correct": ev.conservative_score_correct,
            "scorer_correct": ev.scorer_correct,
            "brier": ev.brier,
        })

    return {
        "evaluated": newly_completed,
        "n_evaluated": len(newly_completed),
        "n_pending": skipped,
        "n_errors": errors,
        "metrics": store.aggregate_metrics(),
        "calibration": store.calibration_metrics(),
    }
