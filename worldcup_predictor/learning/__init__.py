"""Post-match evaluation + feedback-driven learning.

`evaluation.py` scores a stored prediction against the real result.
`store.py` persists predictions/results/evaluations and maintains the
learned per-team corrections that feed back into future predictions.
"""

from .evaluation import evaluate_prediction, MatchEvaluation
from .store import PredictionStore
from .auto_update import auto_evaluate

__all__ = ["evaluate_prediction", "MatchEvaluation", "PredictionStore",
           "auto_evaluate"]
