"""Thin adapter around src.predict.predict.

Importing src.predict is heavy (loads TensorFlow + several saved models), so
that import happens once here, at module load — never per request. api.main
imports this module at startup for exactly that reason.
"""

from __future__ import annotations

from src.predict import predict  # heavy import — happens once, at module load

from api.schemas import Prediction, TransactionIn


def run_inference(transactions: list[TransactionIn]) -> list[Prediction]:
    """Convert TransactionIn models -> plain dicts, call predict(), map back to Prediction."""
    records = [t.model_dump(mode="json") for t in transactions]
    results = predict(records)
    return [Prediction(**r) for r in results]
