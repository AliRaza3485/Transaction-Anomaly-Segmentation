"""Anomaly-detection ensemble — reproduces notebook 04's exact scoring logic
for inference on new records.

notebook 04 (Section 6, cell 13/15) defines:

    if_pct  = if_score.rank(pct=True)      # percentile rank, higher = more anomalous
    lof_pct = lof_score.rank(pct=True)
    ae_pct  = ae_score.rank(pct=True)
    ensemble_score = mean(if_pct, lof_pct, ae_pct)
    cutoff = ensemble_score.quantile(1 - CONTAMINATION)   # == 0.96 saved to
                                                            # anomaly_threshold.json
    is_anomaly = ensemble_score >= cutoff

Percentile rank is only meaningful relative to a reference distribution — a
single new transaction has no percentile of its own. Rather than duplicate or
approximate that logic, this module reuses the exact per-row if_score /
lof_score / ae_score notebook 04 already saved to
data/processed/anomaly_scores.parquet as that reference distribution, and
computes each new score's percentile against it via searchsorted (the
empirical-CDF equivalent of pandas' rank(pct=True) for a large, fixed
reference population).

All three detectors and the reference distribution are loaded once at module
import — never reloaded per call.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from src import config

# ---------------------------------------------------------------------------
# Loaded once at module import.
# ---------------------------------------------------------------------------

_iso_forest = joblib.load(config.ISOLATION_FOREST_PATH)
_lof = joblib.load(config.LOF_PATH)  # fit with novelty=True -> supports score_samples on new data
_autoencoder = keras.models.load_model(config.AUTOENCODER_PATH)

_reference_scores = pd.read_parquet(
    config.ANOMALY_SCORES_PATH, columns=["if_score", "lof_score", "ae_score"]
)
_REF_IF_SORTED = np.sort(_reference_scores["if_score"].to_numpy(dtype=np.float32))
_REF_LOF_SORTED = np.sort(_reference_scores["lof_score"].to_numpy(dtype=np.float32))
_REF_AE_SORTED = np.sort(_reference_scores["ae_score"].to_numpy(dtype=np.float32))
_N_REFERENCE = len(_reference_scores)
del _reference_scores  # free ~150 MB — only the sorted arrays are needed below


def _percentile_rank(sorted_reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Fraction of `sorted_reference` values <= each entry in `values`.

    Empirical-CDF equivalent of pandas' Series.rank(pct=True), evaluated
    against the fixed training-time reference distribution (N ~ 6.36M rows)
    rather than re-ranking within the much smaller inference batch — which is
    what makes the ensemble score reproducible for a single new transaction.
    """
    ranks = np.searchsorted(sorted_reference, values, side="right")
    return ranks / len(sorted_reference)


def score(X: pd.DataFrame) -> pd.DataFrame:
    """Compute if_score, lof_score, ae_score, ensemble_score, is_anomaly for X.

    X must be the scaled 19-feature matrix from src.data.preprocess.preprocess(),
    with columns in config.MODEL_FEATURE_ORDER order.
    """
    if list(X.columns) != config.MODEL_FEATURE_ORDER:
        raise ValueError(
            "ensemble.score() expects columns in config.MODEL_FEATURE_ORDER order.\n"
            f"  got:      {list(X.columns)}\n"
            f"  expected: {config.MODEL_FEATURE_ORDER}"
        )

    # score_samples on both detectors: higher = more normal, so negate to get
    # this project's convention of higher = more anomalous (matches notebook 04).
    if_score = -_iso_forest.score_samples(X)
    lof_score = -_lof.score_samples(X)

    reconstructions = _autoencoder.predict(X.to_numpy(), batch_size=4096, verbose=0)
    ae_score = np.mean((X.to_numpy() - reconstructions) ** 2, axis=1)

    if_pct = _percentile_rank(_REF_IF_SORTED, if_score)
    lof_pct = _percentile_rank(_REF_LOF_SORTED, lof_score)
    ae_pct = _percentile_rank(_REF_AE_SORTED, ae_score)

    ensemble_score = (if_pct + lof_pct + ae_pct) / 3.0
    is_anomaly = ensemble_score >= config.ENSEMBLE_CUTOFF

    return pd.DataFrame(
        {
            "if_score": if_score,
            "lof_score": lof_score,
            "ae_score": ae_score,
            "ensemble_score": ensemble_score,
            "is_anomaly": is_anomaly,
        },
        index=X.index,
    )
