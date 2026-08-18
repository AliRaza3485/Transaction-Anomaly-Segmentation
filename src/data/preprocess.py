"""Raw PaySim record(s) -> scaled 19-feature matrix ready for the clustering
and anomaly-detection models.

Thin orchestration layer only: all feature-engineering logic is reused from
src.features.build_features (build_features + transform_for_inference), which
is the project's single source of truth for that transform. This module's
only job is to normalize the input shape and apply the saved scaler.

The fitted RobustScaler is loaded once at import time, not on every call.
"""

from __future__ import annotations

from typing import Any, Union

import joblib
import pandas as pd

from src import config
from src.features.build_features import transform_for_inference

RecordsInput = Union[list[dict[str, Any]], dict[str, Any], pd.DataFrame]

# Loaded once at module import — reused for every preprocess() call.
_scaler = joblib.load(config.SCALER_PATH)


def _to_dataframe(records: RecordsInput) -> pd.DataFrame:
    """Normalize the accepted input shapes into a DataFrame of raw PaySim columns."""
    if isinstance(records, pd.DataFrame):
        return records.copy()
    if isinstance(records, dict):
        return pd.DataFrame([records])
    return pd.DataFrame(records)


def preprocess(records: RecordsInput) -> pd.DataFrame:
    """Turn raw PaySim record(s) into the scaled 19-feature matrix the models expect.

    Pipeline (identical to notebooks 02 -> 03/04):
        raw record(s)
          -> build_features()               20 unscaled cols, FEATURE_ORDER
          -> saved RobustScaler.transform    20 scaled cols, same order
          -> drop `day`                      19 scaled cols, MODEL_FEATURE_ORDER

    Feature order is enforced against config.MODEL_FEATURE_ORDER before
    returning, so a silent column-order mismatch can never reach a model.

    Accepts a single record (dict), a list of records, or a DataFrame of raw
    PaySim columns (step, type, amount, nameOrig, oldbalanceOrg,
    newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest).
    """
    raw_df = _to_dataframe(records)
    X_scaled = transform_for_inference(raw_df, scaler=_scaler, drop_day=True)

    # MiniBatchKMeans was fit on the float32 training matrix, so its
    # cluster_centers_ are float32. Its Cython predict kernel requires the
    # input buffer to match that dtype exactly — a float64 X raises
    # "Buffer dtype mismatch, expected 'const double' but got 'float'". All
    # detectors accept float32 too, so standardize the model-input matrix to
    # float32 (identical to training) for every downstream model.
    X_scaled = X_scaled.astype("float32")

    if list(X_scaled.columns) != config.MODEL_FEATURE_ORDER:
        raise ValueError(
            "preprocess() output column order does not match "
            "config.MODEL_FEATURE_ORDER — feature order has drifted.\n"
            f"  got:      {list(X_scaled.columns)}\n"
            f"  expected: {config.MODEL_FEATURE_ORDER}"
        )
    return X_scaled
