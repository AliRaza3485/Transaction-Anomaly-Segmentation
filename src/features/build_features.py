"""Feature engineering for the Transaction Anomaly & Behavioral Segmentation project.

This module is the SINGLE SOURCE OF TRUTH for turning raw PaySim transaction rows
into the 20-feature matrix consumed by the clustering and anomaly-detection models.
The logic here must exactly match notebooks/02_feature_engineering.ipynb, and is
reused by that notebook, api/inference.py, and the dvc.yaml pipeline so that
training-time and inference-time features never drift apart.

Strictly unsupervised: nothing here references or requires isFraud / isFlaggedFraud.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

RAW_INPUT_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
]

ALL_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]  # every PaySim type

# Final 20-feature order — MUST exactly match data/processed/feature_metadata.json
# and the fitted RobustScaler from notebook 02.
FEATURE_ORDER = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "log_amount",
    "errorBalanceOrig",
    "errorBalanceDest",
    "amount_to_oldOrg",
    "amount_to_oldDest",
    "orig_drained",
    "dest_empty",
    "orig_balance_zero",
    "dest_is_merchant",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
    "day",
    "hour_sin",
    "hour_cos",
]
MODEL_FEATURE_ORDER = [f for f in FEATURE_ORDER if f != "day"]  # 19 cols the models use

_RAW_COLS_TO_DROP = ["nameOrig", "nameDest", "type", "amount", "step", "hour_of_day"]


# ---------------------------------------------------------------------------
# Transform functions — pure, copy-based, batch-or-single-row safe
# ---------------------------------------------------------------------------


def add_log_amount(df: pd.DataFrame) -> pd.DataFrame:
    """Add `log_amount = log1p(amount)` to a copy of `df`."""
    out = df.copy()
    out["log_amount"] = np.log1p(out["amount"])
    return out


def add_balance_error_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add `errorBalanceOrig` and `errorBalanceDest` to a copy of `df`.

    errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg
    errorBalanceDest = oldbalanceDest + amount - newbalanceDest
    """
    out = df.copy()
    out["errorBalanceOrig"] = (
        out["newbalanceOrig"] + out["amount"] - out["oldbalanceOrg"]
    )
    out["errorBalanceDest"] = (
        out["oldbalanceDest"] + out["amount"] - out["newbalanceDest"]
    )
    return out


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add `amount_to_oldOrg` and `amount_to_oldDest` to a copy of `df`.

    amount_to_oldOrg  = amount / (oldbalanceOrg + 1)
    amount_to_oldDest = amount / (oldbalanceDest + 1)
    """
    out = df.copy()
    out["amount_to_oldOrg"] = out["amount"] / (out["oldbalanceOrg"] + 1)
    out["amount_to_oldDest"] = out["amount"] / (out["oldbalanceDest"] + 1)
    return out


def add_flag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add int 0/1 flag features to a copy of `df`.

    orig_drained      = (oldbalanceOrg > 0) & (newbalanceOrig == 0)
    dest_empty        = (oldbalanceDest == 0) & (newbalanceDest == 0)
    orig_balance_zero = (oldbalanceOrg == 0)
    """
    out = df.copy()
    out["orig_drained"] = (
        (out["oldbalanceOrg"] > 0) & (out["newbalanceOrig"] == 0)
    ).astype(int)
    out["dest_empty"] = (
        (out["oldbalanceDest"] == 0) & (out["newbalanceDest"] == 0)
    ).astype(int)
    out["orig_balance_zero"] = (out["oldbalanceOrg"] == 0).astype(int)
    return out


def add_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add `dest_is_merchant` and one-hot `type_*` columns to a copy of `df`.

    dest_is_merchant is 1 when nameDest starts with "M".

    `type` is one-hot encoded with drop_first=True over a FIXED category set
    (ALL_TYPES) so a single-transaction input still yields all four type
    columns. drop_first drops CASH_IN alphabetically, leaving type_CASH_OUT,
    type_DEBIT, type_PAYMENT, type_TRANSFER — matching training.
    """
    out = df.copy()
    out["dest_is_merchant"] = out["nameDest"].str.startswith("M").astype(int)

    type_dummies = pd.get_dummies(
        pd.Categorical(out["type"], categories=ALL_TYPES),
        prefix="type",
        drop_first=True,
    )
    type_dummies.index = out.index
    out = pd.concat([out, type_dummies.astype(int)], axis=1)
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add `hour_of_day`, `day`, `hour_sin`, `hour_cos` to a copy of `df`.

    hour_of_day = step % 24
    day         = step // 24
    hour_sin    = sin(2*pi*hour_of_day/24)
    hour_cos    = cos(2*pi*hour_of_day/24)
    """
    out = df.copy()
    out["hour_of_day"] = out["step"] % 24
    out["day"] = out["step"] // 24
    out["hour_sin"] = np.sin(2 * np.pi * out["hour_of_day"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour_of_day"] / 24)
    return out


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the full UNSCALED 20-feature matrix from raw PaySim transaction rows.

    Works for a single transaction or a batch. Validates that every column in
    RAW_INPUT_COLUMNS is present, applies the six transforms in order, drops
    raw/redundant columns, then reindexes to FEATURE_ORDER (filling any
    missing engineered column with 0) so the output is ALWAYS the same 20
    columns in the same order, regardless of which transaction types appear
    in the input.

    Does NOT scale — feature-building and scaling are kept separate.
    """
    missing = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required raw input column(s): {missing}. "
            f"Expected all of: {RAW_INPUT_COLUMNS}"
        )

    out = df.copy()
    out = add_log_amount(out)
    out = add_balance_error_features(out)
    out = add_ratio_features(out)
    out = add_flag_features(out)
    out = add_categorical_features(out)
    out = add_time_features(out)

    out = out.drop(columns=[c for c in _RAW_COLS_TO_DROP if c in out.columns])

    # Inference-safety: always the same 20 columns, same order.
    out = out.reindex(columns=FEATURE_ORDER, fill_value=0)
    return out


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------


def transform_for_inference(
    df: pd.DataFrame,
    scaler,
    drop_day: bool = True,
) -> pd.DataFrame:
    """Build features, apply the fitted scaler, then optionally drop `day`.

    The saved scaler (models/scaler.joblib) was fit on all 20 features
    INCLUDING `day`, but the clustering/anomaly models were trained on the
    19 features WITHOUT `day`. The order MUST therefore be:
    build_features (20 cols) -> scaler.transform (20 cols) -> drop `day`.
    Dropping `day` before scaling would corrupt the transform.

    Returns MODEL_FEATURE_ORDER columns when drop_day=True (default),
    otherwise FEATURE_ORDER columns.
    """
    X = build_features(df)  # 20 cols, FEATURE_ORDER
    X_scaled = pd.DataFrame(scaler.transform(X), columns=FEATURE_ORDER, index=X.index)
    return X_scaled.drop(columns=["day"]) if drop_day else X_scaled
