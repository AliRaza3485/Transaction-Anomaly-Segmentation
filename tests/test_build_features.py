"""Group A: pure-logic tests for src.features.build_features.

No trained models or data artifacts are needed -- this module only imports
numpy/pandas and constants/functions from build_features itself, so it is
always importable and always runs.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.features.build_features import (
    FEATURE_ORDER,
    MODEL_FEATURE_ORDER,
    build_features,
)


def _raw_row(**overrides) -> dict:
    """A single valid raw PaySim row, with any field overridable."""
    row = {
        "step": 25,  # hour = 25 % 24 = 1, day = 25 // 24 = 1
        "type": "CASH_OUT",
        "amount": 100.0,
        "nameOrig": "C1",
        "oldbalanceOrg": 100.0,
        "newbalanceOrig": 0.0,
        "nameDest": "C2",
        "oldbalanceDest": 50.0,
        "newbalanceDest": 150.0,
    }
    row.update(overrides)
    return row


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return pd.DataFrame([_raw_row()])


def test_output_columns_match_feature_order_exactly(raw_df):
    out = build_features(raw_df)
    assert list(out.columns) == FEATURE_ORDER, (
        f"build_features() columns must equal FEATURE_ORDER in order.\n"
        f"  got:      {list(out.columns)}\n"
        f"  expected: {FEATURE_ORDER}"
    )


def test_feature_order_has_20_columns():
    assert len(FEATURE_ORDER) == 20, (
        f"FEATURE_ORDER should have exactly 20 names, got {len(FEATURE_ORDER)}"
    )


def test_model_feature_order_is_feature_order_minus_day():
    assert MODEL_FEATURE_ORDER == [f for f in FEATURE_ORDER if f != "day"], (
        "MODEL_FEATURE_ORDER must be FEATURE_ORDER with 'day' removed, "
        "same relative order."
    )
    assert len(MODEL_FEATURE_ORDER) == 19, (
        f"MODEL_FEATURE_ORDER should have 19 names, got {len(MODEL_FEATURE_ORDER)}"
    )
    assert "day" not in MODEL_FEATURE_ORDER, "'day' must be dropped from MODEL_FEATURE_ORDER"


def test_one_row_in_one_row_out(raw_df):
    out = build_features(raw_df)
    assert len(out) == 1, f"expected 1 output row for 1 input row, got {len(out)}"


def test_multiple_rows_preserve_row_count():
    df = pd.DataFrame([_raw_row(), _raw_row(step=48), _raw_row(step=72)])
    out = build_features(df)
    assert len(out) == 3, f"expected 3 output rows for 3 input rows, got {len(out)}"


def test_log_amount(raw_df):
    out = build_features(raw_df)
    expected = math.log1p(100.0)
    assert out["log_amount"].iloc[0] == pytest.approx(expected), (
        f"log_amount should be log1p(amount)={expected}, got {out['log_amount'].iloc[0]}"
    )


def test_error_balance_orig_and_dest():
    # newbalanceOrig + amount - oldbalanceOrg = 0 + 100 - 100 = 0
    # oldbalanceDest + amount - newbalanceDest = 50 + 100 - 150 = 0
    row = _raw_row(
        amount=100.0, oldbalanceOrg=100.0, newbalanceOrig=0.0,
        oldbalanceDest=50.0, newbalanceDest=150.0,
    )
    out = build_features(pd.DataFrame([row]))
    assert out["errorBalanceOrig"].iloc[0] == pytest.approx(0.0), "errorBalanceOrig mismatch"
    assert out["errorBalanceDest"].iloc[0] == pytest.approx(0.0), "errorBalanceDest mismatch"

    # Non-zero case: newbalanceOrig + amount - oldbalanceOrg = 20 + 100 - 100 = 20
    row2 = _raw_row(amount=100.0, oldbalanceOrg=100.0, newbalanceOrig=20.0)
    out2 = build_features(pd.DataFrame([row2]))
    assert out2["errorBalanceOrig"].iloc[0] == pytest.approx(20.0), (
        f"errorBalanceOrig should be 20, got {out2['errorBalanceOrig'].iloc[0]}"
    )


@pytest.mark.parametrize(
    "tx_type,expected_onehot",
    [
        ("CASH_OUT", {"type_CASH_OUT": 1, "type_DEBIT": 0, "type_PAYMENT": 0, "type_TRANSFER": 0}),
        ("DEBIT", {"type_CASH_OUT": 0, "type_DEBIT": 1, "type_PAYMENT": 0, "type_TRANSFER": 0}),
        ("PAYMENT", {"type_CASH_OUT": 0, "type_DEBIT": 0, "type_PAYMENT": 1, "type_TRANSFER": 0}),
        ("TRANSFER", {"type_CASH_OUT": 0, "type_DEBIT": 0, "type_PAYMENT": 0, "type_TRANSFER": 1}),
        ("CASH_IN", {"type_CASH_OUT": 0, "type_DEBIT": 0, "type_PAYMENT": 0, "type_TRANSFER": 0}),
    ],
)
def test_type_one_hot_encoding(tx_type, expected_onehot):
    out = build_features(pd.DataFrame([_raw_row(type=tx_type)]))
    for col, expected_val in expected_onehot.items():
        assert out[col].iloc[0] == expected_val, (
            f"for type={tx_type!r}, expected {col}={expected_val}, got {out[col].iloc[0]}"
        )


def test_hour_and_day_from_step():
    # step=25 -> hour_of_day = 25 % 24 = 1, day = 25 // 24 = 1
    out = build_features(pd.DataFrame([_raw_row(step=25)]))
    assert out["day"].iloc[0] == 1, f"day should be 25 // 24 = 1, got {out['day'].iloc[0]}"

    expected_sin = math.sin(2 * math.pi * 1 / 24)
    expected_cos = math.cos(2 * math.pi * 1 / 24)
    assert out["hour_sin"].iloc[0] == pytest.approx(expected_sin), "hour_sin mismatch"
    assert out["hour_cos"].iloc[0] == pytest.approx(expected_cos), "hour_cos mismatch"


def test_hour_wraps_correctly_across_days():
    # step=48 -> hour_of_day = 48 % 24 = 0, day = 48 // 24 = 2
    out = build_features(pd.DataFrame([_raw_row(step=48)]))
    assert out["day"].iloc[0] == 2, f"day should be 48 // 24 = 2, got {out['day'].iloc[0]}"
    assert out["hour_sin"].iloc[0] == pytest.approx(0.0, abs=1e-9), "hour_sin at hour 0 should be ~0"
    assert out["hour_cos"].iloc[0] == pytest.approx(1.0), "hour_cos at hour 0 should be 1"


def test_missing_required_column_raises():
    bad_df = pd.DataFrame([_raw_row()]).drop(columns=["amount"])
    with pytest.raises(ValueError):
        build_features(bad_df)
