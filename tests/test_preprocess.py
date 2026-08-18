"""Group B: src.data.preprocess.preprocess() contract.

Skips (via require_artifacts) before importing src.data.preprocess, since
that module loads models/scaler.joblib at import time.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


def test_output_columns_and_dtype(require_artifacts, sample_raw_records):
    from src import config
    from src.data.preprocess import preprocess

    out = preprocess(sample_raw_records)

    assert list(out.columns) == config.MODEL_FEATURE_ORDER, (
        f"preprocess() columns must equal MODEL_FEATURE_ORDER in order.\n"
        f"  got:      {list(out.columns)}\n"
        f"  expected: {config.MODEL_FEATURE_ORDER}"
    )
    assert all(out.dtypes == "float32"), (
        f"all preprocess() output columns must be float32, got dtypes:\n{out.dtypes}"
    )


def test_row_count_matches_input(require_artifacts, sample_raw_records):
    from src.data.preprocess import preprocess

    out = preprocess(sample_raw_records)
    assert len(out) == len(sample_raw_records), (
        f"expected {len(sample_raw_records)} output rows, got {len(out)}"
    )


def test_single_dict_and_list_give_consistent_shape(require_artifacts, sample_raw_records):
    from src.data.preprocess import preprocess

    single = sample_raw_records[0]
    out_single = preprocess(single)
    out_list = preprocess([single])

    assert list(out_single.columns) == list(out_list.columns), (
        "a single dict and a one-element list should produce identical columns"
    )
    assert len(out_single) == 1 == len(out_list), (
        "both a single dict and a one-element list should produce exactly one row"
    )
