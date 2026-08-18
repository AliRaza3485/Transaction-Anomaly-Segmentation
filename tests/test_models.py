"""Group B: src.clustering.kmeans_model.predict_cluster() and
src.anomaly_detection.ensemble.score() contracts.

Skips (via require_artifacts) before importing any of these modules, since
they load models/clusterer.joblib, models/isolation_forest.joblib,
models/lof.joblib, models/autoencoder.keras, and
data/processed/anomaly_scores.parquet at import time.
"""

from __future__ import annotations

import pandas as pd
import pytest

pytestmark = pytest.mark.integration


def test_predict_cluster_returns_ints(require_artifacts, sample_raw_records):
    from src.clustering.kmeans_model import predict_cluster
    from src.data.preprocess import preprocess

    X = preprocess(sample_raw_records)
    clusters = predict_cluster(X)

    assert isinstance(clusters, pd.Series), "predict_cluster() should return a pandas Series"
    assert pd.api.types.is_integer_dtype(clusters), (
        f"cluster labels should be integers, got dtype {clusters.dtype}"
    )
    assert len(clusters) == len(sample_raw_records), (
        f"expected {len(sample_raw_records)} cluster labels, got {len(clusters)}"
    )


def test_ensemble_score_columns_and_ranges(require_artifacts, sample_raw_records):
    from src.anomaly_detection.ensemble import score
    from src.data.preprocess import preprocess

    X = preprocess(sample_raw_records)
    result = score(X)

    expected_cols = {"if_score", "lof_score", "ae_score", "ensemble_score", "is_anomaly"}
    assert expected_cols.issubset(set(result.columns)), (
        f"score() output missing columns: {expected_cols - set(result.columns)}"
    )

    assert result["ensemble_score"].between(0, 1).all(), (
        f"ensemble_score must be in [0, 1], got range "
        f"[{result['ensemble_score'].min()}, {result['ensemble_score'].max()}]"
    )
    assert result["is_anomaly"].dtype == bool, (
        f"is_anomaly should be dtype bool, got {result['is_anomaly'].dtype}"
    )
    assert len(result) == len(sample_raw_records), (
        f"expected {len(sample_raw_records)} scored rows, got {len(result)}"
    )
