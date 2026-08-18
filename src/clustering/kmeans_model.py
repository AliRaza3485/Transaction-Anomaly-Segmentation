"""Cluster-assignment wrapper around the saved clusterer (models/clusterer.joblib).

notebook 03 experiments with MiniBatchKMeans, GaussianMixture, and DBSCAN,
then saves whichever of MiniBatchKMeans/GaussianMixture wins by silhouette
score as clusterer.joblib (DBSCAN has no full predict() for new rows, so it's
excluded from final-model selection — see notebook 03, cell 23). Both
surviving candidates expose the same `.predict(X) -> cluster label` API, so
this wrapper works regardless of which one was actually selected — it never
needs to branch on algorithm.

The clusterer is loaded once at module import, not on every call.
"""

from __future__ import annotations

import joblib
import pandas as pd

from src import config

# Loaded once at module import — reused for every predict_cluster() call.
_clusterer = joblib.load(config.CLUSTERER_PATH)


def predict_cluster(X: pd.DataFrame) -> pd.Series:
    """Assign each row of X to a cluster/segment.

    X must be the scaled 19-feature matrix from src.data.preprocess.preprocess(),
    with columns in config.MODEL_FEATURE_ORDER order — the same CLUSTER_COLS
    (all features except `day`) the clusterer was fit on in notebook 03.
    """
    if list(X.columns) != config.MODEL_FEATURE_ORDER:
        raise ValueError(
            "predict_cluster() expects columns in config.MODEL_FEATURE_ORDER order.\n"
            f"  got:      {list(X.columns)}\n"
            f"  expected: {config.MODEL_FEATURE_ORDER}"
        )
    clusters = _clusterer.predict(X)
    return pd.Series(clusters, index=X.index, name="cluster")
