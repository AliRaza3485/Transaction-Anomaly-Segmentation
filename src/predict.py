"""Top-level inference entrypoint.

Orchestrates the pieces that already load their own artifacts once at import
time (src.data.preprocess, src.clustering.kmeans_model,
src.anomaly_detection.ensemble) — predict() itself does no model/artifact
loading and no retraining, it only runs the pipeline.
"""

from __future__ import annotations

from typing import Any

from src.anomaly_detection.ensemble import score as ensemble_score
from src.clustering.kmeans_model import predict_cluster
from src.data.preprocess import preprocess

OUTPUT_COLUMNS = [
    "cluster",
    "ensemble_score",
    "is_anomaly",
    "if_score",
    "lof_score",
    "ae_score",
]


def predict(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run raw PaySim record(s) through the full inference pipeline.

    Pipeline: preprocess (raw -> scaled 19 features) -> cluster assignment
    + anomaly ensemble, run on the same feature matrix.

    Returns one dict per input record with keys:
        cluster, ensemble_score, is_anomaly, if_score, lof_score, ae_score
    """
    X = preprocess(records)

    clusters = predict_cluster(X)
    scores = ensemble_score(X)

    results = scores.copy()
    results.insert(0, "cluster", clusters)
    results = results[OUTPUT_COLUMNS]

    return results.to_dict(orient="records")
