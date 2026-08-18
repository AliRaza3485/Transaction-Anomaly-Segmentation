"""Group B: api.main FastAPI endpoint contracts.

Importing api.main itself is safe without artifacts (it only wires up
routes). Actually entering `TestClient(app)`'s `with` block runs the app's
lifespan, which imports api.inference -> src.predict -> src.data.preprocess /
src.clustering.kmeans_model / src.anomaly_detection.ensemble, all of which
load real artifacts at import time. So require_artifacts must be checked
BEFORE opening that `with` block, in every test here.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration

VALID_TRANSACTION = {
    "step": 1,
    "type": "TRANSFER",
    "amount": 181.0,
    "nameOrig": "C1231006815",
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "nameDest": "C1666544295",
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}

EXPECTED_PREDICTION_KEYS = {
    "cluster", "ensemble_score", "is_anomaly", "if_score", "lof_score", "ae_score",
}


def test_health(require_artifacts):
    from api.main import app

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200, f"expected 200, got {response.status_code}"
    assert response.json() == {"status": "ok"}, f"unexpected body: {response.json()}"


def test_predict_single_valid_transaction(require_artifacts):
    from api.main import app

    with TestClient(app) as client:
        response = client.post("/predict", json=VALID_TRANSACTION)

    assert response.status_code == 200, (
        f"expected 200, got {response.status_code}: {response.text}"
    )
    body = response.json()
    assert set(body.keys()) == EXPECTED_PREDICTION_KEYS, (
        f"expected exactly keys {EXPECTED_PREDICTION_KEYS}, got {set(body.keys())}"
    )


def test_predict_batch_count_matches_input(require_artifacts):
    from api.main import app

    transactions = [VALID_TRANSACTION, {**VALID_TRANSACTION, "step": 2}]

    with TestClient(app) as client:
        response = client.post("/predict/batch", json={"transactions": transactions})

    assert response.status_code == 200, (
        f"expected 200, got {response.status_code}: {response.text}"
    )
    body = response.json()
    assert body["count"] == len(transactions), (
        f"expected count={len(transactions)}, got {body['count']}"
    )
    assert len(body["predictions"]) == len(transactions), (
        f"expected {len(transactions)} predictions, got {len(body['predictions'])}"
    )


def test_predict_missing_field_returns_422(require_artifacts):
    from api.main import app

    incomplete = {k: v for k, v in VALID_TRANSACTION.items() if k != "amount"}

    with TestClient(app) as client:
        response = client.post("/predict", json=incomplete)

    assert response.status_code == 422, (
        f"expected 422 for a missing required field, got {response.status_code}: {response.text}"
    )
