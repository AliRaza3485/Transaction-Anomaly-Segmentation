"""Shared fixtures for the test suite.

Group A tests (test_build_features.py) need no models/data artifacts and can
import project code directly.

Group B tests (test_preprocess.py, test_models.py, test_predict.py,
test_api.py) exercise the real inference pipeline. Several of the modules
they touch (src.data.preprocess, src.clustering.kmeans_model,
src.anomaly_detection.ensemble, and transitively src.predict / api.inference)
load their artifacts (models/*.joblib, models/autoencoder.keras,
data/processed/anomaly_scores.parquet, ...) at *import time*, not lazily
inside a function. That means the artifact check has to happen, and skip,
*before* any of those modules get imported -- importing them first and
catching the resulting FileNotFoundError would be too late (it would blow up
during test collection instead of skipping cleanly).

So: every Group B test takes `require_artifacts` as its first fixture, and
only imports src.data.preprocess / src.clustering.kmeans_model /
src.anomaly_detection.ensemble / src.predict / api.main *inside* the test
body, after that fixture has already had a chance to skip.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    # Belt-and-braces: normally having tests/__init__.py already makes pytest
    # insert PROJECT_ROOT into sys.path via its rootdir-detection, but this
    # keeps `import src...` / `import api...` working even if that changes.
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Every artifact the full inference pipeline (preprocess -> kmeans_model ->
# ensemble) unconditionally loads at import time. If any of these is
# missing, importing those modules raises before a test even runs.
_REQUIRED_ARTIFACTS = [
    MODELS_DIR / "scaler.joblib",
    MODELS_DIR / "clusterer.joblib",
    MODELS_DIR / "isolation_forest.joblib",
    MODELS_DIR / "lof.joblib",
    MODELS_DIR / "autoencoder.keras",
    DATA_DIR / "anomaly_scores.parquet",
]


def artifacts_available() -> bool:
    """True only when every artifact the inference pipeline needs is present."""
    return all(p.exists() for p in _REQUIRED_ARTIFACTS)


@pytest.fixture
def require_artifacts() -> None:
    """Skip a test up front when real model/data artifacts aren't on disk.

    Must be the FIRST thing a Group B test depends on, and the test must not
    import any artifact-loading module before this fixture runs.
    """
    if not artifacts_available():
        missing = [str(p) for p in _REQUIRED_ARTIFACTS if not p.exists()]
        pytest.skip("artifacts not present: " + ", ".join(missing))


@pytest.fixture
def sample_raw_records() -> list[dict]:
    """A few hand-crafted raw PaySim transactions.

    Includes one obvious fraud-like drain: a CASH_OUT where
    oldbalanceOrg == amount and newbalanceOrig == 0 (the account is emptied
    in a single transaction).
    """
    return [
        {
            "step": 1,
            "type": "TRANSFER",
            "amount": 181.0,
            "nameOrig": "C1231006815",
            "oldbalanceOrg": 181.0,
            "newbalanceOrig": 0.0,
            "nameDest": "C1666544295",
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
        },
        {
            "step": 10,
            "type": "PAYMENT",
            "amount": 9839.64,
            "nameOrig": "C1231006816",
            "oldbalanceOrg": 170136.0,
            "newbalanceOrig": 160296.36,
            "nameDest": "M1979787155",
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
        },
        {
            # Obvious fraud-like drain: full balance emptied via CASH_OUT.
            "step": 5,
            "type": "CASH_OUT",
            "amount": 1_000_000.0,
            "nameOrig": "C9999999999",
            "oldbalanceOrg": 1_000_000.0,
            "newbalanceOrig": 0.0,
            "nameDest": "C8888888888",
            "oldbalanceDest": 0.0,
            "newbalanceDest": 1_000_000.0,
        },
    ]
