"""Central configuration for the inference foundation.

Single place for paths, artifact filenames, RANDOM_STATE, and the two pieces
of metadata that training and inference must agree on: feature order and the
anomaly ensemble threshold. Nothing here re-derives feature-engineering logic
— FEATURE_ORDER ultimately comes from src.features.build_features (the
project's single source of truth for that); this module also cross-checks it
against the artifact notebook 02 saves, when that artifact exists.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

from src.features.build_features import FEATURE_ORDER as _CODE_FEATURE_ORDER
from src.features.build_features import MODEL_FEATURE_ORDER as _CODE_MODEL_FEATURE_ORDER

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# ---------------------------------------------------------------------------
# Artifact filenames
# ---------------------------------------------------------------------------

SCALER_PATH = MODELS_DIR / "scaler.joblib"
CLUSTERER_PATH = MODELS_DIR / "clusterer.joblib"
ISOLATION_FOREST_PATH = MODELS_DIR / "isolation_forest.joblib"
LOF_PATH = MODELS_DIR / "lof.joblib"
AUTOENCODER_PATH = MODELS_DIR / "autoencoder.keras"
PCA_PATH = MODELS_DIR / "pca.joblib"
UMAP_PATH = MODELS_DIR / "umap.joblib"

# Metadata / reference artifacts produced by the notebooks
FEATURE_METADATA_PATH = DATA_DIR / "feature_metadata.json"
ANOMALY_THRESHOLD_PATH = DATA_DIR / "anomaly_threshold.json"
# Row-level if_score/lof_score/ae_score for every training row (notebook 04,
# Section 8) — used as the reference distribution for ensemble percentile
# ranking at inference time. See src/anomaly_detection/ensemble.py.
ANOMALY_SCORES_PATH = DATA_DIR / "anomaly_scores.parquet"

# ---------------------------------------------------------------------------
# Defaults — used only when the corresponding artifact doesn't exist yet
# (e.g. a fresh checkout before the notebook pipeline has been run once).
# ---------------------------------------------------------------------------

_DEFAULT_ENSEMBLE_CUTOFF = 0.96
_DEFAULT_CONTAMINATION = 0.01  # matches CONTAMINATION in notebook 04


def _load_feature_order() -> tuple[list[str], list[str]]:
    """Return (FEATURE_ORDER, MODEL_FEATURE_ORDER).

    Prefers data/processed/feature_metadata.json (the artifact notebook 02
    saves) so config reflects what the deployed scaler/models were actually
    fit on. Falls back to build_features.FEATURE_ORDER — the code-level
    single source of truth — if that artifact isn't there yet. If both exist
    and disagree, that's a genuine train/inference drift bug, so we raise
    instead of silently picking one.
    """
    if FEATURE_METADATA_PATH.exists():
        with open(FEATURE_METADATA_PATH) as f:
            meta = json.load(f)

        order = (
            meta.get("feature_names")
            or meta.get("feature_order")
            or meta.get("FEATURE_ORDER")
        )
        if order is None:
            raise KeyError(
                f"{FEATURE_METADATA_PATH} exists but has no 'feature_names' "
                f"key (keys found: {list(meta.keys())})"
            )

        if list(order) != _CODE_FEATURE_ORDER:
            raise ValueError(
                "feature_metadata.json's feature order does not match "
                "src/features/build_features.FEATURE_ORDER — training and "
                "inference feature logic have drifted apart.\n"
                f"  metadata: {order}\n"
                f"  code:     {_CODE_FEATURE_ORDER}"
            )
        return list(order), [f for f in order if f != "day"]

    warnings.warn(
        f"{FEATURE_METADATA_PATH} not found — falling back to "
        "src.features.build_features.FEATURE_ORDER. Run the notebook 02 "
        "pipeline once to generate feature_metadata.json.",
        stacklevel=2,
    )
    return _CODE_FEATURE_ORDER, _CODE_MODEL_FEATURE_ORDER


def _load_anomaly_threshold() -> tuple[float, float]:
    """Return (ensemble_cutoff, contamination) from anomaly_threshold.json.

    Falls back to the notebook 04 defaults (cutoff=0.96, contamination=0.01)
    if that artifact doesn't exist yet.
    """
    if ANOMALY_THRESHOLD_PATH.exists():
        with open(ANOMALY_THRESHOLD_PATH) as f:
            info = json.load(f)
        return (
            float(info.get("ensemble_cutoff", _DEFAULT_ENSEMBLE_CUTOFF)),
            float(info.get("contamination", _DEFAULT_CONTAMINATION)),
        )

    warnings.warn(
        f"{ANOMALY_THRESHOLD_PATH} not found — falling back to default "
        f"ensemble_cutoff={_DEFAULT_ENSEMBLE_CUTOFF}, "
        f"contamination={_DEFAULT_CONTAMINATION}.",
        stacklevel=2,
    )
    return _DEFAULT_ENSEMBLE_CUTOFF, _DEFAULT_CONTAMINATION


FEATURE_ORDER, MODEL_FEATURE_ORDER = _load_feature_order()
ENSEMBLE_CUTOFF, CONTAMINATION = _load_anomaly_threshold()
