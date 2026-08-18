# Transaction Anomaly Detection & Behavioral Segmentation

An end-to-end, production-style MLOps project that scores financial transactions
(the [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) mobile-money
dataset) for **fraud/anomaly** and assigns each transaction a **behavioral
segment (cluster)** — served through a FastAPI inference API, containerized with
Docker, versioned with DVC/DagsHub, and shipped to AWS EC2 by a GitHub Actions
CI/CD pipeline.

The modeling is **fully unsupervised** — nothing in the pipeline uses the
`isFraud` / `isFlaggedFraud` labels. Anomalies are surfaced by an ensemble of
three detectors; segments come from a clustering model.

---

## Table of contents

- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Running the API](#running-the-api)
- [API reference](#api-reference)
- [The model](#the-model)
- [Testing](#testing)
- [CI/CD pipeline](#cicd-pipeline)
- [Deployment (AWS EC2)](#deployment-aws-ec2)
- [Data & artifacts (DVC + DagsHub)](#data--artifacts-dvc--dagshub)
- [Notebooks](#notebooks)

---

## How it works

A raw transaction flows through a single, deterministic inference pipeline that
is guaranteed to match training-time logic:

```
raw PaySim record(s)
      │
      ▼
 build_features()            20 engineered features   (src/features/build_features.py)
      │
      ▼
 RobustScaler.transform()    scaled 20 features        (models/scaler.joblib)
      │
      ▼
 drop `day`                  19 model features         (MODEL_FEATURE_ORDER)
      │
      ├───────────────► clusterer.predict()     → cluster / segment id
      │                 (models/clusterer.joblib)
      │
      └───────────────► anomaly ensemble        → if / lof / ae scores
                        (IsolationForest + LOF + Autoencoder)
                                │
                                ▼
                        percentile-rank each score against the
                        training reference distribution, average
                        them → ensemble_score → is_anomaly (≥ cutoff)
```

Feature order is enforced at every hand-off (`config.MODEL_FEATURE_ORDER`), so a
silent column mismatch can never reach a model. All models and the reference
distribution are loaded **once** at process start, never per request.

---

## Tech stack

| Layer            | Tools |
|------------------|-------|
| Language         | Python 3.12 |
| ML / data        | scikit-learn, TensorFlow/Keras (CPU), UMAP, NumPy, pandas, pyarrow |
| Serving          | FastAPI, Uvicorn, Pydantic v2 |
| Experiments      | Jupyter, MLflow |
| Data/model versioning | DVC + DagsHub (HTTP remote) |
| Packaging        | Docker, Docker Compose |
| CI/CD            | GitHub Actions |
| Deployment       | AWS EC2 (Docker) + Docker Hub registry |

---

## Project structure

```
.
├── api/                      # FastAPI service (HTTP wiring only, no ML logic)
│   ├── main.py               #   routes: /health, /predict, /predict/batch
│   ├── inference.py          #   thin adapter over src.predict (loads models once)
│   └── schemas.py            #   Pydantic request/response models
├── src/
│   ├── config.py             # paths, feature order, ensemble cutoff (single source)
│   ├── predict.py            # top-level inference orchestrator
│   ├── features/
│   │   └── build_features.py # 20-feature engineering — single source of truth
│   ├── data/
│   │   └── preprocess.py     # raw record(s) → scaled 19-feature matrix
│   ├── clustering/
│   │   └── kmeans_model.py   # cluster assignment wrapper (clusterer.joblib)
│   └── anomaly_detection/
│       └── ensemble.py       # IF + LOF + Autoencoder percentile ensemble
├── notebooks/                # 01–06 EDA → features → clustering → anomaly → DR → drift
├── tests/                    # pytest suite (unit + optional integration)
├── models.dvc                # DVC pointer → trained model artifacts
├── data/                     # DVC pointers → raw + processed data
├── Dockerfile                # builds the API image (in CI, after `dvc pull`)
├── docker-compose.yml        # run the published image locally
├── requirements.txt          # runtime deps (pinned)
├── requirements-dev.txt      # test deps (pytest, httpx)
├── pytest.ini                # test config (integration marker)
├── .env.example              # env template for docker-compose
└── .github/workflows/ci-cd.yml   # test → build & push → deploy to EC2
```

> Real data and model files are **not** in Git — only the small `.dvc` pointer
> files are. Fetch the actual artifacts with `dvc pull` (see below).

---

## Getting started

### Prerequisites

- Python 3.12
- Docker (to run the API without a local Python setup)
- A [DagsHub](https://dagshub.com/) access token (only if you want to `dvc pull`
  the real data/model artifacts)

### 1. Clone

```bash
git clone https://github.com/AliRaza3485/Transaction-Anomaly-Segmentation.git
cd Transaction-Anomaly-Segmentation
```

### 2. Create a virtual environment & install

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt -r requirements-dev.txt
```

### 3. Pull data & model artifacts (DVC)

The trained models and processed data live on a DagsHub DVC remote (`origin`).
Authenticate with your DagsHub token, then pull:

```bash
pip install "dvc[http]"

# credentials go into .dvc/config.local (gitignored — never committed)
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <your-dagshub-username>
dvc remote modify origin --local password <your-dagshub-token>

dvc pull models data/processed
```

This populates `models/` (scaler, clusterer, isolation_forest, lof, autoencoder)
and `data/processed/` (feature metadata, anomaly threshold, and the anomaly-score
reference distribution) — everything the API needs to serve predictions.

---

## Running the API

### Option A — Docker Compose (recommended)

```bash
cp .env.example .env          # then set DOCKERHUB_USERNAME
docker compose up -d
```

### Option B — plain Docker

```bash
docker run -d --name transaction-anomaly-api \
  --restart unless-stopped \
  -p 8000:8000 \
  <your-dockerhub-username>/transaction-anomaly-api:latest
```

### Option C — local Uvicorn (needs artifacts on disk)

After a successful `dvc pull` (step 3 above):

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Once running, open the interactive docs at **http://localhost:8000/docs**.

---

## API reference

**Base URL (local):** `http://localhost:8000`
**Base URL (deployed):** `http://<EC2_PUBLIC_IP>:8000`

> CORS is open (`allow_origins=["*"]`). The API is served over plain HTTP — if
> you call it from an HTTPS web frontend, proxy the requests through your
> frontend's server (e.g. a Next.js Route Handler) to avoid mixed-content
> blocking.

### `GET /health`

```json
{ "status": "ok" }
```

### `POST /predict` — score one transaction

Request body (all fields required):

```json
{
  "step": 1,
  "type": "TRANSFER",
  "amount": 181.0,
  "nameOrig": "C1231006815",
  "oldbalanceOrg": 181.0,
  "newbalanceOrig": 0.0,
  "nameDest": "C1666544295",
  "oldbalanceDest": 0.0,
  "newbalanceDest": 0.0
}
```

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"step":1,"type":"TRANSFER","amount":181.0,"nameOrig":"C1231006815","oldbalanceOrg":181.0,"newbalanceOrig":0.0,"nameDest":"C1666544295","oldbalanceDest":0.0,"newbalanceDest":0.0}'
```

Response (`Prediction`, values illustrative):

```json
{
  "cluster": 2,
  "ensemble_score": 0.87,
  "is_anomaly": false,
  "if_score": 0.62,
  "lof_score": 1.05,
  "ae_score": 0.0034
}
```

### `POST /predict/batch` — score many (1–10,000)

```json
{ "transactions": [ { /* TransactionIn */ }, { /* TransactionIn */ } ] }
```

Response (`BatchResponse`):

```json
{ "predictions": [ { /* Prediction */ } ], "count": 1 }
```

### Field reference

**Input (`TransactionIn`)** — PaySim schema:

| Field | Type | Notes |
|-------|------|-------|
| `step` | int | Simulation time step (1 = 1 hour) |
| `type` | enum | `CASH_IN` \| `CASH_OUT` \| `DEBIT` \| `PAYMENT` \| `TRANSFER` |
| `amount` | float | Transaction amount |
| `nameOrig` | str | Origin account id (e.g. `C1231006815`) |
| `oldbalanceOrg` | float | Origin balance **before** (note suffix `Org`) |
| `newbalanceOrig` | float | Origin balance **after** (note suffix `Orig`) |
| `nameDest` | str | Destination account id |
| `oldbalanceDest` | float | Destination balance before |
| `newbalanceDest` | float | Destination balance after |

**Output (`Prediction`)**:

| Field | Type | Meaning |
|-------|------|---------|
| `is_anomaly` | bool | Headline verdict — `true` when `ensemble_score ≥ cutoff` (0.96) |
| `ensemble_score` | float | Mean percentile rank across the 3 detectors, `0–1` (higher = more anomalous) |
| `cluster` | int | Assigned behavioral segment id |
| `if_score` | float | Isolation Forest score (higher = more anomalous) |
| `lof_score` | float | Local Outlier Factor score (higher = more anomalous) |
| `ae_score` | float | Autoencoder reconstruction error (higher = more anomalous) |

---

## The model

**Feature engineering** (`src/features/build_features.py`) turns the 9 raw
PaySim columns into a **20-feature** matrix and is the single source of truth
reused by training and inference. Features include log-amount, balance-error
terms (`errorBalanceOrig` / `errorBalanceDest`), amount-to-balance ratios,
behavioral flags (`orig_drained`, `dest_empty`, …), one-hot `type_*` columns,
merchant flag, and cyclical time features (`hour_sin` / `hour_cos`). The `day`
column is used only by the scaler and dropped before modeling, leaving **19**
model features.

**Segmentation** (`src/clustering/kmeans_model.py`): notebook 03 compares
MiniBatchKMeans, GaussianMixture, and DBSCAN, and saves the best of the first
two (by silhouette score) as `clusterer.joblib`. Both expose the same
`.predict()`, so the wrapper never branches on algorithm.

**Anomaly ensemble** (`src/anomaly_detection/ensemble.py`): Isolation Forest,
Local Outlier Factor (fit with `novelty=True`), and a Keras autoencoder each
produce a raw anomaly score. Because a percentile rank is only meaningful
relative to a population, each new score is ranked (via `searchsorted`) against
the full training reference distribution saved in
`data/processed/anomaly_scores.parquet`. The three percentiles are averaged into
`ensemble_score`, and `is_anomaly = ensemble_score ≥ ENSEMBLE_CUTOFF` (0.96,
loaded from `anomaly_threshold.json`; contamination 0.01).

---

## Testing

```bash
pytest -q
```

The suite (`tests/`) covers feature engineering, preprocessing, model wrappers,
and the API. Tests marked `integration` load real trained artifacts and are
**skipped automatically** when `models/` / `data/processed/` aren't on disk — so
`pytest` passes on a clean checkout without a `dvc pull`, which is exactly how
the CI `test` job runs it.

---

## CI/CD pipeline

`.github/workflows/ci-cd.yml` runs three jobs on every push to `main`:

1. **`test`** — installs deps and runs `pytest`. No DVC/secrets needed
   (integration tests skip cleanly without artifacts).
2. **`build-and-push`** — installs DVC, authenticates to the DagsHub remote,
   `dvc pull`s the real models/data, builds the Docker image, and pushes it to
   Docker Hub (tagged `latest` and the commit SHA).
3. **`deploy`** — SSHes into the EC2 instance, pulls the new image, and restarts
   the container (`--restart unless-stopped`).

### Required GitHub Actions secrets

| Secret | Purpose |
|--------|---------|
| `DAGSHUB_TOKEN` | DVC pull auth (DagsHub username is public, kept in the workflow) |
| `DOCKERHUB_USERNAME` | Docker Hub login + image namespace |
| `DOCKERHUB_TOKEN` | Docker Hub access token |
| `AWS_EC2_HOST` | EC2 public IP / DNS |
| `AWS_EC2_USER` | SSH user (e.g. `ubuntu`) |
| `AWS_EC2_SSH_KEY` | Private SSH key for the instance |

---

## Deployment (AWS EC2)

The `deploy` job runs the published image on an EC2 host on port `8000`. The
image carries its own Docker `HEALTHCHECK` (hits `/health`), and
`--restart unless-stopped` survives reboots.

> **Free-tier note:** this project targets a memory-constrained `t3.micro`
> (1 GiB RAM). TensorFlow + the large score reference distribution can exceed
> that, so deployment uses `tensorflow-cpu`, float32 scoring arrays, and a Linux
> **swap file** on the instance to stay within memory. Keep the EBS root volume
> at ~30 GiB (free-tier allowance) so image pulls don't hit "no space left on
> device".

---

## Data & artifacts (DVC + DagsHub)

Large files (raw/processed data, trained models) are versioned with **DVC** and
stored on a **DagsHub** HTTP remote named `origin`:

```
https://dagshub.com/ar3080331/Transaction-Anomaly-Segmentation.dvc
```

Git tracks only the lightweight `.dvc` pointer files (`models.dvc`,
`data/processed.dvc`, `data/raw/pysim.csv.dvc`). Run `dvc pull` (see
[Getting started](#getting-started)) to materialize the real artifacts.

---

## Notebooks

Exploratory and training work lives in `notebooks/` and defines the logic the
`src/` modules reproduce for inference:

| Notebook | Focus |
|----------|-------|
| `01_eda.ipynb` | Exploratory data analysis |
| `02_feature_engineering.ipynb` | The 20-feature transform + `RobustScaler` |
| `03_clustering_experiments.ipynb` | KMeans / GMM / DBSCAN → `clusterer.joblib` |
| `04_anomaly_detection_experiments.ipynb` | IF + LOF + Autoencoder ensemble + threshold |
| `05_dimensionality_reduction.ipynb` | PCA / UMAP visualization |
| `06_drift_analysis.ipynb` | Data-drift analysis |
