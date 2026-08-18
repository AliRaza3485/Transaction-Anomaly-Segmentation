# syntax=docker/dockerfile:1
#
# Built ONLY in GitHub Actions, after `dvc pull` has placed the real
# artifacts (models/, data/processed/*.json, data/processed/*.parquet) on
# disk in the CI runner. Never built or run locally.
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1: OpenMP runtime needed by scikit-learn / tensorflow at
# import/inference time (isolation forest, LOF, autoencoder).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Deps first so this layer caches across builds that only change app code.
# Installed as-is from requirements.txt: the saved sklearn / tensorflow
# model artifacts must unpickle/load under the exact versions they were
# trained with.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code + the artifacts dvc pull already fetched in CI.
# .dockerignore keeps everything else (tests/, notebooks/, data/raw/, ...)
# out of the build context.
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/
COPY data/processed/ ./data/processed/

EXPOSE 8000

# python urllib one-liner instead of curl -- avoids an extra apt package
# just for the healthcheck.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request as u,sys; sys.exit(0 if u.urlopen('http://localhost:8000/health', timeout=3).status == 200 else 1)"

# Single worker: models (incl. the autoencoder + the ~6.36M-row anomaly
# score reference distribution) are loaded once per process and are heavy;
# multiple workers would multiply memory use for no benefit here.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
