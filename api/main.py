"""FastAPI inference API — HTTP wiring only, no ML logic.

All model/scaler loading happens inside src.predict (via api.inference,
imported once at startup below) — this file only defines routes.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import BatchRequest, BatchResponse, Prediction, TransactionIn

logger = logging.getLogger("api.main")
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Importing api.inference triggers `from src.predict import predict`,
    # which loads TensorFlow + all saved models exactly once, before the
    # app starts serving requests.
    from api import inference  # noqa: F401

    logger.info("Models loaded")
    yield


app = FastAPI(
    title="Transaction Anomaly & Segmentation API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict_single(transaction: TransactionIn) -> Prediction:
    from api.inference import run_inference  # cached after lifespan warm-up, cheap per call

    try:
        return run_inference([transaction])[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest) -> BatchResponse:
    from api.inference import run_inference  # cached after lifespan warm-up, cheap per call

    try:
        predictions = run_inference(batch.transactions)
        return BatchResponse(predictions=predictions, count=len(predictions))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
