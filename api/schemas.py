"""Pydantic v2 request/response schemas for the inference API.

Pure data contracts — no ML logic here. Field types/names mirror the raw
PaySim transaction shape and the src.predict.predict() output shape exactly.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class TransactionType(str, Enum):
    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"


class TransactionIn(BaseModel):
    step: int
    type: TransactionType
    amount: float
    nameOrig: str
    oldbalanceOrg: float
    newbalanceOrig: float
    nameDest: str
    oldbalanceDest: float
    newbalanceDest: float

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }


class Prediction(BaseModel):
    cluster: int
    ensemble_score: float
    is_anomaly: bool
    if_score: float
    lof_score: float
    ae_score: float


class BatchRequest(BaseModel):
    transactions: list[TransactionIn] = Field(min_length=1, max_length=10000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    count: int
