"""
Exposes the trained next-day direction model over HTTP:

    GET  /          -> service info
    GET  /health    -> health check 
    POST /predict   -> takes one day of features as JSON, returns UP/DOWN prediction

Run locally:
    uvicorn src.app:app --reload
Interactive docs (Swagger UI):
    http://127.0.0.1:8000/docs
"""

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.pkl"

# Feature order must match training (see src/train.py FEATURES).
FEATURES = ["Open", "High", "Low", "Close", "Volume", "MA5", "MA10"]

app = FastAPI(
    title="Stock Market Pulse API",
    description="Predicts whether a stock closes UP (1) or DOWN (0) the next day.",
    version="1.0.0",
)

# Load the model once at import time (None if not yet trained).
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class StockFeatures(BaseModel):
    """One trading day of features used to predict the next-day move."""

    Open: float = Field(..., example=185.20, description="Opening price")
    High: float = Field(..., example=187.50, description="Daily high")
    Low: float = Field(..., example=184.00, description="Daily low")
    Close: float = Field(..., example=186.30, description="Closing price")
    Volume: float = Field(..., example=52_100_000, description="Trading volume")
    MA5: float = Field(..., example=184.90, description="5-day moving average of Close")
    MA10: float = Field(..., example=183.10, description="10-day moving average of Close")

    model_config = {
        "json_schema_extra": {
            "example": {
                "Open": 185.20,
                "High": 187.50,
                "Low": 184.00,
                "Close": 186.30,
                "Volume": 52_100_000,
                "MA5": 184.90,
                "MA10": 183.10,
            }
        }
    }


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="1 = UP, 0 = DOWN")
    label: str = Field(..., description="Human-readable direction")
    probability_up: float = Field(..., description="Model probability of UP")


@app.get("/")
def root():
    return {
        "service": "Stock Market Pulse API",
        "model_loaded": model is not None,
        "predict_endpoint": "POST /predict",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: StockFeatures):
    """Return the next-day UP/DOWN prediction for one day of input features."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `python src/train.py` to create models/model.pkl.",
        )

    # Build a single-row DataFrame in the exact training feature order.
    row = pd.DataFrame([[getattr(features, f) for f in FEATURES]], columns=FEATURES)

    prediction = int(model.predict(row)[0])
    probability_up = float(model.predict_proba(row)[0][1])

    return PredictionResponse(
        prediction=prediction,
        label="UP" if prediction == 1 else "DOWN",
        probability_up=round(probability_up, 4),
    )
