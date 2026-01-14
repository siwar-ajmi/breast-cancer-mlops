 
"""FastAPI application for model serving."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
from pathlib import Path
import logging
from prometheus_client import Counter, Histogram, generate_latest
from fastapi.responses import Response
import time
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter('api_requests_total', 'Total API requests')
REQUEST_LATENCY = Histogram('api_request_duration_seconds', 'Request latency')
PREDICTION_COUNT = Counter('predictions_total', 'Total predictions', ['class_label'])

app = FastAPI(
    title="Breast Cancer Prediction API",
    description="API for breast cancer classification",
    version="1.0.0"
)


class Features(BaseModel):
    """Input features for prediction."""
    features: list[float] = Field(..., min_items=30, max_items=30)
    
    class Config:
        schema_extra = {
            "example": {
                "features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 
                           0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053,
                           8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587,
                           0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0,
                           0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]
            }
        }


# Load model
MODEL_PATH = os.getenv('MODEL_PATH', 'models/production/model.pkl')
SCALER_PATH = 'models/scaler.pkl'

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    logger.info(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    model = None
    scaler = None


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "model_loaded": model is not None}


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest())


@app.post("/predict")
async def predict(features: Features):
    """Make a prediction."""
    REQUEST_COUNT.inc()
    start_time = time.time()
    
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convert features to numpy array
        X = np.array(features.features).reshape(1, -1)
        
        # Scale features
        X_scaled = scaler.transform(X)
        
        # Make prediction
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0].tolist()
        
        # Update metrics
     PREDICTION_COUNT.labels(class_label=str(prediction)).inc()
        
        # Calculate latency
        latency = time.time() - start_time
        REQUEST_LATENCY.observe(latency)
        
        # Map prediction to label
        labels = {0: "malignant", 1: "benign"}
        
        return {
            "prediction": int(prediction),
            "label": labels[prediction],
            "probabilities": {
                "malignant": probability[0],
                "benign": probability[1]
            },
            "latency_seconds": latency
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Breast Cancer Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "metrics": "/metrics",
            "docs": "/docs"
        }
    }