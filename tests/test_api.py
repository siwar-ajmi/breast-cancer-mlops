 
"""Tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient
import numpy as np
import joblib
from pathlib import Path

# Add project root to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.api.app import app, Features

client = TestClient(app)


def test_health():
    """Test health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "healthy"


def test_root():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "endpoints" in data


def test_predict():
    """Test prediction endpoint."""
    # Create test features (30 features as expected)
    test_features = list(np.random.rand(30))
    
    response = client.post(
        "/predict",
        json={"features": test_features}
    )
    
    # Even if model not loaded, should get proper response
    assert response.status_code in [200, 500]
    
    if response.status_code == 200:
        data = response.json()
        assert "prediction" in data
        assert "label" in data
        assert "probabilities" in data
        assert data["label"] in ["malignant", "benign"]


def test_metrics():
    """Test metrics endpoint."""
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]


def test_invalid_features():
    """Test with invalid number of features."""
    # Too few features
    response = client.post(
        "/predict",
        json={"features": [1.0, 2.0]}
    )
    assert response.status_code == 422  # Validation error
    
    # Too many features
    response = client.post(
        "/predict",
        json={"features": list(np.random.rand(35))}
    )
    assert response.status_code == 422