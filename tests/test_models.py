 
"""Tests for model training."""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.data.data_loader import DataLoader
from src.features.preprocessing import Preprocessor, split_data


def test_data_loader():
    """Test data loading."""
    loader = DataLoader(data_dir="tests/test_data")
    
    # Test loading from sklearn
    X, y, feature_names, target_names = loader.load_data(save=False)
    
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert len(feature_names) == 30
    assert len(target_names) == 2
    assert X.shape[0] == y.shape[0]
    assert X.shape[1] == 30


def test_preprocessing():
    """Test preprocessing pipeline."""
    # Load sample data
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    
    # Test split
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
    
    assert len(X_train) + len(X_test) == len(X)
    assert len(y_train) + len(y_test) == len(y)
    
    # Test scaling
    preprocessor = Preprocessor(scaler_path="tests/test_scaler.pkl")
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    
    assert X_train_scaled.shape == X_train.shape
    assert X_test_scaled.shape == X_test.shape
    
    # Check scaling (mean ~0, std ~1 for training)
    assert np.abs(X_train_scaled.mean(axis=0)).mean() < 1e-10
    assert np.abs(X_train_scaled.std(axis=0) - 1).mean() < 1e-10


def test_model_imports():
    """Test that model imports work."""
    # Just test imports for now
    from src.models.train import ModelTrainer
    
    trainer = ModelTrainer()
    assert trainer is not None


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    return X, y