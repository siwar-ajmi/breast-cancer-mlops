 
"""Tests for data processing."""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.data.data_loader import DataLoader


def test_data_save_load(tmp_path):
    """Test saving and loading data."""
    # Use temporary directory
    loader = DataLoader(data_dir=tmp_path)
    
    # Create sample data
    X = pd.DataFrame({
        'feature1': [1.0, 2.0, 3.0],
        'feature2': [4.0, 5.0, 6.0]
    })
    y = pd.Series([0, 1, 0], name='target')
    
    # Test saving
    loader._save_data(X, y)
    
    assert (tmp_path / "features.csv").exists()
    assert (tmp_path / "target.csv").exists()
    
    # Test loading
    X_loaded = pd.read_csv(tmp_path / "features.csv")
    y_loaded = pd.read_csv(tmp_path / "target.csv").squeeze()
    
    pd.testing.assert_frame_equal(X, X_loaded)
    pd.testing.assert_series_equal(y, y_loaded)


def test_data_shapes():
    """Test data shapes and types."""
    loader = DataLoader()
    X, y, feature_names, target_names = loader.load_data(save=False)
    
    # Check shapes
    assert X.shape == (569, 30)  # UCI Breast Cancer dataset
    assert y.shape == (569,)
    
    # Check types
    assert X.dtypes.unique()[0] == np.float64
    assert y.dtype in [np.int64, np.float64]
    
    # Check target distribution
    value_counts = y.value_counts()
    assert len(value_counts) == 2  # Binary classification
    assert 0 in value_counts.index
    assert 1 in value_counts.index


def test_feature_names():
    """Test feature names."""
    loader = DataLoader()
    X, y, feature_names, target_names = loader.load_data(save=False)
    
    assert len(feature_names) == 30
    assert all(isinstance(name, str) for name in feature_names)
    
    # Check some expected feature names
    assert any('mean' in name.lower() for name in feature_names)
    assert any('worst' in name.lower() for name in feature_names)
    
    # Check target names
    assert len(target_names) == 2
    assert all(isinstance(name, str) for name in target_names)