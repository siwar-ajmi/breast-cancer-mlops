 
"""Feature preprocessing and engineering."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class Preprocessor:
    """Preprocess features for model training."""
    
    def __init__(self, scaler_path: str = "models/scaler.pkl"):
        self.scaler = StandardScaler()
        self.scaler_path = Path(scaler_path)
        self.scaler_path.parent.mkdir(parents=True, exist_ok=True)
        
    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fit scaler and transform features."""
        logger.info("Fitting and transforming features...")
        X_scaled = self.scaler.fit_transform(X)
        self.save_scaler()
        return X_scaled
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform features using fitted scaler."""
        if not hasattr(self.scaler, 'mean_'):
            self.load_scaler()
        return self.scaler.transform(X)
    
    def save_scaler(self):
        """Save fitted scaler."""
        joblib.dump(self.scaler, self.scaler_path)
        logger.info(f"Scaler saved to {self.scaler_path}")
        
    def load_scaler(self):
        """Load fitted scaler."""
        if self.scaler_path.exists():
            self.scaler = joblib.load(self.scaler_path)
            logger.info(f"Scaler loaded from {self.scaler_path}")
        else:
            raise FileNotFoundError(f"Scaler not found at {self.scaler_path}")


def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into train and test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(f"Data split: train={len(X_train)}, test={len(X_test)}")
    return X_train, X_test, y_train, y_test