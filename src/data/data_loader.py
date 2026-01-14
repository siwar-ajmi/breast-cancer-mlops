 
"""Data loading and initial processing."""

import pandas as pd
from sklearn.datasets import load_breast_cancer
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Load and prepare breast cancer dataset."""
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def load_data(self, save: bool = True):
        """
        Load breast cancer dataset from sklearn.
        
        Returns:
            tuple: (X, y, feature_names, target_names)
        """
        logger.info("Loading breast cancer dataset...")
        
        data = load_breast_cancer()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target, name='target')
        
        if save:
            self._save_data(X, y)
            
        logger.info(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y, data.feature_names, data.target_names
    
    def _save_data(self, X: pd.DataFrame, y: pd.Series):
        """Save data to CSV files."""
        X.to_csv(self.data_dir / "features.csv", index=False)
        y.to_csv(self.data_dir / "target.csv", index=False)
        logger.info(f"Data saved to {self.data_dir}")
        
    def load_from_csv(self):
        """Load data from saved CSV files."""
        X = pd.read_csv(self.data_dir / "features.csv")
        y = pd.read_csv(self.data_dir / "target.csv").squeeze()
        logger.info(f"Data loaded from CSV: {X.shape}")
        return X, y


if __name__ == "__main__":
    loader = DataLoader()
    X, y, feature_names, target_names = loader.load_data(save=True)
    print(f"Features: {list(feature_names)[:5]}...")
    print(f"Target distribution:\n{y.value_counts()}")