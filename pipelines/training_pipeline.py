 
"""Training pipeline with ZenML."""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import mlflow
from zenml import pipeline, step
from zenml.integrations.mlflow.mlflow_step_decorator import enable_mlflow

from src.data.data_loader import DataLoader
from src.features.preprocessing import Preprocessor


@step
def load_data_step() -> tuple[pd.DataFrame, pd.Series]:
    """Step to load data."""
    loader = DataLoader()
    X, y, _, _ = loader.load_data()
    return X, y


@step
def preprocess_data_step(X: pd.DataFrame, y: pd.Series) -> tuple:
    """Step to preprocess data."""
    preprocessor = Preprocessor()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test


@step(enable_cache=False)
@enable_mlflow
def train_model_step(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100
) -> RandomForestClassifier:
    """Step to train model with MLflow tracking."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42
    )
    
    with mlflow.start_run():
        mlflow.log_param("model_type", "randomforest")
        mlflow.log_param("n_estimators", n_estimators)
        
        model.fit(X_train, y_train)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
    return model


@step
def evaluate_model_step(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> float:
    """Step to evaluate model."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    mlflow.log_metric("accuracy", accuracy)
    
    print(f"Model accuracy: {accuracy:.4f}")
    return accuracy


@pipeline(enable_cache=True)
def training_pipeline(n_estimators: int = 100):
    """Complete training pipeline."""
    # Load data
    X, y = load_data_step()
    
    # Preprocess
    X_train, X_test, y_train, y_test = preprocess_data_step(X, y)
    
    # Train model
    model = train_model_step(X_train, y_train, n_estimators=n_estimators)
    
    # Evaluate
    accuracy = evaluate_model_step(model, X_test, y_test)
    
    return model, accuracy


if __name__ == "__main__":
    # Run pipeline
    model, accuracy = training_pipeline(n_estimators=100)
    
    # Save model
    import joblib
    joblib.dump(model, "models/zenml_model.pkl")
    print(f"Pipeline completed. Accuracy: {accuracy:.4f}")