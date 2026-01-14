 
"""Hyperparameter optimization with Optuna."""

import optuna
import mlflow
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import numpy as np
import logging
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.data.data_loader import DataLoader
from src.features.preprocessing import Preprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def objective(trial):
    """Objective function for Optuna optimization."""
    
    # Define hyperparameter space
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 20),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'bootstrap': trial.suggest_categorical('bootstrap', [True, False])
    }
    
    # Load and preprocess data
    loader = DataLoader()
    X, y, _, _ = loader.load_data()
    
    preprocessor = Preprocessor()
    X_scaled = preprocessor.fit_transform(X)
    
    # Create model
    model = RandomForestClassifier(**params, random_state=42)
    
    # Cross-validation score
    score = cross_val_score(model, X_scaled, y, cv=5, scoring='f1_weighted')
    
    return score.mean()


def optimize_and_train(n_trials=10):
    """Run optimization and train best model."""
    
    # Setup MLflow
    mlflow.set_experiment("breast-cancer-optimization")
    
    # Create study
    study = optuna.create_study(
        study_name="randomforest_optimization",
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5)
    )
    
    # Optimize
    logger.info(f"Starting optimization with {n_trials} trials...")
    study.optimize(objective, n_trials=n_trials)
    
    # Log results
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best value: {study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")
    
    # Train best model
    with mlflow.start_run(run_name="best_model"):
        # Log best params
        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_score", study.best_value)
        
        # Load data
        loader = DataLoader()
        X, y, _, _ = loader.load_data()
        
        # Preprocess
        preprocessor = Preprocessor()
        X_scaled = preprocessor.fit_transform(X)
        
        # Train final model
        best_model = RandomForestClassifier(
            **study.best_params,
            random_state=42
        )
        best_model.fit(X_scaled, y)
        
        # Log model
        mlflow.sklearn.log_model(best_model, "optimized_model")
        
        # Save locally
        model_path = Path("models/optimized_model.pkl")
        joblib.dump(best_model, model_path)
        logger.info(f"Optimized model saved to {model_path}")
        
        return best_model, study.best_value


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_trials", type=int, default=10)
    
    args = parser.parse_args()
    
    model, score = optimize_and_train(args.n_trials)
    print(f"Optimization complete. Best F1-score: {score:.4f}")