 
"""Model training with MLflow tracking."""

import argparse
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import classification_report
import joblib
from pathlib import Path
import logging
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from src.data.data_loader import DataLoader
from src.features.preprocessing import Preprocessor, split_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train and evaluate models with MLflow tracking."""
    
    def __init__(self, experiment_name: str = "breast-cancer-classification"):
        mlflow.set_experiment(experiment_name)
        self.models_dir = Path("models")
        self.models_dir.mkdir(exist_ok=True)
        
    def train(self, model_type: str = "randomforest", **hyperparams):
        """Train model with MLflow tracking."""
        
        with mlflow.start_run(run_name=f"{model_type}_baseline"):
            # Load data
            loader = DataLoader()
            X, y, feature_names, target_names = loader.load_data()
            
            # Preprocessing
            preprocessor = Preprocessor()
            X_train, X_test, y_train, y_test = split_data(X, y)
            X_train_scaled = preprocessor.fit_transform(X_train)
            X_test_scaled = preprocessor.transform(X_test)
            
            # Create model
            if model_type == "randomforest":
                model = RandomForestClassifier(
                    n_estimators=hyperparams.get('n_estimators', 100),
                    max_depth=hyperparams.get('max_depth', None),
                    random_state=42
                )
            elif model_type == "svm":
                model = SVC(
                    C=hyperparams.get('C', 1.0),
                    kernel=hyperparams.get('kernel', 'rbf'),
                    probability=True,
                    random_state=42
                )
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            # Log parameters
            mlflow.log_param("model_type", model_type)
            mlflow.log_params(hyperparams)
            
            # Train
            logger.info(f"Training {model_type}...")
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            metrics = self._evaluate(model, X_test_scaled, y_test)
            
            # Log metrics
            for name, value in metrics.items():
                mlflow.log_metric(name, value)
            
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            # Save locally
            model_path = self.models_dir / f"{model_type}_model.pkl"
            joblib.dump(model, model_path)
            mlflow.log_artifact(str(model_path))
            
            logger.info(f"Model saved to {model_path}")
            logger.info(f"Metrics: {metrics}")
            
            return model, metrics
    
    def _evaluate(self, model, X_test, y_test):
        """Evaluate model and return metrics."""
        y_pred = model.predict(X_test)
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred, average='weighted'),
            "precision": precision_score(y_test, y_pred, average='weighted'),
            "recall": recall_score(y_test, y_pred, average='weighted')
        }
        
        logger.info(f"\n{classification_report(y_test, y_pred)}")
        
        return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="randomforest", 
                       choices=["randomforest", "svm"])
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=None)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--kernel", type=str, default="rbf")
    
    args = parser.parse_args()
    
    trainer = ModelTrainer()
    
    if args.model == "randomforest":
        hyperparams = {
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth
        }
    else:
        hyperparams = {
            "C": args.C,
            "kernel": args.kernel
        }
    
    trainer.train(args.model, **hyperparams)


if __name__ == "__main__":
    main()