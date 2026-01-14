"""
Model training with Optuna optimization and MLflow tracking.
Each Optuna trial is logged as a nested MLflow run.
"""

import argparse
import mlflow
import mlflow.sklearn
import optuna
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
    def __init__(self, experiment_name="breast-cancer-classification"):
        mlflow.set_experiment(experiment_name)

        self.models_dir = Path("models")
        self.models_dir.mkdir(exist_ok=True)

        # Load data
        loader = DataLoader()
        X, y, _, _ = loader.load_data()

        preprocessor = Preprocessor()
        X_train, X_test, y_train, y_test = split_data(X, y)

        self.X_train = preprocessor.fit_transform(X_train)
        self.X_test = preprocessor.transform(X_test)
        self.y_train = y_train
        self.y_test = y_test

    # =========================
    # OPTUNA OBJECTIVE FUNCTION
    # =========================
    def objective(self, trial, model_type):
        with mlflow.start_run(
            nested=True,
            run_name=f"{model_type}_trial_{trial.number}"
        ):

            if model_type == "randomforest":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 50, 300),
                    "max_depth": trial.suggest_int("max_depth", 2, 20),
                    "min_samples_split": trial.suggest_int("min_samples_split", 2, 10)
                }

                model = RandomForestClassifier(
                    **params,
                    random_state=42
                )

            elif model_type == "svm":
                params = {
                    "C": trial.suggest_float("C", 0.01, 10.0, log=True),
                    "kernel": trial.suggest_categorical("kernel", ["linear", "rbf"])
                }

                model = SVC(
                    **params,
                    probability=True,
                    random_state=42
                )

            else:
                raise ValueError("Unsupported model type")

            # Log parameters
            mlflow.log_param("model_type", model_type)
            mlflow.log_params(params)

            # Train
            model.fit(self.X_train, self.y_train)

            # Evaluate
            y_pred = model.predict(self.X_test)
            f1 = f1_score(self.y_test, y_pred, average="weighted")
            accuracy = accuracy_score(self.y_test, y_pred)

            # Log metrics
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("accuracy", accuracy)

            return f1

    # =========================
    # OPTUNA OPTIMIZATION
    # =========================
    def optimize(self, model_type="randomforest", n_trials=20):
        with mlflow.start_run(run_name=f"{model_type}_optuna"):

            study = optuna.create_study(direction="maximize")
            study.optimize(
                lambda trial: self.objective(trial, model_type),
                n_trials=n_trials
            )

            # Log Optuna summary
            mlflow.log_metric("best_f1_optuna", study.best_value)
            mlflow.log_param("n_trials", n_trials)
            mlflow.log_params(study.best_params)

            logger.info(f"Best parameters: {study.best_params}")

            # Retrain best model
            if model_type == "randomforest":
                best_model = RandomForestClassifier(
                    **study.best_params,
                    random_state=42
                )
            else:
                best_model = SVC(
                    **study.best_params,
                    probability=True,
                    random_state=42
                )

            best_model.fit(self.X_train, self.y_train)

            y_pred = best_model.predict(self.X_test)

            metrics = {
                "accuracy": accuracy_score(self.y_test, y_pred),
                "f1_score": f1_score(self.y_test, y_pred, average="weighted"),
                "precision": precision_score(self.y_test, y_pred, average="weighted"),
                "recall": recall_score(self.y_test, y_pred, average="weighted")
            }

            for k, v in metrics.items():
                mlflow.log_metric(k, v)

            # Log model
            mlflow.sklearn.log_model(best_model, "best_model")

            # Save locally
            model_path = self.models_dir / f"{model_type}_best_model.pkl"
            joblib.dump(best_model, model_path)
            mlflow.log_artifact(str(model_path))

            logger.info("\n" + classification_report(self.y_test, y_pred))
            logger.info(f"Best model saved at: {model_path}")

            return best_model, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["randomforest", "svm"], default="randomforest")
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()

    trainer = ModelTrainer()
    trainer.optimize(args.model, args.trials)


if __name__ == "__main__":
    main()
