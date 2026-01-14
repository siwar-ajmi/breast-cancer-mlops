 """Script for automated model retraining."""

import schedule
import time
import logging
from datetime import datetime
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.models.train import ModelTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def retrain_job():
    """Retrain model periodically."""
    logger.info(f"Starting retraining job at {datetime.now()}")
    
    try:
        trainer = ModelTrainer(experiment_name="automated-retraining")
        model, metrics = trainer.train(model_type="randomforest", n_estimators=100)
        
        logger.info(f"Retraining completed. Metrics: {metrics}")
        
        # Optional: Deploy model if metrics improved
        # compare_with_current_model(metrics)
        
    except Exception as e:
        logger.error(f"Retraining failed: {e}")


def main():
    """Schedule retraining jobs."""
    # Schedule daily retraining at 2 AM
    schedule.every().day.at("02:00").do(retrain_job)
    
    # For testing: run every 5 minutes
    schedule.every(5).minutes.do(retrain_job)
    
    logger.info("Scheduler started. Retraining will run daily at 02:00.")
    
    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    # For testing, run once
    retrain_job()
    
    # Uncomment to run as daemon
    # main()
