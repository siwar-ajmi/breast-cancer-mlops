# Projet MLOps - Classification Cancer du Sein UCI

Classification binaire pour prédire si une tumeur est maligne ou bénigne en utilisant le dataset UCI Breast Cancer.

## 🎯 Objectifs

Implémentation complète d'un workflow MLOps incluant:
- ✅ Versioning du code (Git) et des données (DVC)
- ✅ Conteneurisation (Docker/Docker Compose)
- ✅ Tracking des expériences (MLflow)
- ✅ Pipeline reproductible (ZenML)
- ✅ Optimisation (Optuna)
- ✅ CI/CD (GitLab CI)
- ✅ Déploiement API (FastAPI)
- ✅ Monitoring (Prometheus/Grafana)

## 🚀 Quick Start

### Installation
```bash
# Cloner le repo
git clone https://gitlab.com/votre-username/breast-cancer-mlops.git
cd breast-cancer-mlops

# Créer environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# Installer dépendances
pip install -r requirements.txt
pip install -e .
```

### Configuration DVC
```bash
# Setup remote (exemple local pour test)
mkdir -p /tmp/dvc-storage
dvc remote add -d myremote /tmp/dvc-storage

# Charger les données
python src/data/data_loader.py

# Tracker avec DVC
dvc add data/raw/features.csv data/raw/target.csv
dvc push

# Commit
git add data/raw/*.dvc .dvc/config
git commit -m "Add data with DVC"
```

### Lancer MLflow
```bash
# Option 1: Docker Compose
docker-compose up -d mlflow

# Option 2: Direct
mlflow server --host 0.0.0.0 --port 5000

# Accès: http://localhost:5000
```

### Setup ZenML
```bash
zenml init
zenml integration install mlflow sklearn
zenml experiment-tracker register mlflow_tracker --flavor=mlflow
zenml stack register mlops_stack -a default -o default -e mlflow_tracker
zenml stack set mlops_stack
```

### Entraînement
```bash
# Baseline RandomForest
python src/models/train.py --model randomforest --n_estimators 100

# SVM
python src/models/train.py --model svm --C 1.0

# Pipeline ZenML
python pipelines/training_pipeline.py

# Optimisation Optuna
python scripts/optimize.py --n_trials 10
```

### Déploiement
```bash
# Copier meilleur modèle en production
cp models/randomforest_model.pkl models/production/model.pkl

# Lancer API
docker-compose up -d api

# Test
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]}'
```

## 📊 Architecture

- **Dataset**: UCI Breast Cancer (569 samples, 30 features)
- **Modèles**: RandomForest, SVM
- **Métrique**: F1-Score, Accuracy
- **Pipeline**: Data → Preprocessing → Training → Evaluation → Export
- **API**: FastAPI avec endpoints /predict, /health, /metrics

## 🔄 Workflow CI/CD

1. **Push code** → GitLab CI déclenché
2. **Tests** → Lint + Unit tests
3. **Build** → Images Docker
4. **Deploy** → API en production

## 📈 Résultats

- Baseline: ~95% accuracy
- Optimisé: ~97% accuracy
- Latence API: <50ms

## 🧪 Tests
```bash
pytest tests/ -v --cov=src
black --check src/
flake8 src/ --max-line-length=100
```

## 📖 Documentation

- README.md: Guide complet
- QUICKSTART.md: Démarrage rapide
- docs/: Documentation détaillée

## 👥 Auteurs

MLOps Team - 2025

## 📝 Licence

MIT License