 
# Quick Start Guide - 5 Minutes Setup

## 1️⃣ Installation (1 min)
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## 2️⃣ DVC Setup (1 min)
```bash
mkdir -p /tmp/dvc-storage
dvc remote add -d myremote /tmp/dvc-storage
python src/data/data_loader.py
dvc add data/raw/*.csv
dvc push
```

## 3️⃣ Training (2 min)
```bash
# Lancer MLflow
docker-compose up -d mlflow

# Entraîner
python src/models/train.py --model randomforest

# Voir résultats: http://localhost:5000
```

## 4️⃣ Déploiement (1 min)
```bash
cp models/randomforest_model.pkl models/production/model.pkl
docker-compose up -d api
curl http://localhost:8000/health
```

## ✅ C'est tout!

- MLflow: http://localhost:5000
- API: http://localhost:8000/docs
- Health: http://localhost:8000/health