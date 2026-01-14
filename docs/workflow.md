 
# Workflow MLOps Complet

## 📊 Workflow de Développement

### 1. Développement Local
```bash
git clone <repo>
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Test
pytest tests/ -v

# Formatage
black src/
flake8 src/