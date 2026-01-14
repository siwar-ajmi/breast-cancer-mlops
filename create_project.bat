@echo off
echo Creation de l'architecture MLOps...
echo.

REM 1. Créer le répertoire principal
if not exist "breast-cancer-mlops" (
    mkdir "breast-cancer-mlops"
    echo ✓ Repertoire principal cree
) else (
    echo ✗ Repertoire existe deja
)

cd "breast-cancer-mlops"
echo.

REM 2. Créer les dossiers
echo Creation des dossiers...
mkdir config 2>nul
mkdir src 2>nul
mkdir src\data 2>nul
mkdir src\features 2>nul
mkdir src\models 2>nul
mkdir src\api 2>nul
mkdir pipelines 2>nul
mkdir scripts 2>nul
mkdir tests 2>nul
mkdir monitoring 2>nul
mkdir notebooks 2>nul
mkdir data 2>nul
mkdir data\raw 2>nul
mkdir models 2>nul
mkdir models\production 2>nul
mkdir docs 2>nul
mkdir .dvc 2>nul
echo ✓ Tous les dossiers crees
echo.

REM 3. Créer les fichiers __init__.py
echo Creation des fichiers __init__.py...
type nul > src\__init__.py
type nul > src\data\__init__.py
type nul > src\features\__init__.py
type nul > src\models\__init__.py
type nul > src\api\__init__.py
type nul > pipelines\__init__.py
type nul > tests\__init__.py
echo ✓ Fichiers __init__.py crees
echo.

REM 4. Créer les fichiers Python
echo Creation des fichiers Python...
type nul > src\data\data_loader.py
type nul > src\features\preprocessing.py
type nul > src\models\train.py
type nul > src\api\app.py
type nul > pipelines\training_pipeline.py
type nul > scripts\optimize.py
type nul > scripts\retrain.py
echo ✓ Fichiers Python crees
echo.

REM 5. Créer les fichiers de test
echo Creation des fichiers de test...
type nul > tests\test_api.py
type nul > tests\test_models.py
type nul > tests\test_data.py
echo ✓ Fichiers de test crees
echo.

REM 6. Créer les fichiers de configuration
echo Creation des fichiers de configuration...
type nul > config\config.yaml
type nul > monitoring\prometheus.yml
type nul > docs\workflow.md
echo ✓ Fichiers de configuration crees
echo.

REM 7. Créer le notebook
echo Creation du notebook...
type nul > notebooks\exploration.ipynb
echo ✓ Notebook cree
echo.

REM 8. Créer les fichiers racine
echo Creation des fichiers racine...
type nul > README.md
type nul > QUICKSTART.md
type nul > requirements.txt
type nul > setup.py
type nul > Dockerfile
type nul > Dockerfile.api
type nul > docker-compose.yml
type nul > docker-compose.monitoring.yml
type nul > .gitignore
type nul > .gitlab-ci.yml
type nul > dvc.yaml
echo ✓ Fichiers racine crees
echo.

REM 9. Créer le fichier DVC config
echo Creation du fichier DVC config...
type nul > .dvc\config
echo ✓ Fichier DVC config cree
echo.

REM 10. Afficher la structure
echo ===============================
echo STRUCTURE FINALE DU PROJET
echo ===============================
dir /s /b | find /v "Volume" | find /v "Directory"
echo.
echo ✓ Architecture MLOps cree avec succes !
echo.
pause