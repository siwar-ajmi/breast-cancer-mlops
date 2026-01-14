 
from setuptools import setup, find_packages

setup(
    name="breast-cancer-mlops",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "scikit-learn>=1.3.0",
        "pandas>=2.0.3",
        "numpy>=1.24.3",
        "mlflow>=2.8.0",
        "zenml>=0.45.0",
        "optuna>=3.4.0",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
    ],
    author="MLOps Team",
    description="MLOps project for breast cancer classification",
    python_requires=">=3.9",
)