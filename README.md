# heart-disease-mlops
Machine Learning Operations (MLOps) AIMLCZG523 Assignment 01

heart-disease-mlops/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Linting, unit tests, training check
├── config/
│   └── config.yaml                # Paths, target column, hyperparameters
├── data/
│   ├── raw/                       # Downloaded dataset (gitignored or tracked per preference)
│   └── processed/                 # Cleaned / split artifacts if needed
├── k8s/
│   ├── deployment.yaml            # Kubernetes Deployment for FastAPI
│   └── service.yaml               # Kubernetes Service (LoadBalancer / NodePort)
├── models/                        # Saved model & preprocessing pipeline
├── notebooks/                     # Optional EDA exploration notebook
├── reports/
│   └── screenshots/               # MLflow, CI/CD, K8s, Grafana/API screenshots
├── src/
│   ├── __init__.py
│   ├── data_prep.py               # Download, clean, split, build preprocessor
│   ├── train.py                   # Train models, tune, log to MLflow, save best
│   ├── predict.py                 # Inference helper loading pipeline + model
│   └── app.py                     # FastAPI app (/health, /predict, logging/metrics)
├── tests/
│   ├── test_data_prep.py
│   └── test_model.py
├── .dockerignore
├── .gitignore
├── Dockerfile
└── requirements.txt
