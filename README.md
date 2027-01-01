# Eco-Smart Classifier
![CI](https://github.com/dehah2112/eco-smart-classifier/actions/workflows/ci.yml/badge.svg)


Machine learning project built during my Professional Master's in Software Engineering (ISET Sfax). It covers text processing (NLP), classification, regression and clustering, and exposes the trained models through a FastAPI service and a small web interface.

## What it does

- Cleans and prepares text with NLTK.
- Builds features with TF-IDF and trains classification and regression models (scikit-learn).
- Explores the data with K-Means clustering and PCA, and tunes models with GridSearchCV.
- Tracks experiments with MLflow.
- Describes the data and training pipeline with DVC (`dvc.yaml`, `params.yaml`).
- Serves predictions through a REST API (`api/main.py`, FastAPI) and a web interface (`app.py`).
- Includes automated tests (pytest), a Dockerfile and a GitHub Actions workflow.

## Project structure

| Path | Content |
|---|---|
| `src/preprocess.py` | Data preparation |
| `src/nlp_pipeline.py` | NLP pipeline |
| `src/train_clf.py` | Classification model training |
| `src/train_reg.py` | Regression model training |
| `src/cluster.py` | Clustering |
| `src/multimodal.py` | Multimodal features |
| `src/predict.py` | Inference |
| `api/` | FastAPI service and request schemas |
| `app.py` | Web interface |
| `tests/` | pytest tests: API, data, model, NLP, pipeline |
| `dvc.yaml`, `params.yaml` | Pipeline definition and parameters |
| `Dockerfile` | Container image |
| `.github/workflows/ci.yml` | Continuous integration workflow |

## Continuous integration

The workflow runs on every push to `main` or `develop` and on pull requests to `main`, in three steps:

1. **Lint**: Black (format check), Flake8 (max line length 100) and isort on `src/`, `api/` and `tests/`.
2. **Tests**: pytest with a coverage report on `src/` and `api/`. Tests that need the DVC dataset or the trained models are skipped in CI, because neither is stored in the repository (`tests/test_api.py` is excluded from this run).
3. **Docker**: builds the image.

## Data and models

The dataset is tracked with DVC (`data/raw/dataset_ProjetML_2026.csv.dvc`) and is not stored in this repository. Trained models are not versioned either: they are produced by the training scripts in `src/`.

## Main dependencies

Python, scikit-learn, pandas, NumPy, SciPy, NLTK, gensim, FastAPI, Streamlit, MLflow, DVC, pytest. The full list is in `requirements.txt`.

## Install and test

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pytest tests/ -v --ignore=tests/test_api.py
```

## Author

Dehah M’Seissa · [Portfolio](https://dehah-mseissa.netlify.app) · [LinkedIn](https://www.linkedin.com/in/dehah-m%E2%80%99beirick-a8794739b)