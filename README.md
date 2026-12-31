# Eco-Smart Classifier

Text classification project (NLP) built during my Professional Master's in Software Engineering (ISET Sfax). It trains and compares classical machine learning models on text data and serves the best one through an API and a small web interface.

## What it does

- Cleans and prepares text with NLTK.
- Turns documents into TF-IDF features.
- Explores the data with K-Means clustering and PCA.
- Tunes models with GridSearchCV.
- Tracks experiments with MLflow.
- Describes the training pipeline and its parameters in `dvc.yaml` and `params.yaml` (DVC).
- Serves predictions with FastAPI (`api/`) and a Streamlit app (`app.py`).
- Includes automated tests (`tests/`, pytest) and a Dockerfile.

## Project structure

| Path | Content |
|---|---|
| `src/` | Data preparation, training and evaluation code |
| `api/` | FastAPI service |
| `app.py` | Streamlit interface |
| `data/` | Data |
| `models/` | Trained models |
| `tests/` | Automated tests |
| `dvc.yaml`, `params.yaml` | Pipeline definition and parameters |
| `Dockerfile` | Container image |
| `.github/` | CI workflow |

## Main dependencies

Python, scikit-learn, pandas, NumPy, SciPy, NLTK, gensim, FastAPI, Streamlit, MLflow, DVC, SHAP, Evidently, pytest. The full list is in `requirements.txt`.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
streamlit run app.py          # web interface
pytest                        # tests
```

## Author

Dehah M’Seissa · [Portfolio](https://dehah-mseissa.netlify.app) · [LinkedIn](https://www.linkedin.com/in/dehah-m%E2%80%99beirick-a8794739b)
