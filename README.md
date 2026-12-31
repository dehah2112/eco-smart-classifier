# Eco-Smart Classifier

Text classification project (NLP) built during my Professional Master's in Software Engineering (ISET Sfax). It trains and compares classical machine learning models on text data and serves the best one through an API and a small web interface.

## What it does

- Cleans and prepares text with NLTK.
- Turns documents into TF-IDF features.
- Explores the data with K-Means clustering and PCA.
- Tunes models with GridSearchCV.
- Serves predictions with FastAPI and a Streamlit app (`app.py`).
- Tracks experiments with MLflow [check: keep only if MLflow is used in the code].
- Reproducible pipeline described in `dvc.yaml` and `params.yaml`.

## Project structure

| Path | Content |
|---|---|
| `src/` | Data preparation, training and evaluation code |
| `api/` | FastAPI service |
| `app.py` | Streamlit interface |
| `data/raw/` | Raw data |
| `models/` | Trained models |
| `tests/` | Automated tests |
| `Dockerfile` | Container image |
| `.github/workflows/` | CI workflow |

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Then start what you need [check these commands against your code]:

```bash
uvicorn api.main:app --reload     # API on http://127.0.0.1:8000/docs
streamlit run app.py              # web interface
pytest                            # tests
```

## Results

[Fill in with your real numbers: dataset size, best model, accuracy / F1 on the test set. Do not publish figures you did not measure.]

## Author

Dehah M’Seissa · [Portfolio](https://dehah-mseissa.netlify.app) · [LinkedIn](https://www.linkedin.com/in/dehah-m%E2%80%99beirick-a8794739b)
