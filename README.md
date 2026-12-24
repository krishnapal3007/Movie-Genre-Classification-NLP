# CineGenre AI — Movie Genre Classification

A multi-class **Movie Plot & Script Genre Predictor** across **27 genres** powered by **TF-IDF (60,000 n-grams)** and **Logistic Regression**, built with Flask.

## Project Structure

- `app.py` — Flask web server and REST API (`/`, `/api/info`, `/api/predict`)
- `genre_engine.py` — Inference engine returning top-5 genre probabilities and explainable TF-IDF plot keywords
- `train.py` — Standalone Python training script (replaces Jupyter notebook)
- `templates/index.html` — Interactive CineGenre AI web UI
- `movie_genre_model.pkl` & `movie_genre_tfidf.pkl` — Pre-trained classifier and TF-IDF vectorizer

## Quick Start

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 app.py
```

Open `http://127.0.0.1:5003` in your browser (or press **F5** in VS Code).
