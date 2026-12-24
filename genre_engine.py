"""Explainable Movie Genre Classification inference engine."""

from __future__ import annotations

import os
import re
import time
from typing import Any

import joblib
import numpy as np


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


class GenreEngine:
    """Loads the trained LogisticRegression classifier and TF-IDF vectorizer once."""

    def __init__(self, base_dir: str = ".") -> None:
        self.model = joblib.load(os.path.join(base_dir, "movie_genre_model.pkl"))
        self.vectorizer = joblib.load(os.path.join(base_dir, "movie_genre_tfidf.pkl"))
        self.feature_names = np.array(self.vectorizer.get_feature_names_out())
        self.genres = [str(g) for g in self.model.classes_]

    def get_info(self) -> dict[str, Any]:
        return {
            "model_type": type(self.model).__name__,
            "num_genres": len(self.genres),
            "genres": self.genres,
            "vocab_size": int(len(self.vectorizer.vocabulary_)),
        }

    def predict(self, title: str, description: str) -> dict[str, Any]:
        start = time.perf_counter()
        combined = f"{title} {clean_text(description)}".strip()
        vec = self.vectorizer.transform([combined])

        probs = self.model.predict_proba(vec)[0]
        top_indices = np.argsort(probs)[::-1][:5]
        top_idx = int(top_indices[0])
        predicted_genre = str(self.model.classes_[top_idx])

        top_genres = [
            {
                "genre": str(self.model.classes_[i]),
                "probability": round(float(probs[i]) * 100.0, 2),
            }
            for i in top_indices
        ]

        # Extract top contributing TF-IDF n-grams for the predicted genre
        nz_cols = vec.nonzero()[1]
        class_coefs = self.model.coef_[top_idx]
        triggers = []
        for col in nz_cols:
            score = float(vec[0, col]) * float(class_coefs[col])
            if score > 0:
                triggers.append((str(self.feature_names[col]), round(score, 4)))
        triggers.sort(key=lambda x: x[1], reverse=True)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "title": title,
            "predicted_genre": predicted_genre,
            "confidence": top_genres[0]["probability"],
            "top_genres": top_genres,
            "keywords": [{"word": w, "score": s} for w, s in triggers[:8]],
            "latency_ms": elapsed_ms,
        }
