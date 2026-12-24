"""Training script for Movie Genre Classification using TF-IDF and Logistic Regression."""

from __future__ import annotations

import argparse
import os
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def train_model(train_path: str = "Genre Classification Dataset.csv/train_data.txt", output_dir: str = ".") -> None:
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Dataset not found at '{train_path}'")

    df = pd.read_csv(
        train_path,
        sep=" ::: ",
        engine="python",
        names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
    )
    df["CLEAN_DESCRIPTION"] = df["DESCRIPTION"].fillna("").apply(clean_text)
    df["TEXT"] = df["TITLE"].fillna("") + " " + df["CLEAN_DESCRIPTION"]

    X = df["TEXT"]
    y = df["GENRE"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    tfidf = TfidfVectorizer(
        max_features=60000,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    model = LogisticRegression(max_iter=1500, C=2.0, random_state=42)
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(output_dir, "movie_genre_model.pkl"))
    joblib.dump(tfidf, os.path.join(output_dir, "movie_genre_tfidf.pkl"))
    print("Saved movie_genre_model.pkl and movie_genre_tfidf.pkl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Movie Genre Classification model.")
    parser.add_argument(
        "--train-path",
        default="Genre Classification Dataset.csv/train_data.txt",
        help="Path to train_data.txt",
    )
    parser.add_argument("--output-dir", default=".", help="Output directory for model files")
    args = parser.parse_args()
    train_model(args.train_path, args.output_dir)


if __name__ == "__main__":
    main()
