"""Flask web server for CineGenre AI (Movie Genre Classification)."""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from genre_engine import GenreEngine


app = Flask(__name__)
engine = GenreEngine(base_dir=".")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/info", methods=["GET"])
def info():
    return jsonify(engine.get_info())


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    title = str(data.get("title", "")).strip()
    description = str(data.get("description", "")).strip()
    if not title and not description:
        return jsonify({"error": "Please enter a movie title or plot description."}), 400
    return jsonify(engine.predict(title, description))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5003, debug=True, use_reloader=False)
