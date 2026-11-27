"""API de inferencia: POST /predict con {"features": [sl, sw, pl, pw]} -> {"prediction": int}."""
import joblib
import pandas as pd
from flask import Flask, Response, jsonify, request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest


FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}

PREDICTION_COUNTER = Counter(
    "iris_prediction_count",
    "Contador de predicciones del modelo Iris por especie",
    ["species"],
)

app = Flask(__name__)
model = joblib.load("model.pkl")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/metrics")
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    features = data.get("features")
    if not isinstance(features, list) or len(features) != len(FEATURES):
        return jsonify({"error": f"'features' debe ser una lista de {len(FEATURES)} números"}), 400
    try:
        X = pd.DataFrame([[float(v) for v in features]], columns=FEATURES)
    except (TypeError, ValueError):
        return jsonify({"error": "Todas las features deben ser numéricas"}), 400
    
    prediction = int(model.predict(X)[0])
    species = SPECIES.get(prediction, "unknown")
    PREDICTION_COUNTER.labels(species=species).inc()
    return jsonify({"prediction": prediction, "species": species})



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
