import os

from flask import Flask, jsonify, request, send_from_directory
from pydantic import ValidationError

from tia_app.main import (
    BASE_DIR,
    PatientInput,
    _build_features,
    _feature_columns,
    _model,
    _threshold,
)


app = Flask(
    __name__,
    static_folder=os.path.join(BASE_DIR, "frontend"),
    static_url_path="/static",
)


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model": "Random Forest (Proposed TIA Risk)",
            "threshold": _threshold,
            "features": len(_feature_columns),
        }
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}

    try:
        patient = PatientInput(**payload)
    except ValidationError as exc:
        return jsonify({"error": "Invalid input", "details": exc.errors()}), 422

    X = _build_features(patient)
    proba = _model.predict_proba(X)[0]
    prob = float(proba[1])
    prediction = int(prob >= _threshold)

    if prob < 0.40:
        risk_level = "Low"
        risk_color = "green"
    elif prob < _threshold:
        risk_level = "Moderate"
        risk_color = "orange"
    else:
        risk_level = "High"
        risk_color = "red"

    return jsonify(
        {
            "probability": round(prob, 4),
            "probability_percent": round(prob * 100, 1),
            "prediction": prediction,
            "risk_level": risk_level,
            "risk_color": risk_color,
            "threshold_used": _threshold,
        }
    )


@app.get("/")
def index():
    return send_from_directory(os.path.join(BASE_DIR, "frontend"), "index.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    app.run(host="0.0.0.0", port=port)
