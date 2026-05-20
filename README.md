---
title: TIA Risk Predictor
emoji: 💻
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: TIA risk prediction model
---

# TIA Risk Predictor

A lightweight web application for estimating transient ischemic attack (TIA) risk from demographic, clinical, and symptom inputs. The project wraps a trained scikit-learn model in a Flask API and serves a browser-based form for interactive predictions.

The app is packaged for Hugging Face Spaces using Docker, so it can be deployed as a public demo without running a separate backend service.

## What It Does

- Collects patient-level risk factors through a responsive frontend form.
- Applies the same feature engineering used during model development.
- Loads the packaged proposed TIA risk model from `joblib`.
- Returns a probability, binary prediction, risk band, and threshold used.
- Exposes a small JSON API for programmatic use.

## Repository Structure

```text
.
|-- Dockerfile
|-- README.md
|-- tia_app/
|   |-- app.py                 # Flask deployment entrypoint
|   |-- main.py                # Original FastAPI app and feature engineering
|   |-- requirements.txt
|   `-- frontend/
|       `-- index.html         # Web UI
`-- Q3_Existing_vs_Proposed_Model_Comparison/
    `-- Saved_Models/
        `-- proposed_best_model_package.joblib
```

The model file is tracked with Git LFS because it is large.

## Model Package

The deployed app expects the packaged model at:

```text
Q3_Existing_vs_Proposed_Model_Comparison/Saved_Models/proposed_best_model_package.joblib
```

The package contains:

- `model`: trained classifier
- `feature_columns`: ordered feature list expected by the model
- `threshold`: decision threshold used for the binary prediction

## API

### Health Check

```http
GET /health
```

Example response:

```json
{
  "status": "ok",
  "model": "Random Forest (Proposed TIA Risk)",
  "threshold": 0.84,
  "features": 67
}
```

### Prediction

```http
POST /predict
Content-Type: application/json
```

Example request:

```json
{
  "age": 67,
  "gender": "Female",
  "ever_married": "Yes",
  "work_type": "Private",
  "residence_type": "Urban",
  "hypertension": 1,
  "high_blood_pressure": 1,
  "heart_disease": 0,
  "irregular_heartbeat": 0,
  "avg_glucose_level": 150,
  "bmi": 31,
  "smoking_status": "formerly smoked",
  "dizziness": 1
}
```

Example response:

```json
{
  "probability": 1.0,
  "probability_percent": 100.0,
  "prediction": 1,
  "risk_level": "High",
  "risk_color": "red",
  "threshold_used": 0.84
}
```

All input fields are optional. Missing values are handled by the feature engineering layer using default values and missingness indicators.

## Local Development

Install dependencies:

```bash
pip install -r tia_app/requirements.txt
```

Run with Flask:

```bash
python -m flask --app tia_app.app run --host 127.0.0.1 --port 7860
```

Open:

```text
http://127.0.0.1:7860
```

For a production-like local run on Linux/macOS:

```bash
gunicorn --bind 0.0.0.0:7860 --workers 1 --threads 2 --timeout 120 tia_app.app:app
```

## Docker

Build:

```bash
docker build -t tia-risk-predictor .
```

Run:

```bash
docker run --rm -p 7860:7860 tia-risk-predictor
```

Then open:

```text
http://localhost:7860
```

## Deploy To Hugging Face Spaces

1. Create a new Hugging Face Space.
2. Select **Docker** as the Space SDK.
3. Import or connect this GitHub repository.
4. Make sure Git LFS is enabled so the `.joblib` model is available.
5. Let the Space build from the included `Dockerfile`.

The app listens on port `7860`, which is declared in the Hugging Face metadata at the top of this README.

## Important Disclaimer

This project is for educational and demonstration purposes only. It is not a medical device, diagnostic system, or substitute for clinical judgment. Predictions should not be used to make medical decisions without review by a qualified healthcare professional.
