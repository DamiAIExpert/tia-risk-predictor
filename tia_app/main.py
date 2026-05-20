import os
import numpy as np
import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

# ---------------------------------------------------------------------------
# Load model package
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "Q3_Existing_vs_Proposed_Model_Comparison",
    "Saved_Models",
    "proposed_best_model_package.joblib",
)

import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _pkg = joblib.load(MODEL_PATH)

_model: object = _pkg["model"]
_feature_columns: list = _pkg["feature_columns"]
_threshold: float = _pkg["threshold"]  # 0.84

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="TIA Risk Predictor", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Input schema  (all optional — missing values are flagged automatically)
# ---------------------------------------------------------------------------
class PatientInput(BaseModel):
    # Demographics
    age: Optional[float] = None
    gender: Optional[str] = None           # "Female" | "Male" | "Unknown"
    ever_married: Optional[str] = None     # "Yes" | "No" | "Unknown"
    work_type: Optional[str] = None        # "Private" | "Self-employed" | "Govt_job" | "children" | "Never_worked"
    residence_type: Optional[str] = None   # "Urban" | "Rural"

    # Clinical
    hypertension: Optional[int] = None         # 0 | 1
    high_blood_pressure: Optional[int] = None  # 0 | 1
    heart_disease: Optional[int] = None        # 0 | 1
    irregular_heartbeat: Optional[int] = None  # 0 | 1
    avg_glucose_level: Optional[float] = None
    bmi: Optional[float] = None
    smoking_status: Optional[str] = None  # "smokes" | "formerly smoked" | "never smoked" | "Unknown"

    # Symptoms
    dizziness: Optional[int] = None
    fatigue_weakness: Optional[int] = None
    chest_pain: Optional[int] = None
    shortness_of_breath: Optional[int] = None
    swelling_edema: Optional[int] = None
    neck_jaw_shoulder_back_pain: Optional[int] = None
    excessive_sweating: Optional[int] = None
    persistent_cough: Optional[int] = None
    nausea_vomiting: Optional[int] = None
    chest_discomfort_activity: Optional[int] = None
    cold_hands_feet: Optional[int] = None
    snoring_sleep_apnea: Optional[int] = None
    anxiety_doom: Optional[int] = None


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
_SMOKING_MAP = {
    "smokes": "smokes",
    "formerly smoked": "formerly_smoked",
    "formerly_smoked": "formerly_smoked",
    "never smoked": "never_smoked",
    "never_smoked": "never_smoked",
    "unknown": "Unknown",
}

_WORK_MAP = {
    "private": "Private",
    "self-employed": "Self_employed",
    "self_employed": "Self_employed",
    "govt_job": "Govt_job",
    "children": "children",
    "never_worked": "Never_worked",
    "unknown": "Unknown",
}

_BINARY_CLINICAL = [
    "hypertension", "high_blood_pressure", "heart_disease", "irregular_heartbeat",
]

_SYMPTOMS = [
    "dizziness", "fatigue_weakness", "chest_pain", "shortness_of_breath",
    "swelling_edema", "neck_jaw_shoulder_back_pain", "excessive_sweating",
    "persistent_cough", "nausea_vomiting", "chest_discomfort_activity",
    "cold_hands_feet", "snoring_sleep_apnea", "anxiety_doom",
]


def _build_features(d: PatientInput) -> np.ndarray:
    f: dict = {}

    # --- Numerical ---
    f["age"] = d.age if d.age is not None else 0.0
    f["avg_glucose_level"] = d.avg_glucose_level if d.avg_glucose_level is not None else 0.0
    f["bmi"] = d.bmi if d.bmi is not None else 0.0

    # --- Binary clinical ---
    for field in _BINARY_CLINICAL:
        val = getattr(d, field)
        f[field] = int(val) if val is not None else 0

    # --- Proxy variables ---
    f["glucose_high_proxy"] = 1 if (d.avg_glucose_level is not None and d.avg_glucose_level >= 126) else 0
    f["obesity_proxy"] = 1 if (d.bmi is not None and d.bmi >= 30.0) else 0

    ss_raw = (d.smoking_status or "").lower()
    ss_key = _SMOKING_MAP.get(ss_raw, "Unknown")
    f["smoking_risk"] = 1 if ss_key in ("smokes", "formerly_smoked") else 0

    # --- Symptoms ---
    for field in _SYMPTOMS:
        val = getattr(d, field)
        f[field] = int(val) if val is not None else 0

    # --- Missing indicators ---
    f["gender_missing"] = 0 if d.gender else 1
    f["heart_disease_missing"] = 0 if d.heart_disease is not None else 1
    f["irregular_heartbeat_missing"] = 0 if d.irregular_heartbeat is not None else 1
    f["avg_glucose_level_missing"] = 0 if d.avg_glucose_level is not None else 1
    f["glucose_high_proxy_missing"] = 0 if d.avg_glucose_level is not None else 1
    f["bmi_missing"] = 0 if d.bmi is not None else 1
    f["obesity_proxy_missing"] = 0 if d.bmi is not None else 1
    f["smoking_status_missing"] = 0 if d.smoking_status else 1
    f["smoking_risk_missing"] = 0 if d.smoking_status else 1
    f["ever_married_missing"] = 0 if d.ever_married else 1
    f["work_type_missing"] = 0 if d.work_type else 1
    f["residence_type_missing"] = 0 if d.residence_type else 1

    for sym in _SYMPTOMS:
        val = getattr(d, sym)
        f[f"{sym}_missing"] = 0 if val is not None else 1

    # --- One-hot: gender ---
    gender = (d.gender or "Unknown").strip()
    f["gender_Female"] = 1 if gender == "Female" else 0
    f["gender_Male"] = 1 if gender == "Male" else 0
    f["gender_Unknown"] = 1 if gender not in ("Female", "Male") else 0

    # --- One-hot: smoking_status ---
    f["smoking_status_Unknown"] = 1 if ss_key == "Unknown" else 0
    f["smoking_status_formerly_smoked"] = 1 if ss_key == "formerly_smoked" else 0
    f["smoking_status_never_smoked"] = 1 if ss_key == "never_smoked" else 0
    f["smoking_status_smokes"] = 1 if ss_key == "smokes" else 0

    # --- One-hot: ever_married ---
    em = (d.ever_married or "Unknown").strip()
    f["ever_married_No"] = 1 if em == "No" else 0
    f["ever_married_Unknown"] = 1 if em not in ("Yes", "No") else 0
    f["ever_married_Yes"] = 1 if em == "Yes" else 0

    # --- One-hot: work_type ---
    wt_raw = (d.work_type or "").lower().strip()
    wt_key = _WORK_MAP.get(wt_raw, "Unknown")
    f["work_type_Govt_job"] = 1 if wt_key == "Govt_job" else 0
    f["work_type_Never_worked"] = 1 if wt_key == "Never_worked" else 0
    f["work_type_Private"] = 1 if wt_key == "Private" else 0
    f["work_type_Self_employed"] = 1 if wt_key == "Self_employed" else 0
    f["work_type_Unknown"] = 1 if wt_key == "Unknown" else 0
    f["work_type_children"] = 1 if wt_key == "children" else 0

    # --- One-hot: residence_type ---
    rt = (d.residence_type or "Unknown").strip()
    f["residence_type_Rural"] = 1 if rt == "Rural" else 0
    f["residence_type_Unknown"] = 1 if rt not in ("Urban", "Rural") else 0
    f["residence_type_Urban"] = 1 if rt == "Urban" else 0

    # Build feature vector in exact model order
    return np.array([[f[col] for col in _feature_columns]], dtype=float)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "Random Forest (Proposed TIA Risk)",
        "threshold": _threshold,
        "features": len(_feature_columns),
    }


@app.post("/predict")
def predict(patient: PatientInput):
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

    return {
        "probability": round(prob, 4),
        "probability_percent": round(prob * 100, 1),
        "prediction": prediction,
        "risk_level": risk_level,
        "risk_color": risk_color,
        "threshold_used": _threshold,
    }


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "frontend", "index.html"))


app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "frontend")), name="static")
