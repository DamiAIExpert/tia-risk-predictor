---
title: TIA Risk Predictor
emoji: T
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# TIA Risk Predictor

Flask web app for the proposed TIA risk model.

## Local Run

```bash
pip install -r tia_app/requirements.txt
gunicorn --bind 0.0.0.0:7860 tia_app.app:app
```

Then open `http://localhost:7860`.

## Hugging Face Spaces

Create a new Space with Docker SDK, then push this repository. The Docker build includes:

- `tia_app/`
- `Q3_Existing_vs_Proposed_Model_Comparison/Saved_Models/proposed_best_model_package.joblib`

The app listens on port `7860`.
