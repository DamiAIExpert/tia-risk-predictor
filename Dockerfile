FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY tia_app/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY tia_app ./tia_app
COPY Q3_Existing_vs_Proposed_Model_Comparison/Saved_Models/proposed_best_model_package.joblib \
  ./Q3_Existing_vs_Proposed_Model_Comparison/Saved_Models/proposed_best_model_package.joblib

EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "2", "--timeout", "120", "tia_app.app:app"]
