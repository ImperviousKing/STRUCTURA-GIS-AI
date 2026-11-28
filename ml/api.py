import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from catboost import CatBoostRegressor
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


MODEL_DIR = Path(__file__).resolve().parent / "models"
FEATURE_COLUMNS = (
    "location",
    "soil",
    "length",
    "width",
    "stories",
    "area",
    "story_height",
    "shape",
    "load_case",
)

app = FastAPI()


class PredictionRequest(BaseModel):
    location: Literal["Talay", "Cantil-e"]
    soil: Literal["clay", "loam", "sand"]
    length: float = Field(ge=8, le=25.5, description="Building length in metres")
    width: float = Field(ge=8, le=25.5, description="Building width in metres")
    stories: int = Field(ge=2, le=6)
    story_height: float = Field(ge=2.5, le=5.5, description="Story height in metres")
    shape: Literal["square", "rectangle", "circular", "L", "T", "U"]
    load_case: Literal["horizontal", "vertical", "combined"]


@lru_cache(maxsize=1)
def load_selected_model():
    report_path = MODEL_DIR / "training_report.json"
    if not report_path.is_file():
        raise HTTPException(503, "Model training report is unavailable.")
    report = json.loads(report_path.read_text())
    selected_model = report.get("selected_model")

    if selected_model == "catboost":
        model_path = MODEL_DIR / "catboost.cbm"
        if not model_path.is_file():
            raise HTTPException(503, "Selected CatBoost model is unavailable.")
        model = CatBoostRegressor()
        model.load_model(str(model_path))
    elif selected_model == "random_forest":
        model_path = MODEL_DIR / "random_forest.joblib"
        if not model_path.is_file():
            raise HTTPException(503, "Selected Random Forest model is unavailable.")
        model = joblib.load(model_path)
    else:
        raise HTTPException(503, "Training report does not select a supported model.")

    return selected_model, model, report


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    selected_model, model, report = load_selected_model()
    features = {
        "location": request.location,
        "soil": request.soil,
        "length": request.length,
        "width": request.width,
        "stories": request.stories,
        "area": request.length * request.width,
        "story_height": request.story_height,
        "shape": request.shape,
        "load_case": request.load_case,
    }

    if selected_model == "catboost":
        raw_prediction = model.predict([[features[column] for column in FEATURE_COLUMNS]])[0]
    else:
        raw_prediction = model.predict(pd.DataFrame([features], columns=FEATURE_COLUMNS))[0]
    prediction = max(0.0, float(raw_prediction))

    return {
        "prediction": prediction,
        "target": "residual_drift_pct",
        "units": report["units"],
        "direction": report["score_direction"],
        "model": selected_model,
        "inputs": features,
        "note": (
            "Prediction of the reduced-order simulator's settled residual horizontal drift; "
            "not a real-world safety or remaining-capacity assessment."
        ),
    }
