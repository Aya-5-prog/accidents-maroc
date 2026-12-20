"""API FastAPI : prédit le taux de tués pour 100 accidents."""
import json
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
METRICS_PATH = Path(os.getenv("METRICS_PATH", "models/metrics.json"))

app = FastAPI(title="Gravité des accidents de la route au Maroc", version="1.0")
_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, f"Modèle introuvable : {MODEL_PATH} (lancer `dvc repro`)")
        _model = joblib.load(MODEL_PATH)
    return _model


class Entree(BaseModel):
    zone: Literal["Agglomération", "Hors agglomération"]
    annee: int = Field(ge=2015, le=2040)
    accidents: int = Field(gt=0, description="Nombre total d'accidents attendu dans la zone")


class Sortie(BaseModel):
    taux_tues_pour_100_accidents: float
    tues_estimes: int


@app.get("/health")
def health():
    return {"status": "ok", "modele_charge": MODEL_PATH.exists()}


@app.get("/metrics")
def metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(404, "metrics.json introuvable")
    return json.loads(METRICS_PATH.read_text())


@app.post("/predict", response_model=Sortie)
def predict(e: Entree):
    X = pd.DataFrame([e.model_dump()])[["zone", "annee", "accidents"]]
    taux = max(0.0, float(get_model().predict(X)[0]))
    return Sortie(
        taux_tues_pour_100_accidents=round(taux, 3),
        tues_estimes=round(taux * e.accidents / 100),
    )
