"""Entraînement : compare 3 modèles, suivi MLflow, sauvegarde du meilleur.

Cible : taux_tues = nombre de tués pour 100 accidents (indicateur de gravité).
Variables : zone (agglomération / hors agglomération), année, nombre d'accidents.

Le jeu ne contient que 8 observations (4 années x 2 zones) : on évalue par
validation « leave-one-out » (8 entraînements, chacun testé sur la ligne exclue).
"""
import json
import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path("data/processed/accidents.csv")
MODEL = Path("models/model.joblib")
METRICS = Path("models/metrics.json")
ZONES = ["Agglomération", "Hors agglomération"]
FEATURES = ["zone", "annee", "accidents"]
TARGET = "taux_tues"


def zone_encoder():
    return OneHotEncoder(categories=[ZONES], drop="first", sparse_output=False)


def construire_modeles(p: dict) -> dict:
    seed = p["seed"]
    return {
        # Référence : ne connaît que la zone (= moyenne par zone)
        "ref_zone": Pipeline([
            ("prep", ColumnTransformer([("zone", zone_encoder(), ["zone"])])),
            ("model", LinearRegression()),
        ]),
        "ridge": Pipeline([
            ("prep", ColumnTransformer([
                ("zone", zone_encoder(), ["zone"]),
                ("num", StandardScaler(), ["annee", "accidents"]),
            ])),
            ("model", Ridge(alpha=p["ridge_alpha"])),
        ]),
        "random_forest": Pipeline([
            ("prep", ColumnTransformer([
                ("zone", zone_encoder(), ["zone"]),
                ("num", "passthrough", ["annee", "accidents"]),
            ])),
            ("model", RandomForestRegressor(
                n_estimators=p["rf_estimators"], random_state=seed)),
        ]),
    }


def main() -> None:
    params = yaml.safe_load(open("params.yaml"))["train"]
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df[TARGET]

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("gravite-accidents-maroc")

    resultats = {}
    for nom, pipe in construire_modeles(params).items():
        with mlflow.start_run(run_name=nom):
            pred = cross_val_predict(pipe, X, y, cv=LeaveOneOut())
            m = {
                "mae": float(mean_absolute_error(y, pred)),
                "rmse": float(np.sqrt(mean_squared_error(y, pred))),
                "r2": float(r2_score(y, pred)),
            }
            mlflow.log_params({"modele": nom, "n_observations": len(df), "validation": "leave-one-out", **params})
            mlflow.log_metrics({f"loo_{k}": v for k, v in m.items()})
            resultats[nom] = m
            print(f"{nom:14s} MAE={m['mae']:.3f}  RMSE={m['rmse']:.3f}  R2={m['r2']:.3f}")

    meilleur = min(resultats, key=lambda n: resultats[n]["mae"])
    final = construire_modeles(params)[meilleur].fit(X, y)

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL)
    METRICS.write_text(json.dumps(
        {"cible": TARGET, "validation": "leave-one-out", "n_observations": len(df),
         "meilleur_modele": meilleur, "modeles": resultats}, indent=2, ensure_ascii=False))

    with mlflow.start_run(run_name=f"final_{meilleur}"):
        mlflow.log_params({"modele": meilleur, "entrainement": "toutes les lignes"})
        mlflow.log_metrics({f"loo_{k}": v for k, v in resultats[meilleur].items()})
        mlflow.log_artifact(str(MODEL))
        mlflow.log_artifact(str(METRICS))
    print(f"Meilleur modèle (MAE la plus basse) : {meilleur} -> {MODEL}")


if __name__ == "__main__":
    main()
