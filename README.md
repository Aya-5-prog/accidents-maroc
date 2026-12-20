# Gravité des accidents de la route au Maroc : plateforme d'aide à la décision

Données : NARSA, « Statistiques des accidents de la circulation routière » 2021-2024 (data.gov.ma).
Chaque fichier = 5 indicateurs x 2 zones (agglomération / hors agglomération). Total : **8 observations**.

**Problématique** : peut-on estimer la gravité des accidents (tués pour 100 accidents) selon la zone
et l'évolution du nombre d'accidents, pour cibler la prévention routière ?

## Lancer le projet

```bash
# 1. Environnement Python
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt

# 2. Versionnage (DVC)
git init && dvc init
dvc add data/raw
git add . && git commit -m "init"

# 3. Pipeline : nettoyage + entraînement (écrit data/processed/ et models/)
dvc repro            # ou : python src/prepare.py && python src/train.py

# 4. Plateforme : 3 conteneurs
docker compose up --build
```

| Service | Adresse |
|---|---|
| Dashboard Streamlit | http://localhost:8501 |
| API FastAPI (docs) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |

Pour envoyer les expériences au conteneur MLflow : `MLFLOW_TRACKING_URI=http://localhost:5000 python src/train.py`
(sous Windows PowerShell : `$env:MLFLOW_TRACKING_URI="http://localhost:5000"; python src/train.py`).
Sans cette variable, le suivi est enregistré dans `mlflow.db` (visible avec `mlflow ui`).

Les dossiers `data/processed/` et `models/` sont montés en lecture seule dans l'API et le dashboard :
il faut donc lancer l'étape 3 avant `docker compose up`.

## Structure

```
data/raw/         4 fichiers xlsx originaux          (suivi DVC)
data/processed/   accidents.csv (8 lignes)            (sortie DVC)
src/prepare.py    nettoyage, contrôles, regroupement
src/train.py      3 modèles, validation leave-one-out, MLflow
models/           model.joblib, metrics.json          (sortie DVC)
app/api/          FastAPI + Dockerfile
app/dashboard/    Streamlit + Dockerfile
mlflow/           Dockerfile du serveur MLflow
```

## Résultats (validation leave-one-out, cible = tués pour 100 accidents)

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| ref_zone (moyenne par zone) | 0,27 | 0,38 | 0,986 |
| random_forest | 0,38 | 0,44 | 0,982 |
| ridge | 0,82 | 0,84 | 0,934 |

## Limites à dire à l'oral

- 8 observations seulement : les modèles sont évalués par leave-one-out, pas par un jeu de test classique.
- Le modèle retenu est la référence « zone seule » : la zone explique presque toute la gravité
  (≈ 1,7 tué pour 100 accidents en agglomération contre ≈ 8,2 hors agglomération). Les modèles plus
  complexes n'apportent rien de mesurable. La forêt aléatoire ne sait de plus pas extrapoler hors de 2021-2024.
- Les données n'ont ni région, ni cause, ni date précise : la prédiction « par région et par cause » est impossible.
- Le R² est élevé surtout à cause de l'écart entre les deux zones ; la MAE (en points de taux) est plus parlante.

## Plan de l'oral (15 min + 5 min de questions)

1. Contexte et problématique (2 min)
2. Données : 4 fichiers, structure, nettoyage, contrôles, limites (3 min)
3. Modèle : cible, 3 modèles, MLflow, validation, résultat honnête (4 min)
4. Démo : `docker compose up`, dashboard, formulaire de prédiction, API /docs, MLflow (4 min)
5. Conclusion : messages clés (hors agglomération 4 à 5 fois plus mortel), limites, pistes (2 min)
