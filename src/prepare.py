"""Nettoyage : 4 fichiers annuels (data/raw) -> un seul fichier long (data/processed/accidents.csv).

Chaque fichier source a la même forme : 5 indicateurs (lignes) x 2 zones + Total (colonnes).
Le script vérifie cette structure et la cohérence des totaux avant de regrouper.
"""
import re
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed/accidents.csv")

INDICATEURS = {
    "Total Accidents": "accidents",
    "Tués": "tues",
    "Blessés Graves": "blesses_graves",
    "Blessés légers": "blesses_legers",
    "Total Victimes": "victimes",
}
ZONES = ["Agglomération", "Hors agglomération"]


def lire_annee(chemin: Path) -> pd.DataFrame:
    brut = pd.read_excel(chemin, header=None, sheet_name=0).dropna(how="all")
    entete = [str(c).strip() for c in brut.iloc[0]]

    m = re.search(r"(\d{4})", entete[0])
    if not m:
        raise ValueError(f"{chemin.name} : année introuvable dans « {entete[0]} »")
    annee = int(m.group(1))
    if entete[1:] != ZONES + ["Total"]:
        raise ValueError(f"{chemin.name} : colonnes inattendues {entete[1:]}")

    corps = brut.iloc[1:].copy()
    corps.columns = ["indicateur"] + ZONES + ["Total"]
    corps["indicateur"] = corps["indicateur"].astype(str).str.strip()
    if set(corps["indicateur"]) != set(INDICATEURS):
        raise ValueError(f"{chemin.name} : indicateurs inattendus {sorted(corps['indicateur'])}")
    corps = corps.set_index("indicateur")[ZONES + ["Total"]].astype(int)

    # Contrôles de cohérence
    if not (corps[ZONES].sum(axis=1) == corps["Total"]).all():
        raise ValueError(f"{chemin.name} : Agglomération + Hors agglomération != Total")
    for z in ZONES + ["Total"]:
        s = corps.loc["Tués", z] + corps.loc["Blessés Graves", z] + corps.loc["Blessés légers", z]
        if s != corps.loc["Total Victimes", z]:
            raise ValueError(f"{chemin.name} ({z}) : tués + graves + légers != total victimes")

    long = corps[ZONES].rename(index=INDICATEURS).T.rename_axis("zone").reset_index()
    long.insert(0, "annee", annee)
    return long


def main() -> None:
    fichiers = sorted(RAW.glob("statistiqes_accidents_*.xlsx"))
    if not fichiers:
        raise SystemExit("Aucun fichier dans data/raw/")
    df = pd.concat([lire_annee(f) for f in fichiers], ignore_index=True)
    df = df.sort_values(["annee", "zone"]).reset_index(drop=True)

    # Indicateurs de gravité (pour 100 accidents)
    df["taux_tues"] = (df["tues"] / df["accidents"] * 100).round(4)
    df["taux_graves"] = (df["blesses_graves"] / df["accidents"] * 100).round(4)
    df["victimes_par_accident"] = (df["victimes"] / df["accidents"]).round(4)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"{len(df)} lignes ({df['annee'].nunique()} années x {df['zone'].nunique()} zones) -> {OUT}")


if __name__ == "__main__":
    main()
