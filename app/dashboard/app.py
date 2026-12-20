"""Tableau de bord Streamlit : évolution, gravité, modèles, prédiction."""
import json
import os

import pandas as pd
import requests
import streamlit as st

DATA_PATH = os.getenv("DATA_PATH", "data/processed/accidents.csv")
METRICS_PATH = os.getenv("METRICS_PATH", "models/metrics.json")
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Accidents de la route au Maroc", layout="wide")
st.title("Accidents de la route au Maroc, 2021-2024")
st.caption("Source : data.gov.ma, statistiques des accidents de la circulation routière. "
           "Données agrégées : 2 zones (agglomération / hors agglomération) par année.")


@st.cache_data
def charger() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


df = charger()
tot = df.groupby("annee", as_index=False)[["accidents", "tues", "blesses_graves", "blesses_legers", "victimes"]].sum()
tot["taux_tues"] = tot["tues"] / tot["accidents"] * 100


def par_zone(colonne: str) -> pd.DataFrame:
    """Tableau année x zone, avec l'année en texte (évite l'affichage « 2,021 »)."""
    return (df.assign(annee=df["annee"].astype(str))
              .pivot(index="annee", columns="zone", values=colonne))


onglets = st.tabs(["Évolution", "Gravité", "Modèles", "Prédiction"])

with onglets[0]:
    a, b = tot.iloc[-1], tot.iloc[-2]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Accidents {int(a.annee)}", f"{int(a.accidents):,}".replace(",", " "),
              f"{(a.accidents / b.accidents - 1) * 100:+.1f} % vs {int(b.annee)}",
              delta_color="inverse")
    c2.metric(f"Tués {int(a.annee)}", f"{int(a.tues):,}".replace(",", " "),
              f"{(a.tues / b.tues - 1) * 100:+.1f} %",
              delta_color="inverse")
    c3.metric(f"Tués pour 100 accidents {int(a.annee)}", f"{a.taux_tues:.2f}",
              f"{a.taux_tues - b.taux_tues:+.2f}",
              delta_color="inverse")
    g1, g2 = st.columns(2)
    g1.subheader("Accidents par année")
    g1.bar_chart(par_zone("accidents"))
    g2.subheader("Tués par année")
    g2.bar_chart(par_zone("tues"))
    st.subheader("Victimes par année (tués, blessés graves, blessés légers)")
    victimes = (tot.assign(annee=tot["annee"].astype(str)).set_index("annee")
                [["tues", "blesses_graves", "blesses_legers"]]
                .rename(columns={"tues": "Tués", "blesses_graves": "Blessés graves",
                                 "blesses_legers": "Blessés légers"}))
    st.bar_chart(victimes)

with onglets[1]:
    st.subheader("Tués pour 100 accidents")
    st.line_chart(par_zone("taux_tues"))
    moy = df.groupby("zone")["taux_tues"].mean()
    ratio = moy["Hors agglomération"] / moy["Agglomération"]
    st.info(f"Un accident hors agglomération est en moyenne **{ratio:.1f} fois plus mortel** "
            "qu'un accident en agglomération, alors qu'il est environ 4 fois moins fréquent.")
    st.subheader("Blessés graves pour 100 accidents")
    st.line_chart(par_zone("taux_graves"))
    with st.expander("Données nettoyées"):
        st.dataframe(df, width="stretch")

with onglets[2]:
    try:
        m = json.load(open(METRICS_PATH))
        st.write(f"Cible : **{m['cible']}** (tués pour 100 accidents). "
                 f"Validation **{m['validation']}** sur {m['n_observations']} observations.")
        t = pd.DataFrame(m["modeles"]).T.rename_axis("modèle").round(3)
        st.dataframe(t, width="stretch")
        st.success(f"Modèle retenu : **{m['meilleur_modele']}** (MAE la plus basse).")
        st.warning("Avec 8 observations, la zone explique presque toute la variance : "
                   "les modèles plus complexes n'apportent rien de mesurable.")
    except FileNotFoundError:
        st.error("metrics.json introuvable : lancer `dvc repro`.")

with onglets[3]:
    st.subheader("Estimer la gravité")
    c1, c2, c3 = st.columns(3)
    zone = c1.selectbox("Zone", ["Agglomération", "Hors agglomération"])
    annee = c2.number_input("Année", 2021, 2035, 2025)
    accidents = c3.number_input("Nombre d'accidents attendu", 1000, 400000, 30000, step=1000)
    if st.button("Prédire"):
        try:
            r = requests.post(f"{API_URL}/predict",
                              json={"zone": zone, "annee": int(annee), "accidents": int(accidents)},
                              timeout=10)
            r.raise_for_status()
            res = r.json()
            k1, k2 = st.columns(2)
            k1.metric("Tués pour 100 accidents", res["taux_tues_pour_100_accidents"])
            k2.metric("Tués estimés", f"{res['tues_estimes']:,}".replace(",", " "))
        except requests.RequestException as e:
            st.error(f"API indisponible : {e}")
