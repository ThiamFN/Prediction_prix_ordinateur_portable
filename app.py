"""
Application Streamlit — Prédiction du prix d'un ordinateur portable

Lancement en local :  streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------
# Configuration de la page
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Prédire le prix d'un ordinateur portable",
    page_icon="💻",
    layout="centered",
)

DESCRIPTION = (
    "Ce modèle de machine learning (Gradient Boosting) prédit le prix d'un ordinateur "
    "portable à partir de ses caractéristiques."
)


# ----------------------------------------------------------------------
# Chargement du modèle (mis en cache : chargé une seule fois)
# ----------------------------------------------------------------------
@st.cache_resource
def load_model():
    # le pipeline contient déjà l'encodage et la normalisation
    return joblib.load(Path(__file__).parent / "Gb_best_model.joblib")


model = load_model()
preprocess = model.regressor_.named_steps["preprocess"]
COLONNES = list(preprocess.feature_names_in_)

# valeurs possibles de chaque variable catégorielle, lues dans le modèle
CHOIX = {
    col: [str(v) for v in valeurs]
    for col, valeurs in zip(preprocess.transformers_[1][2],
                            preprocess.named_transformers_["cat"].categories_)
}


# ----------------------------------------------------------------------
# Fonction de prédiction simple
# ----------------------------------------------------------------------
def Pred_func(Company, TypeName, Ram, Weight, Touchscreen, IPS, Width_res, Height_res,
              PPI, SSD, Cpu_Freq, Cpu_Name, GPU_name, OS):
    x_new = pd.DataFrame([{
        "Company": Company, "TypeName": TypeName, "Ram": Ram, "Weight": Weight,
        "Touchscreen": Touchscreen, "IPS": IPS, "Width_res": Width_res,
        "Height_res": Height_res, "PPI": PPI, "SSD": SSD, "Cpu_Freq": Cpu_Freq,
        "Cpu_Name": Cpu_Name, "GPU_name": GPU_name, "OS": OS,
    }])
    y_pred = model.predict(x_new[COLONNES])
    return round(float(y_pred[0]), 2)


# ----------------------------------------------------------------------
# Fonction de prédiction multiple
# ----------------------------------------------------------------------
def Pred_func_csv(file):
    # séparateur détecté automatiquement (virgule ou point-virgule)
    df = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
    manquantes = [c for c in COLONNES if c not in df.columns]
    if manquantes:
        raise ValueError("colonnes manquantes : " + ", ".join(manquantes))

    x = df[COLONNES].copy()
    for col in COLONNES:
        if col in CHOIX:
            # valeur absente ou inconnue du modèle
            x[col] = x[col].where(x[col].isin(CHOIX[col]))
        else:
            x[col] = pd.to_numeric(x[col].astype(str).str.replace(",", "."), errors="coerce")

    valides = x.notna().all(axis=1) & (x.select_dtypes("number") >= 0).all(axis=1)
    df["Prix_predit"] = float("nan")
    if valides.any():
        df.loc[valides, "Prix_predit"] = model.predict(x[valides]).round(2)
    return df


# ----------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------
st.title("💻 Prédiction du prix d'un ordinateur portable")

onglet1, onglet2 = st.tabs(["Prédiction simple", "Prédiction multiple"])

# ----------------------------- Onglet 1 -------------------------------
with onglet1:
    st.subheader("Prédire le prix d'un seul ordinateur")
    st.write(DESCRIPTION)

    with st.form("formulaire_simple"):
        col1, col2 = st.columns(2)
        with col1:
            Company = st.selectbox("Marque", CHOIX["Company"], index=None, placeholder="Choisir…")
            TypeName = st.radio("Type", CHOIX["TypeName"], index=None)
            Cpu_Name = st.radio("Processeur", CHOIX["Cpu_Name"], index=None)
            GPU_name = st.radio("Carte graphique", CHOIX["GPU_name"], index=None)
            OS = st.radio("Système d'exploitation", CHOIX["OS"], index=None)
        with col2:
            Ram = st.selectbox("RAM (Go)", [2, 4, 6, 8, 12, 16, 24, 32, 64], index=3)
            SSD = st.selectbox("SSD (Go)", [0, 8, 16, 32, 64, 128, 180, 240, 256, 512, 1000], index=8)
            Cpu_Freq = st.number_input("Fréquence du processeur (GHz)", 0.9, 3.6, 2.5, 0.1)
            Weight = st.number_input("Poids (kg)", 0.6, 5.0, 2.0, 0.1)
            resolution = st.selectbox(
                "Résolution",
                ["1366x768", "1440x900", "1600x900", "1920x1080", "1920x1200", "2160x1440",
                 "2256x1504", "2304x1440", "2400x1600", "2560x1440", "2560x1600",
                 "2736x1824", "2880x1800", "3200x1800", "3840x2160"],
                index=3,
            )
            PPI = st.number_input("PPI (pixels par pouce)", 90.0, 355.0, 141.2, 1.0)
            Touchscreen = int(st.checkbox("Écran tactile"))
            IPS = int(st.checkbox("Dalle IPS"))

        soumettre = st.form_submit_button("Prédire", type="primary")

    if soumettre:
        if None in (Company, TypeName, Cpu_Name, GPU_name, OS):
            st.error("Veuillez sélectionner une valeur pour chaque variable catégorielle.")
        else:
            Width_res, Height_res = map(int, resolution.split("x"))
            resultat = Pred_func(Company, TypeName, Ram, Weight, Touchscreen, IPS,
                                 Width_res, Height_res, PPI, SSD, Cpu_Freq,
                                 Cpu_Name, GPU_name, OS)
            st.success(f"**Prix prédit :** {resultat:,.2f}".replace(",", " "))

# ----------------------------- Onglet 2 -------------------------------
with onglet2:
    st.subheader("Prédire le prix de plusieurs ordinateurs")
    st.write(DESCRIPTION)
    st.caption("Le fichier CSV doit contenir les colonnes : " + ", ".join(COLONNES) + ".")

    fichier = st.file_uploader("Importer un fichier CSV", type=["csv"])

    if fichier is not None:
        try:
            with st.spinner("Prédictions en cours…"):
                df_resultat = Pred_func_csv(fichier)

            nombre = int(df_resultat["Prix_predit"].notna().sum())
            st.success(f"{nombre} prédiction(s) sur {len(df_resultat)} ligne(s).")
            if nombre < len(df_resultat):
                st.warning("Les lignes sans prix contiennent une valeur manquante ou inconnue.")
            st.dataframe(df_resultat, width="stretch")

            st.download_button(
                label="⬇️ Télécharger les résultats",
                data=df_resultat.to_csv(index=False).encode("utf-8-sig"),
                file_name="predictions.csv",
                mime="text/csv",
                type="primary",
            )
        except Exception as e:
            st.error(f"Erreur lors du traitement du fichier : {e}")




       

