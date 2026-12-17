
import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ----------------------------------------------------------------------
# Configuration de la page
# ----------------------------------------------------------------------

st.set_page_config(
    page_title="Prediction Prix Ordinateurs",
    page_icon="💻",
    layout="centered"
)

# ----------------------------------------------------------------------
# Chargement du modèle
# ----------------------------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("laptop_price_model.joblib")

bundle = load_model()

model = bundle["model"]
features = bundle["features"]
categorical = bundle["categorical"]
numeric = bundle["numeric"]
categories = bundle["categories"]
defaults = bundle["defaults"]


# ----------------------------------------------------------------------
# Description de l'application
# ----------------------------------------------------------------------

DESCRIPTION_SIMPLE = """
Ce modèle de Machine Learning permet de prédire le prix
d'un ordinateur portable à partir de ses caractéristiques,
notamment la marque, le type d'ordinateur, la mémoire RAM,
le processeur, la carte graphique, le stockage et les
caractéristiques de l'écran.
"""

DESCRIPTION_MULTIPLE = """
Ce modèle de Machine Learning permet de prédire le prix
de plusieurs ordinateurs portables à partir de leurs caractéristiques.
"""


# ----------------------------------------------------------------------
# Fonction de prédiction simple
# ----------------------------------------------------------------------

def Pred_func(valeurs):

    X = pd.DataFrame([valeurs], columns=features)

    prediction = model.predict(X)[0]

    return round(float(prediction), 2)


# ----------------------------------------------------------------------
# Fonction de prédiction multiple
# ----------------------------------------------------------------------

def Pred_func_csv(file):

    df = pd.read_csv(file)

    # Vérifier les colonnes nécessaires
    colonnes_manquantes = [
        col for col in features if col not in df.columns
    ]

    if colonnes_manquantes:
        raise ValueError(
            f"Colonnes manquantes : {colonnes_manquantes}"
        )

    # Sélectionner les variables dans le bon ordre
    X = df[features].copy()

    # Vérifier les valeurs manquantes
    if X.isnull().any().any():
        raise ValueError(
            "Le fichier contient des valeurs manquantes."
        )

    # Convertir les variables numériques
    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="raise")

    # Vérifier les catégories
    for col in categorical:

        X[col] = X[col].astype(str)

        valeurs_invalides = (
            set(X[col].unique()) - set(categories[col])
        )

        if valeurs_invalides:
            raise ValueError(
                f"Valeurs non reconnues dans {col} : "
                f"{valeurs_invalides}"
            )

    # Effectuer les prédictions
    predictions = model.predict(X)

    # Ajouter les résultats au DataFrame
    df["Prix prédit"] = np.round(predictions, 2)

    return df


# ----------------------------------------------------------------------
# Interface principale
# ----------------------------------------------------------------------

st.title("💻 Laptop Price Prediction")

st.write(
    "Bienvenue sur notre application de prédiction "
    "du prix des ordinateurs portables."
)

onglet1, onglet2 = st.tabs([
    "🔍 Simple Prediction",
    "📂 Prédiction multiple"
])


# ======================================================================
# ONGLET 1 : PRÉDICTION SIMPLE
# ======================================================================

with onglet1:

    st.subheader(
        "Prédire le prix d'un ordinateur portable à partir de ses caractéristiques"
    )

    st.write(DESCRIPTION_SIMPLE)

    st.divider()

    with st.form("formulaire_simple"):

        st.markdown("### Caractéristiques de l'ordinateur")

        valeurs = {}

        col1, col2 = st.columns(2)

        for i, col in enumerate(features):

            container = col1 if i % 2 == 0 else col2

            with container:

                if col in categorical:

                    valeurs[col] = st.selectbox(
                        col,
                        options=categories[col]
                    )

                elif col in numeric:

                    valeurs[col] = st.number_input(
                        col,
                        value=float(defaults[col])
                    )

        soumettre = st.form_submit_button(
            "Prédire le prix",
            type="primary",
            use_container_width=True
        )

    if soumettre:

        try:

            prix = Pred_func(valeurs)

            st.success("Prédiction effectuée avec succès !")

            st.metric(
                label="Prix estimé de l'ordinateur",
                value=f"{prix:,.2f}"
            )

        except Exception as e:

            st.error(f"Erreur lors de la prédiction : {e}")


# ======================================================================
# ONGLET 2 : PRÉDICTION MULTIPLE
# ======================================================================

with onglet2:

    st.subheader(
        "Prédire le prix de plusieurs ordinateurs portables à partir d'un fichier CSV"
    )

    st.write(DESCRIPTION_MULTIPLE)

    st.divider()

    st.caption(
        "Le fichier CSV doit contenir toutes les variables "
        "explicatives utilisées lors de l'entraînement du modèle."
    )

    st.markdown("### Colonnes attendues")

    st.code(", ".join(features))

    fichier = st.file_uploader(
        "Importer un fichier CSV",
        type=["csv"]
    )

    if fichier is not None:

        try:

            df = pd.read_csv(fichier)

            st.markdown("### Aperçu des données importées")

            st.dataframe(
                df.head(),
                use_container_width=True
            )

            if st.button(
                "Lancer les prédictions",
                type="primary"
            ):

                with st.spinner("Prédictions en cours..."):

                    df_resultat = Pred_func_csv(fichier)

                st.success(
                    f"{len(df_resultat)} prédiction(s) effectuée(s)."
                )

                st.markdown("### Résultats des prédictions")

                st.dataframe(
                    df_resultat,
                    use_container_width=True
                )

                csv = df_resultat.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="⬇️ Télécharger les résultats",
                    data=csv,
                    file_name="predictions_laptop.csv",
                    mime="text/csv",
                    type="primary"
                )

        except Exception as e:

            st.error(
                f"Erreur lors du traitement du fichier : {e}"
            )


# ----------------------------------------------------------------------
# Pied de page
# ----------------------------------------------------------------------

st.divider()

st.caption(
    "Application de prédiction des prix des ordinateurs portables "
    "basée sur le Machine Learning."
)
