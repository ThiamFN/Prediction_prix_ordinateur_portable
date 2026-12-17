
import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Chargement du modèle
bundle = joblib.load("laptop_price_model.joblib")

model = bundle["model"]
features = bundle["features"]
categorical = bundle["categorical"]
numeric = bundle["numeric"]
categories = bundle["categories"]
defaults = bundle["defaults"]

# Configuration
st.set_page_config(
    page_title="Laptop Price Prediction",
    page_icon="💻",
    layout="centered"
)

st.title("💻 Laptop Price Prediction")
st.write("Estimez le prix d'un ordinateur portable.")

# Formulaire
with st.form("prediction_form"):

    valeurs = {}

    st.subheader("Caractéristiques de l'ordinateur")

    for col in features:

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

    submitted = st.form_submit_button(
        "Prédire le prix"
    )

# Prédiction
if submitted:

    X = pd.DataFrame([valeurs], columns=features)

    prediction = model.predict(X)[0]

    # Si la cible a été transformée avec log1p
    prix = np.expm1(prediction)

    st.success(
        f"Prix estimé : {prix:,.0f} FCFA"
    )
