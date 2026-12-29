import pathlib import path
import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.joblib"
    return joblib.load(model_path)


st.title("Titanic Survival Predictor 🚢")

st.write(
    "Enter passenger details to estimate their "
    "chance of survival."
)

pclass = st.selectbox("Ticket Class", [1, 2, 3])

sex = st.radio("Sex", ["Female", "Male"])

age = st.slider("Age", 1, 80, 30)

fare = st.slider("Fare Paid", 0, 500, 30)

if st.button("Predict"):
    try:
        model = load_model()

        row = pd.DataFrame(
            [[pclass, 1 if sex == "Female" else 0, age, fare]],
            columns=FEATURES
        )

        chance = model.predict_proba(row)[0][1]

        st.metric(
            "Estimated Chance of Survival",
            f"{chance:.1%}"
        )

    except FileNotFoundError:
        st.error("Model file is missing. Please add model.joblib.")

    except Exception:
        st.error("Something went wrong. Please check the inputs.")

st.caption(
    "Educational project using a Decision Tree trained "
    "on the historical Titanic dataset. Not real-world advice."
)
