import streamlit as st
import pandas as pd
import pickle

st.header("Коэффициенты модели")

with open("model.pickle", "rb") as file:
    pipeline = pickle.load(file)

weights = pd.DataFrame({
    "feature": pipeline.feature_names_in_,
    "weight": pipeline[-1].coef_
})

st.bar_chart(weights, x="feature", y="weight", horizontal=True)
st.dataframe(weights)