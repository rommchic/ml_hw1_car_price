import streamlit as st
import pandas as pd
import pickle

st.header("Загрузка CSV")

@st.cache_resource
def load_model():
    with open("model.pickle", "rb") as file:
        return pickle.load(file)

pipeline = load_model()
uploaded_file = st.file_uploader("Загрузите CSV", type="csv")

columns = ["name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner", "mileage", "engine", "max_power", "torque", "seats"]

def get_numbers(x):
    x = str(x).replace(",", "")
    text = ""

    for char in x:
        if char.isdigit() or char == ".":
            text += char
        else:
            text += " "

    return text.split()

def preprocess(df): # вся обработка датасета, включая добавление новых фичей, удаление дубликатов, onehot и тп.
    for col in ["mileage", "engine", "max_power"]:
        df[col] = df[col].apply(lambda x: str(x).split()[0] if pd.notna(x) and str(x).strip() != "bhp" else None).astype(float)
    
    kg = df["torque"].apply(lambda x: "kg" in str(x).lower())
    nums = df["torque"].apply(get_numbers)

    df["torque"] = nums.str[0].astype(float)
    df["max_torque_rpm"] = nums.apply(lambda x: x[-1] if len(x) > 1 else None).astype(float)

    df.loc[kg, "torque"] *= 9.80665

    df = df.fillna({
    "year": 2014,
    "km_driven": 70000,
    "mileage": 19.37,
    "engine": 1248,
    "max_power": 81.86,
    "torque": 160,
    "seats": 5,
    "max_torque_rpm": 3000
    })

    df["engine"] = df["engine"].astype(int)
    df["seats"] = df["seats"].astype(int)

    df["name"] = df["name"].apply(lambda x: x.split()[0]) 
    df["name"] = df["name"].apply(lambda x: x if x in ["Maruti", "Hyundai", "Other", "Mahindra", "Tata", "Toyota", "Ford", "Honda"] else "Other")

    cat_cols = ["name", "fuel", "seller_type", "transmission", "owner", "seats"]

    df = pd.get_dummies(df, columns=cat_cols, dtype=int)
    df = df.reindex(columns=pipeline.feature_names_in_, fill_value=0)

    df["car_wear"] = (2020 - df["year"]) * df["km_driven"]
    df["year_squared"] = (2020 - df["year"]) ** 2
    df["power_per_liter"] = df["max_power"] / (df["engine"] / 1000)

    df["is_underused"] = (
    (2020 - df["year"] > 10) &
    (df["km_driven"] < 70000)
    ).astype(int)
    return df

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if not set(columns).issubset(df.columns):
        st.error("В файле отсутствуют необходимые столбцы")
    else:
        df = df[columns].copy()
        df["predicted_price"] = pipeline.predict(preprocess(df.copy()))
        st.dataframe(df)