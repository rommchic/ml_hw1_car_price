import streamlit as st
import pandas as pd
import pickle

st.header("Впишите данные")

@st.cache_resource
def load_model():
    with open("model.pickle", "rb") as file:
        return pickle.load(file)
pipeline = load_model()

col1, col2 = st.columns(2)

with col1:
    name = st.text_input("Марка и модель", "Mahindra Xylo E4 BS IV")
    year = st.number_input("Год выпуска", 1980, 2020, 2010)
    km_driven = st.number_input("Пробег, км", min_value=0, value=168000)
    fuel = st.selectbox("Топливо", ["Petrol", "Diesel", "CNG", "LPG"], index=1)
    seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
    transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])

with col2:
    owner = st.selectbox("Владелец", [
        "First Owner", "Second Owner", "Third Owner",
        "Fourth & Above Owner", "Test Drive Car"
    ])
    mileage = st.number_input("Экономичность, км/л", value=14.0)
    engine = st.number_input("Объём двигателя, сс", value=2498)
    max_power = st.number_input("Мощность, л.с. (bhp)", value=112.0)
    torque = st.text_input("Крутящий момент и обороты", "260 Nm at 1800-2200 rpm")
    seats = st.selectbox("Количество мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=4)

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

if st.button("Предсказать стоимость"):

    df = pd.DataFrame([{
        "name": name,
        "year": year,
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "torque": torque,
        "seats": seats
    }])

    prediction = pipeline.predict(preprocess(df.copy()))

    st.markdown("Предсказанная стоимость")
    st.markdown(f"## :primary[{prediction[0]:,.2f}]")