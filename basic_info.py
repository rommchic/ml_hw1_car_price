import streamlit as st
import pandas as pd

st.header("Обзор датасета")
st.caption("Предобработанная обучающая выборка, использованная для дальнейшего обучения модели прогнозирования стоимости автомобилей.")

col1, col2, col3 = st.columns(3)

df_train=pd.read_csv("df_train_clean.csv")
col1.metric("Наблюдения", f":primary[{df_train.shape[0]}]", border=True)
col2.metric("Столбцы", f":primary[{df_train.shape[1]}]", border=True)
col3.metric("Пропуски", f":primary[{df_train.isna().sum().sum()}]", border=True)

st.subheader("Пример данных")
st.caption("Обучающая выборка после предварительной обработки данных, до преобразования столбца name, кодирования категориальных и масштабирования числовых признаков. Является итогом раздела 'Базовый EDA и обработка признаков'")
st.dataframe(df_train.head(10))

st.subheader("Статистика по числовым признакам")
st.dataframe(df_train.describe())

st.subheader("Статистика по категориальным признакам")
st.dataframe(df_train.describe(include='object'))