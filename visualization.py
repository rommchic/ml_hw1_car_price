import streamlit as st
import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

st.header("Визуализация данных")
st.caption("Является итогом раздела 'Визуализации признаков и их анализ'")

st.subheader("Матрица корреляций")
df_train=pd.read_csv("df_train_clean.csv")
corr_matrix = df_train.corr(numeric_only=True)
fig = Figure(figsize=(12, 8))
ax = fig.subplots()
sns.heatmap(corr_matrix, annot=True, cmap="Blues", fmt=".2f", ax=ax)
ax.set_title("Матрица корреляций")
st.pyplot(fig)

st.subheader("Взаимосвязь стоимости и мощности автомобиля")
g = sns.pairplot(df_train[["selling_price", "max_power"]])
st.pyplot(g.figure)

st.subheader("Распределение стоимости автомобилей по типу коробки передач")
fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=df_train, x="transmission", y="selling_price", showfliers=False, ax=ax)
ax.set_ylabel("Цена")
ax.set_xlabel("Коробка передач")
st.pyplot(fig)

st.subheader("Медианная стоимость автомобилей")
st.dataframe(df_train.groupby("transmission")["selling_price"].median(), width="stretch")