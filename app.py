import streamlit as st
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt

pages = {
    "Исследование данных": [
        st.Page("pages/basic_info.py", title="Обзор датасета", 
                icon=":material/database:", default=True),
        st.Page("pages/visualization.py", title="Визуализация данных", 
                icon=":material/monitoring:"),
    ],
    "Анализ модели": [
        st.Page("pages/model_weights.py", title="Коэффициенты модели", 
                icon=":material/bar_chart:"),
    ],
    "Прогнозирование стоимости": [
    st.Page("pages/manual_prediction.py", title="Ручной ввод данных",
            icon=":material/edit_note:"),
    st.Page("pages/csv_prediction.py", title="Загрузка CSV",
            icon=":material/upload_file:"),
    ],
}

st.badge("HSE AI | Machine learing", icon=":material/school:", color="primary")

st.title("🚘 Car Price Prediction")
st.caption("Сервис прогнозирования стоимости автомобилей")
st.divider()

pg = st.navigation(pages)
pg.run()