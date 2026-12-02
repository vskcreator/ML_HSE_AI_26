import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title='Цены на авто', layout='wide')


@st.cache_resource
def load_model():
    with open(BASE / 'model.pickle', 'rb') as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(BASE / 'cars_train_clean.csv')


art = load_model()
df = load_data()
real_features = art['real_features']
cat_features = art['cat_features']


def prepare(data):
    data = data.copy()
    for col in ['mileage', 'engine', 'max_power']:
        if data[col].dtype == object:
            data[col] = pd.to_numeric(data[col].astype(str).str.extract(r'([\d.]+)')[0], errors='coerce')
    for col in real_features + ['seats']:
        data[col] = pd.to_numeric(data[col], errors='coerce').fillna(art['medians'][col])
    data['seats'] = data['seats'].astype(int)
    real = pd.DataFrame(art['scaler'].transform(data[real_features]), columns=real_features, index=data.index)
    cat = pd.DataFrame(art['ohe'].transform(data[cat_features]),
                       columns=art['ohe'].get_feature_names_out(), index=data.index)
    return pd.concat([real, cat], axis=1)


def predict(data):
    return art['model'].predict(prepare(data))


st.title('Предсказание цены автомобиля')

tab_eda, tab_pred, tab_weights = st.tabs(['EDA', 'Предсказание', 'Веса модели'])

with tab_eda:
    st.subheader('Данные (train после очистки)')
    st.dataframe(df.head(20))

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        sns.histplot(df['selling_price'], bins=50, ax=ax)
        ax.set_title('Распределение цены')
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots()
        sns.heatmap(df.select_dtypes('number').corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
        ax.set_title('Корреляции')
        st.pyplot(fig)

    num_col = st.selectbox('Признак для графика с ценой', ['max_power', 'year', 'engine', 'km_driven', 'mileage'])
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=df, x=num_col, y='selling_price', alpha=0.4, ax=ax)
    st.pyplot(fig)

    cat_col = st.selectbox('Категориальный признак', ['fuel', 'transmission', 'owner', 'seller_type'])
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x=cat_col, y='selling_price', ax=ax)
    ax.set_yscale('log')
    ax.tick_params(axis='x', rotation=20)
    st.pyplot(fig)

with tab_pred:
    mode = st.radio('Как ввести данные', ['Вручную', 'CSV-файл'], horizontal=True)

    if mode == 'Вручную':
        with st.form('car'):
            c1, c2, c3 = st.columns(3)
            year = c1.number_input('Год выпуска', 1980, 2025, 2015)
            km_driven = c1.number_input('Пробег, км', 0, 3_000_000, 60_000, step=1000)
            mileage = c1.number_input('Расход (kmpl)', 0.0, 50.0, 19.0)
            engine = c2.number_input('Объём двигателя, CC', 500, 7000, 1250)
            max_power = c2.number_input('Мощность, bhp', 20.0, 600.0, 85.0)
            seats = c2.selectbox('Мест', sorted(df['seats'].unique()), index=sorted(df['seats'].unique()).index(5))
            fuel = c3.selectbox('Топливо', sorted(df['fuel'].unique()))
            seller_type = c3.selectbox('Продавец', sorted(df['seller_type'].unique()))
            transmission = c3.selectbox('Коробка', sorted(df['transmission'].unique()))
            owner = c3.selectbox('Владелец', sorted(df['owner'].unique()))
            submitted = st.form_submit_button('Посчитать')

        if submitted:
            row = pd.DataFrame([dict(year=year, km_driven=km_driven, mileage=mileage, engine=engine,
                                     max_power=max_power, seats=seats, fuel=fuel, seller_type=seller_type,
                                     transmission=transmission, owner=owner)])
            price = predict(row)[0]
            st.metric('Примерная цена', f'{max(price, 0):,.0f}'.replace(',', ' '))
    else:
        st.write('Нужны столбцы: ' + ', '.join(real_features + [c for c in cat_features if c not in real_features]))
        file = st.file_uploader('CSV-файл', type='csv')
        if file is not None:
            data = pd.read_csv(file)
            missing = [c for c in real_features + cat_features if c not in data.columns]
            if missing:
                st.error('Не хватает столбцов: ' + ', '.join(missing))
            else:
                data['predicted_price'] = predict(data).round()
                st.dataframe(data)
                st.download_button('Скачать результат', data.to_csv(index=False), 'predictions.csv')

with tab_weights:
    coefs = pd.Series(art['model'].coef_, index=real_features + list(art['ohe'].get_feature_names_out()))
    coefs = coefs.sort_values()
    st.write('Коэффициенты Ridge. Числовые признаки стандартизированы, категориальные закодированы OneHot.')
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(coefs.index, coefs.values, color=np.where(coefs.values > 0, 'tab:green', 'tab:red'))
    ax.set_xlabel('Вес')
    st.pyplot(fig)
    st.dataframe(coefs.rename('weight').sort_values(key=abs, ascending=False))
