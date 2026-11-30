import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


root = Path(__file__).resolve().parent

with open(root / 'model.pickle', 'rb') as file:
    artifact = pickle.load(file)

model = artifact['model']
df = pd.read_csv(root / 'eda_data.csv')
preprocessor = model.named_steps['preprocessor']
encoder = preprocessor.named_transformers_['cat']
categories = dict(zip(artifact['categorical_features'], encoder.categories_))

st.title('Прогнозирование стоимости автомобилей')

# EDA
st.header('Анализ данных')
fig, ax = plt.subplots()
sns.histplot(df['selling_price'], bins=50, ax=ax)
ax.set_title('Распределение стоимости автомобилей')
st.pyplot(fig)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
st.pyplot(fig)
plt.close(fig)

# прогнозирование
st.header('Прогноз стоимости')
with st.form('car'):
    car = {
        'year': st.number_input('Год выпуска', 1983, 2020, 2018),
        'km_driven': st.number_input('Пробег, км', min_value=0, value=45000),
        'mileage': st.number_input('Топливная экономичность', min_value=0.0, value=20.0),
        'engine': st.number_input('Объем двигателя, см в кубе', min_value=1, value=1500),
        'max_power': st.number_input('Мощность, bhp', min_value=0.0, value=100.0),
    }
    for col, label in [('fuel', 'Топливо'), ('seller_type', 'Тип продавца'),
                       ('transmission', 'Коробка передач'), ('owner', 'Владельцы'),
                       ('seats', 'Количество мест')]:
        car[col] = st.selectbox(label, categories[col].tolist())

    if st.form_submit_button('Предсказать стоимость'):
        X = pd.DataFrame([car])[artifact['feature_names']]
        prediction = model.predict(X)[0]
        st.metric('Прогнозируемая стоимость', f'{prediction:,.2f}')

# коэффициенты модели
st.header('Коэффициенты Ridge')
coef = pd.Series(model.named_steps['model'].coef_,
                 index=preprocessor.get_feature_names_out())
coef.index = coef.index.str.replace(r'^(num|cat)__', '', regex=True)
fig, ax = plt.subplots(figsize=(9, 8))
coef.sort_values().plot.barh(ax=ax)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Коэффициент')
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)