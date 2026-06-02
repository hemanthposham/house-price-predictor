import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

st.set_page_config(page_title='House Price Predictor', layout='wide')

st.title('House Price Prediction App')
st.write('A simple app to explore the housing dataset and predict prices for a single house.')

DATA_PATH = 'Housing.csv'

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

@st.cache_data
def prepare_data(df):
    df_model = df.copy()
    binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
    for col in binary_cols:
        df_model[col] = df_model[col].map({'yes': 1, 'no': 0})
    le = LabelEncoder()
    df_model['furnishingstatus'] = le.fit_transform(df_model['furnishingstatus'])
    return df_model, le

@st.cache_resource
def train_model(X, y):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

try:
    df = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(f'Could not find dataset file: {DATA_PATH}.\nPlease place Housing.csv next to app.py.')
    st.stop()

if st.sidebar.checkbox('Show raw data'):
    st.subheader('Dataset preview')
    st.dataframe(df.head(10))

if st.sidebar.checkbox('Show dataset summary'):
    st.subheader('Dataset summary')
    st.write(df.describe())
    st.write(df.info())

st.sidebar.header('Prediction input')
area = st.sidebar.number_input('Area (sq ft)', min_value=100.0, max_value=20000.0, value=3000.0, step=100.0)
bedrooms = st.sidebar.slider('Bedrooms', min_value=1, max_value=10, value=3)
bathrooms = st.sidebar.slider('Bathrooms', min_value=1, max_value=10, value=2)
stories = st.sidebar.slider('Stories', min_value=1, max_value=5, value=1)
mainroad = st.sidebar.selectbox('Main road access', ['yes', 'no'])
guestroom = st.sidebar.selectbox('Guest room', ['yes', 'no'])
basement = st.sidebar.selectbox('Basement', ['yes', 'no'])
hotwaterheating = st.sidebar.selectbox('Hot water heating', ['yes', 'no'])
airconditioning = st.sidebar.selectbox('Air conditioning', ['yes', 'no'])
parking = st.sidebar.slider('Parking spaces', min_value=0, max_value=5, value=1)
prefarea = st.sidebar.selectbox('Preferred area', ['yes', 'no'])
furnishingstatus = st.sidebar.selectbox('Furnishing status', ['unfurnished', 'semi-furnished', 'furnished'])

feature_names = ['area', 'bedrooms', 'bathrooms', 'stories', 'mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'parking', 'prefarea', 'furnishingstatus']

with st.spinner('Preparing model...'):
    df_model, label_encoder = prepare_data(df)
    X = df_model[feature_names]
    y = df_model['price']
    model = train_model(X, y)
    y_pred = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y, y_pred))

st.sidebar.markdown('---')
st.sidebar.write(f'Training RMSE: {rmse:,.0f}')

input_data = pd.DataFrame([{
    'area': area,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'stories': stories,
    'mainroad': 1 if mainroad == 'yes' else 0,
    'guestroom': 1 if guestroom == 'yes' else 0,
    'basement': 1 if basement == 'yes' else 0,
    'hotwaterheating': 1 if hotwaterheating == 'yes' else 0,
    'airconditioning': 1 if airconditioning == 'yes' else 0,
    'parking': parking,
    'prefarea': 1 if prefarea == 'yes' else 0,
    'furnishingstatus': label_encoder.transform([furnishingstatus])[0]
}])

st.subheader('Your house input')
st.write(input_data.replace({
    'mainroad': {1: 'yes', 0: 'no'},
    'guestroom': {1: 'yes', 0: 'no'},
    'basement': {1: 'yes', 0: 'no'},
    'hotwaterheating': {1: 'yes', 0: 'no'},
    'airconditioning': {1: 'yes', 0: 'no'},
    'prefarea': {1: 'yes', 0: 'no'},
    'furnishingstatus': {0: 'furnished', 1: 'semi-furnished', 2: 'unfurnished'}
}))

if st.button('Predict price'):
    prediction = model.predict(input_data)[0]
    st.success(f'Predicted house price: ₹{prediction:,.0f}')
    st.write(f'Estimated price in millions: ₹{prediction/1e6:.2f}M')

st.markdown('---')
st.subheader('Feature importance')
importance = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
st.bar_chart(importance)
