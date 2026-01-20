import streamlit as st
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.ensemble import RandomForestRegressor
import pydeck as pdk
import pickle
import os

st.write("""
# California House Price Prediction App
This app predicts the **California House Price**! """ )

st.write('---')

st.cache_data
def load_data():
    boston = datasets.fetch_california_housing()
    X = pd.DataFrame(boston.data, columns=boston.feature_names)
    Y = pd.DataFrame(boston.target, columns=['MedHouseVal'])
    return X, Y

X, Y = load_data()


@st.cache_resource
def load_or_train_model(X, Y):
    pickle_file = 'model.pkl'
    
    if os.path.exists(pickle_file):
        # Load from pickle if it exists
        with open(pickle_file, 'rb') as f:
            model = pickle.load(f)
    else:
        # Train and save to pickle if it doesn't
        model = RandomForestRegressor()
        model.fit(X, Y.values.ravel()) # .ravel() fixes the warning
        with open(pickle_file, 'wb') as f:
            pickle.dump(model, f)
    return model

model = load_or_train_model(X, Y)


st.sidebar.header('Specify Input Parameters')


st.sidebar.header('Specify Input Parameters')

def user_input_features():
    inputs = {}
    for col in X.columns:
        inputs[col] = st.sidebar.slider(
            col, float(X[col].min()), float(X[col].max()), float(X[col].mean())
        )
    return pd.DataFrame(inputs, index=[0])

df = user_input_features()




st.write("### User Input Parameters")
st.write(df)
st.write("---")
# Prediction
prediction = model.predict(df)
st.header('Prediction')
st.success(f'### ${prediction[0]*100000:,.2f}')

st.write("---")


# ... (inside your column or main body) ...
st.header('Selected Location on Map')
lat = df['Latitude'][0]
lon = df['Longitude'][0]

st.pydeck_chart(pdk.Deck(
    initial_view_state=pdk.ViewState(
        latitude=lat,
        longitude=lon,
        zoom=10,
        pitch=0,
    ),
    layers=[
        # OpenStreetMap base layer (white + green)
        pdk.Layer(
            "TileLayer",
            data="https://a.tile.openstreetmap.org/{z}/{x}/{y}.png",
            min_zoom=0,
            max_zoom=19,
            tile_size=256,
        ),

        # Red dot
        pdk.Layer(
            'ScatterplotLayer',
            data=pd.DataFrame({'lat': [lat], 'lon': [lon]}),
            get_position='[lon, lat]',
            get_color='[200, 30, 0, 160]',
            get_radius=1000,
        ),
    ],
))

st.write("---")



@st.cache_resource
def get_global_shap_data(_model, _X):
    X_sample = _X.sample(100) # Small sample for speed
    explainer = shap.TreeExplainer(_model)
    shap_values = explainer.shap_values(X_sample)
    return explainer, shap_values, X_sample

explainer, global_shap_values, X_sample = get_global_shap_data(model, X)

st.header('Global Feature Importance')
st.write("*(This chart is static and represents the general model logic)*")
fig1, ax1 = plt.subplots()
shap.summary_plot(global_shap_values, X_sample, plot_type='bar', show=False)
st.pyplot(fig1)

st.write("---")

# --- 6. Local Explanation (Dynamic) ---
# This WILL update when you move sliders
st.header('How your input affected this specific price')
shap_values_individual = explainer.shap_values(df)
# We use plt.figure() to ensure this specific plot is drawn fresh
fig2 = plt.figure()
shap.plots.force(explainer.expected_value, shap_values_individual[0], df.iloc[0], matplotlib=True, show=False)
st.pyplot(plt.gcf())