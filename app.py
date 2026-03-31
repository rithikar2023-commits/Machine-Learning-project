import streamlit as st
import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

# -----------------------
# Load Model
# -----------------------
rf_model = joblib.load("random_forest_sales_model.pkl")
feature_columns = joblib.load("model_features.pkl")

st.set_page_config(page_title="Sales Forecast Dashboard", layout="wide")

st.title(" Explainable Sales Forecast Dashboard")

st.markdown("Adjust sidebar values to see prediction changes and SHAP explanation.")

# -----------------------
# Sidebar Inputs
# -----------------------
st.sidebar.header("Store & Promotion Details")

store = st.sidebar.number_input("Store", min_value=1)
dept = st.sidebar.number_input("Department", min_value=1)

temperature = st.sidebar.slider("Temperature",0.0,120.0)
fuel_price = st.sidebar.slider("Fuel Price",0.0,5.0)
cpi = st.sidebar.slider("CPI",100.0,300.0)
unemployment = st.sidebar.slider("Unemployment",0.0,20.0)

markdown1 = st.sidebar.number_input("MarkDown1")
markdown2 = st.sidebar.number_input("MarkDown2")
markdown3 = st.sidebar.number_input("MarkDown3")
markdown4 = st.sidebar.number_input("MarkDown4")
markdown5 = st.sidebar.number_input("MarkDown5")

isholiday = st.sidebar.selectbox("Is Holiday?",[0,1])
store_type = st.sidebar.selectbox("Store Type (A=0,B=1,C=2)",[0,1,2])

size = st.sidebar.number_input("Store Size")

year = st.sidebar.number_input("Year")
month = st.sidebar.slider("Month",1,12)
week = st.sidebar.slider("Week",1,52)

# -----------------------
# Create Input DataFrame
# -----------------------
input_data = pd.DataFrame({
'Store':[store],
'Dept':[dept],
'Temperature':[temperature],
'Fuel_Price':[fuel_price],
'CPI':[cpi],
'Unemployment':[unemployment],
'MarkDown1':[markdown1],
'MarkDown2':[markdown2],
'MarkDown3':[markdown3],
'MarkDown4':[markdown4],
'MarkDown5':[markdown5],
'IsHoliday':[isholiday],
'Type':[store_type],
'Size':[size],
'Year':[year],
'Month':[month],
'Week':[week]
})

input_data = input_data.reindex(columns=feature_columns)

# -----------------------
# Prediction
# -----------------------
prediction = rf_model.predict(input_data)[0]

st.success(f" Predicted Weekly Sales: ${prediction:,.2f}")

# -----------------------
# SHAP Waterfall
# -----------------------
st.subheader(" SHAP Waterfall Explanation")

explainer = shap.TreeExplainer(rf_model)

shap_values = explainer.shap_values(input_data)

base_value = explainer.expected_value

if isinstance(base_value,(list,np.ndarray)):
    base_value = base_value[0]

shap_explanation = shap.Explanation(
values = shap_values[0],
base_values = base_value,
data = input_data.iloc[0],
feature_names = input_data.columns
)

plt.clf()
fig = plt.figure()

# SHOW ALL FEATURES
shap.waterfall_plot(shap_explanation, max_display=len(feature_columns), show=False)

st.pyplot(fig)

st.info("🔴 Red → Feature increases predicted sales | 🔵 Blue → Feature decreases predicted sales")