# ============================================
# Explainable Promotion Impact Sales Forecasting
# COMPLETE PIPELINE (Preprocessing + Model)
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


# ============================================
# PART 1: PREPROCESSING
# ============================================

train = pd.read_csv("D:\\nf\\train.csv")
features = pd.read_csv("D:\\nf\\features.csv")
stores = pd.read_csv("D:\\nf\\stores.csv")

# Convert Date
for df in [train, features]:
    df['Date'] = pd.to_datetime(df['Date'])

# Fill Missing Values
markdown_cols = ['MarkDown1','MarkDown2','MarkDown3','MarkDown4','MarkDown5']
features[markdown_cols] = features[markdown_cols].fillna(0)

features['CPI'] = features['CPI'].fillna(features['CPI'].median())
features['Unemployment'] = features['Unemployment'].fillna(
    features['Unemployment'].median()
)

# Merge
train_df = pd.merge(train, features, on=['Store','Date','IsHoliday'], how='left')
train_df = pd.merge(train_df, stores, on='Store', how='left')

# Feature Engineering
train_df['Year'] = train_df['Date'].dt.year
train_df['Month'] = train_df['Date'].dt.month
train_df['Week'] = train_df['Date'].dt.isocalendar().week.astype(int)

# Encoding
train_df['Type'] = train_df['Type'].map({'A':0,'B':1,'C':2})
train_df['IsHoliday'] = train_df['IsHoliday'].astype(int)

# Remove invalid sales
train_df = train_df[train_df['Weekly_Sales'] > 0]

# Sort by Date (IMPORTANT for time series)
train_df = train_df.sort_values('Date')

print("Preprocessing Completed!")

# ============================================
# PART 2: MODEL BUILDING
# ============================================

X = train_df.drop(['Weekly_Sales','Date'], axis=1)
y = train_df['Weekly_Sales']

# Time-based split (80% train, 20% test)
split_index = int(len(train_df)*0.8)

X_train = X.iloc[:split_index]
X_test  = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test  = y.iloc[split_index:]

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ============================================
# BASELINE MODEL: Linear Regression
# ============================================

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

print("\n--- Linear Regression Performance ---")
print("MAE:", mean_absolute_error(y_test, lr_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, lr_pred)))
print("R2:", r2_score(y_test, lr_pred))

# ============================================
# MAIN MODEL: Random Forest
# ============================================

rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\n--- Random Forest Performance ---")
print("MAE:", mean_absolute_error(y_test, rf_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))
print("R2:", r2_score(y_test, rf_pred))

# ============================================
# FEATURE IMPORTANCE
# ============================================

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nTop 10 Features:")
print(importance_df.head(10))

plt.figure(figsize=(10,6))
plt.barh(importance_df['Feature'][:10], importance_df['Importance'][:10])
plt.gca().invert_yaxis()
plt.title("Top 10 Feature Importances")
plt.show()

# ============================================
# SHAP EXPLAINABILITY
# ============================================

# Use small sample for speed
sample_X = X_test.sample(1000, random_state=42)

explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(sample_X)

# Global explanation
shap.summary_plot(shap_values, sample_X)
shap.summary_plot(shap_values, sample_X, plot_type="bar")

# Single prediction explanation
shap.force_plot(
    explainer.expected_value,
    shap_values[0],
    sample_X.iloc[0],
    matplotlib=True
)

# ============================================
# SAVE MODELS
# ============================================

joblib.dump(rf_model, "random_forest_sales_model.pkl")
joblib.dump(lr_model, "linear_regression_model.pkl")

joblib.dump(X.columns.tolist(), "model_features.pkl")

print("Models Saved Successfully!")