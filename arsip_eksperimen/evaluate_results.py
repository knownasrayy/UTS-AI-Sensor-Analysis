import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load data
df = pd.read_csv('features.csv')
X = df[['peak_i_pos', 'peak_i_neg', 'peak_v_pos', 'peak_v_neg', 'auc', 'mean_i', 'std_i']]
y = df['ppm']

# Re-split (same as train_model.py)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Load model (I'll use Random Forest this time since it was better)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Plot 1: Predicted vs Actual
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Actual Concentration (ppm)')
plt.ylabel('Predicted Concentration (ppm)')
plt.title('Actual vs Predicted ppm (Random Forest)')
plt.grid(True)
plt.savefig('predicted_vs_actual.png')
plt.close()

# Plot 2: Peak Current vs PPM (Calibration Curve)
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='ppm', y='peak_i_pos', hue='ppm', palette='viridis', legend=None)
plt.xlabel('Concentration (ppm)')
plt.ylabel('Peak Positive Current (µA)')
plt.title('Sensor Response Trend: Peak Current vs Concentration')
plt.grid(True)
plt.savefig('calibration_curve.png')
plt.close()

# Plot 3: Distribution of Errors
errors = y_test - y_pred
plt.figure(figsize=(10, 6))
sns.histplot(errors, kde=True, color='green')
plt.xlabel('Prediction Error (ppm)')
plt.ylabel('Frequency')
plt.title('Distribution of Prediction Errors')
plt.grid(True)
plt.savefig('error_distribution.png')
plt.close()

print("Plots generated successfully.")
