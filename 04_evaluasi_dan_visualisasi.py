import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load optimized features
df = pd.read_csv('1_pengolahan/features_optimized.csv')
X = df[['peak_i_pos', 'peak_i_neg', 'peak_v_pos', 'peak_v_neg', 'auc', 'mean_i', 'std_i']]
y = np.log10(df['ppm'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Plot 1: Predicted vs Actual (Log Scale)
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='purple')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Actual log10(ppm)')
plt.ylabel('Predicted log10(ppm)')
plt.title('Actual vs Predicted log10(ppm) - Optimized Model')
plt.grid(True)
plt.savefig('3_luaran_dan_evaluasi/predicted_vs_actual_optimized.png')
plt.close()

# Plot 2: Sensor Response Trend (Calibration Curve)
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='ppm', y='peak_i_pos', hue='ppm', palette='viridis', legend='full')
plt.xlabel('Concentration (ppm)')
plt.ylabel('Peak Positive Current (corrected)')
plt.title('Sensor Calibration Curve: Peak Current vs PPM')
plt.grid(True)
plt.savefig('3_luaran_dan_evaluasi/calibration_curve.png')
plt.close()

# Plot 3: Distribution of Errors
errors = (10**y_test) - (10**y_pred)
plt.figure(figsize=(10, 6))
sns.histplot(errors, kde=True, color='green')
plt.xlabel('Prediction Error (ppm)')
plt.ylabel('Frequency')
plt.title('Distribution of Prediction Errors (PPM Scale)')
plt.grid(True)
plt.savefig('3_luaran_dan_evaluasi/error_distribution.png')
plt.close()

# Plot 4: Feature Importance
importances = model.feature_importances_
feat_importances = pd.Series(importances, index=X.columns).sort_values()
plt.figure(figsize=(10, 6))
feat_importances.plot(kind='barh', color='skyblue')
plt.xlabel('Relative Importance')
plt.title('Feature Importance Analysis')
plt.grid(axis='x')
plt.tight_layout()
plt.savefig('3_luaran_dan_evaluasi/feature_importance.png')
plt.close()

print("Comprehensive evaluation plots (including Feature Importance) generated in '3_luaran_dan_evaluasi/' folder.")
