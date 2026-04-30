import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# Load optimized features
df = pd.read_csv('1_pengolahan/features_optimized.csv')

# Features and target
X = df[['peak_i_pos', 'peak_i_neg', 'peak_v_pos', 'peak_v_neg', 'auc', 'mean_i', 'std_i']]
# Use log10(ppm) as target
y = np.log10(df['ppm'])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42)
model.fit(X_train, y_train)

# Evaluation on log scale
y_pred_log = model.predict(X_test)
r2_log = r2_score(y_test, y_pred_log)

# Evaluation on original scale (ppm)
y_test_ppm = 10**y_test
y_pred_ppm = 10**y_pred_log

mae_ppm = mean_absolute_error(y_test_ppm, y_pred_ppm)
r2_ppm = r2_score(y_test_ppm, y_pred_ppm)

print(f"Optimized Model Performance (Log-Target + Baseline Correction):")
print(f"R2 (log scale): {r2_log:.4f}")
print(f"R2 (ppm scale): {r2_ppm:.4f}")
print(f"MAE (ppm scale): {mae_ppm:.4f} ppm")

# Cross-Validation (on log scale)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y, cv=kf, scoring='r2')
print(f"5-Fold CV R2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Feature Importance
importances = model.feature_importances_
importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances}).sort_values(by='Importance', ascending=False)
print("\nFeature Importance (Optimized):")
print(importance_df)

# Save results and model
import joblib
results = {
    'R2_log': r2_log,
    'R2_ppm': r2_ppm,
    'MAE_ppm': mae_ppm,
    'CV_R2_mean': cv_scores.mean()
}
pd.Series(results).to_csv('3_luaran_dan_evaluasi/optimized_results.csv')
joblib.dump(model, '2_pemodelan/sensor_model.pkl')
print("\nModel and results saved successfully.")
