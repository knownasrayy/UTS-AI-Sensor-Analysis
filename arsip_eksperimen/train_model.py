import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import joblib

# Load features
df = pd.read_csv('features.csv')

# Features and target
X = df[['peak_i_pos', 'peak_i_neg', 'peak_v_pos', 'peak_v_neg', 'auc', 'mean_i', 'std_i']]
y = df['ppm']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results.append({
        'Model': name,
        'MAE': mae,
        'MSE': mse,
        'R2': r2
    })
    
    # Save the best model (Gradient Boosting is usually best)
    if name == 'Gradient Boosting':
        joblib.dump(model, 'sensor_model.pkl')

results_df = pd.DataFrame(results)
print("Model Performance:")
print(results_df)

# Feature Importance (for Gradient Boosting)
gb_model = models['Gradient Boosting']
importances = gb_model.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)
print("\nFeature Importance (Gradient Boosting):")
print(importance_df)

# Save results for report
results_df.to_csv('model_results.csv', index=False)
importance_df.to_csv('feature_importance.csv', index=False)
