import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

print("Loading dataset...")
df = pd.read_parquet(r'data/processed/master_dataset.parquet')

df = df.dropna(subset=['future_return_1d']) 
df = df.sort_values(by='date').reset_index(drop=True)

# 1. Feature Selection (Pruning the Noise)
predictive_features = [
    'sma_5', 'sma_10', 'rsi_14', 'macd', 'macd_hist', 'macd_signal',
    'bb_upper', 'bb_lower', 'bb_mid', 'atr_14', 'hist_vol_10d', 
    'obv', 'news_sentiment_score'
]

existing_features = [col for col in predictive_features if col in df.columns]

X = df[existing_features].fillna(0)
y = df['future_return_1d']

print("Splitting data 80/20 chronologically...")
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 2. Hyperparameter Tuning (Constraining the Model)
print("Training the Tuned Random Forest Model...")
model = RandomForestRegressor(
    n_estimators=100, 
    max_depth=7, 
    min_samples_leaf=10, 
    random_state=42, 
    n_jobs=-1
)
model.fit(X_train, y_train)

print("Generating predictions on unseen future data...")
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

naive_pred = np.zeros(len(y_test))
naive_mae = mean_absolute_error(y_test, naive_pred)

print("\n--- Final Model Evaluation ---")
print(f"Model MAE:  {mae:.6f} (Lower is better)")
print(f"Naive MAE:  {naive_mae:.6f} (Baseline to beat)")
print(f"Model RMSE: {rmse:.6f} (Lower is better)")
print(f"Model R²:   {r2:.6f} (Higher is better)")

if mae < naive_mae:
    print("\nSUCCESS: Your tuned model successfully beat the naive baseline!")
else:
    print("\nNOTE: The market is highly efficient. Predicting 1-day returns is notoriously difficult.")

print("Generating Prediction vs Actual Visualization...")

# 1. Create a Results DataFrame
results_df = pd.DataFrame({
    'date': df.loc[X_test.index, 'date'],
    'symbol': df.loc[X_test.index, 'symbol'],
    'Actual_Return': y_test,
    'Predicted_Return': y_pred
})

# 2. Filter for a Clean Visualization

target_company = '360ONE'
company_results = results_df[results_df['symbol'] == target_company].copy()

company_results = company_results.sort_values('date')

recent_results = company_results.tail(100)

# 3. Plot the Graph
plt.figure(figsize=(14, 7))

# Plot the Actual Returns (True Market) in Blue
plt.plot(recent_results['date'], recent_results['Actual_Return'], 
         label='Actual 1-Day Return', color='blue', alpha=0.6, linewidth=1.5)

# Plot the Model's Predictions in Orange
plt.plot(recent_results['date'], recent_results['Predicted_Return'], 
         label='Predicted 1-Day Return (Random Forest)', color='orange', linewidth=2)

# Add a baseline of 0 (No change)
plt.axhline(0, color='black', linestyle='--', alpha=0.3, label='Zero Return Baseline')

# Formatting
plt.title(f'Prediction vs Actual Returns: {target_company} (Last 100 Days)')
plt.xlabel('Date')
plt.ylabel('Daily Return (%)')
plt.legend()
plt.grid(True, alpha=0.3)

# Display the graph
plt.show()
