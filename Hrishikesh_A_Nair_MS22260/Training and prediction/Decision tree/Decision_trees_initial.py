import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("Loading dataset...")
df = pd.read_parquet(r'data/processed/master_dataset.parquet')

# 1. Clean the Target Variable
# The very last day of a stock's timeline cannot have a "tomorrow's return"
df = df.dropna(subset=['future_return_1d']) 

# 2. Time-Based Splitting Preparation
# The data must be sorted globally by Date (not just by company) so the 80% split 
# correctly represents the past market, and the 20% represents the future market.
df = df.sort_values(by='date').reset_index(drop=True)

# 3. Define Features (X) and Target (y)
# Drop the target variables, redundant multicollinear columns, and known text columns
cols_to_drop = [
    'date', 'symbol', 'sector', 'industry', 
    'future_return_1d', 'future_return_5d', 'future_return_20d', 
    'future_direction', 'future_volatility_5d', 'sma_50', 'usdinr'
]

existing_cols_to_drop = [col for col in cols_to_drop if col in df.columns]
X = df.drop(columns=existing_cols_to_drop)

# **CRITICAL FIX**: Force X to keep ONLY numeric columns. 
# This automatically strips out any sneaky text columns we might have missed.
X = X.select_dtypes(include=[np.number])

y = df['future_return_1d']

# Fill any remaining NaNs in the numeric features with 0
X = X.fillna(0)

# 4. Execute the 80-20 Time-Based Split
print("Splitting data 80/20 chronologically...")
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 5. Model Training (Random Forest)
print("Training the Non-Linear Random Forest Model (This may take a few minutes)...")
# We use a limited number of trees (n_estimators=50) to keep training fast for your deadline
model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 6. Evaluation and Extension
print("Generating predictions on unseen future data...")
y_pred = model.predict(X_test)

# Calculate model metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Calculate a naive baseline ("tomorrow's return = today's return of 0")
naive_pred = np.zeros(len(y_test))
naive_mae = mean_absolute_error(y_test, naive_pred)
import matplotlib.pyplot as plt

print("Generating Prediction vs Actual Visualization...")

# 1. Create a Results DataFrame
# We combine the true answers (y_test) and the model's guesses (y_pred) into one table.
# We also bring back the 'Date' and 'SYMBOL' from the X_test index so we know what we are plotting.
results_df = pd.DataFrame({
    'date': df.loc[X_test.index, 'date'],
    'symbol': df.loc[X_test.index, 'symbol'],
    'Actual_Return': y_test,
    'Predicted_Return': y_pred
})

# 2. Filter for a Clean Visualization
# Plotting 32,000 predictions for 200 companies at once will just look like a giant scribble.
# We filter for a single major company (e.g., RELIANCE) to make the lines readable.
target_company = '360ONE'
company_results = results_df[results_df['symbol'] == target_company].copy()

# Sort chronologically to ensure the line draws left-to-right correctly
company_results = company_results.sort_values('date')

# To make the graph readable, we only plot the last 100 days of the test set
# (Otherwise, even a single company's 2-year test set will be too chaotic)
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

print("\n--- Final Model Evaluation ---")
print(f"Model MAE:  {mae:.6f} (Lower is better)")
print(f"Naive MAE:  {naive_mae:.6f} (Baseline to beat)")
print(f"Model RMSE: {rmse:.6f} (Lower is better)")
print(f"Model R²:   {r2:.6f} (Higher is better)")

if mae < naive_mae:
    print("\nSUCCESS: Your non-linear model successfully beat the naive baseline!")
else:
    print("\nNOTE: The model did not beat the baseline. You may need to tune features for a higher grade.")
