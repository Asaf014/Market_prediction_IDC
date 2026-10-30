import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the Master Dataset
print("Loading data...")
df = pd.read_parquet(r'data/processed/master_dataset.parquet')


sample_stock = df[df['symbol'] == '360ONE'].copy()


sns.set_theme(style="whitegrid")

# --- Plot 1: Trend Plot & Moving Averages ---
plt.figure(figsize=(14, 6))
plt.plot(sample_stock['date'], sample_stock['close'], label='Close Price', color='blue', alpha=0.6)
plt.plot(sample_stock['date'], sample_stock['sma_50'], label='50-Day SMA', color='orange')
plt.plot(sample_stock['date'], sample_stock['sma_200'], label='200-Day SMA', color='red')
plt.title('Stock Price Trend with Moving Averages (360ONE)')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.show()

# --- Plot 2: Macro Overlay (Stock Price vs Crude Oil) ---
fig, ax1 = plt.subplots(figsize=(14, 6))
ax1.set_xlabel('Date')
ax1.set_ylabel('Stock Price', color='blue')
ax1.plot(sample_stock['date'], sample_stock['close'], color='blue', alpha=0.7, label='Stock Price')
ax1.tick_params(axis='y', labelcolor='blue')

ax2 = ax1.twinx()  
ax2.set_ylabel('Brent Crude Price', color='green')
ax2.plot(sample_stock['date'], sample_stock['brent_crude'], color='green', alpha=0.7, label='Brent Crude')
ax2.tick_params(axis='y', labelcolor='green')

plt.title('Stock Price vs Macro Quantity (Brent Crude)')
plt.show()

# --- Plot 3: Return Distribution ---
plt.figure(figsize=(10, 6))
sns.histplot(df['future_return_1d'].dropna(), bins=100, kde=True, color='purple')
plt.title('Distribution of Daily Future Returns (All Stocks)')
plt.xlabel('Daily Return')
plt.ylabel('Frequency')
plt.xlim(-0.1, 0.1) 
plt.show()


# --- Plot 5: Correlation Matrix (Heatmap) ---
plt.figure(figsize=(12, 10))
cols_for_corr = ['close', 'volume', 'sma_50', 'rsi_14', 'brent_crude', 'gold', 'usdinr', 'news_sentiment_score', 'future_return_1d']
corr = df[cols_for_corr].corr()

sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f")
plt.title('Correlation Matrix of Key Variables')
plt.show()
