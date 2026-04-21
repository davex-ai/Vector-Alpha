from scipy.stats import zscore

from load_data import df
import numpy as np

df['1d_return'] = zscore(df['Close'].pct_change())
df['5d_return'] = zscore(df['Close'].pct_change(5))
df['next_day_return'] = zscore(df['returns'].shift(-1))
df['y'] = (df['next_day_return'] > 0).astype(int)

df['dist_from_MA5'] = df['Close'] / df['Close'].rolling(window=5).mean()
df['dist_from_MA10'] = df['Close'] / df['Close'].rolling(window=10).mean()
df['dist_from_MA20'] = df['Close'] / df['Close'].rolling(window=20).mean()

def zscore(df):
    mean = df.mean(axis=1)
    std = df.std(axis=1).replace(0, np.nan)

    return df.sub(mean, axis=0).div(std, axis=0)

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain/loss
    return zscore(100 - (100 / (1 + rs)))

df['RSI'] = calculate_rsi(df['Close'])

df['std_5'] = df['1d_return'].rolling(window=5).std()
df['std_10'] = df['1d_return'].rolling(window=10).std()

df['volume_change'] = zscore(df['Volume'].pct_change())
df['volume_avg_ratio'] = zscore(df['Volume'] / df['Volume'].rolling(window=20).mean())
df.dropna(inplace=True)
print(df[['Close', '1d_return', 'RSI', 'volume_avg_ratio']].head())
print(df.head())
print(df.describe())