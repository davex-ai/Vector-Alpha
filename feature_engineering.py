from sklearn.preprocessing import MinMaxScaler, StandardScaler
import numpy as np
from load_data import df, g, sector_map

df['1d_return'] = g['Close'].pct_change()
df['5d_return'] = g['Close'].pct_change(5)
df['next_day_return'] = g['1d_return'].shift(-1)


df['Sector'] = df.index.get_level_values('Ticker').map(sector_map)
df['sector_mean_return'] = df.groupby(['Date', 'Sector'])['1d_return'].transform('mean')
df['next_day_sector_mean'] = g['sector_mean_return'].shift(-1)

# df['y'] = (df['next_day_return'] > 0).astype(int)
df['y'] = (df['next_day_return'] > df['next_day_sector_mean']).astype(int)

df['sma_5'] = g['Close'].transform(lambda x: x.rolling(5).mean())
df['sma_20'] = g['Close'].transform(lambda x: x.rolling(20).mean())
df['sma_crossover'] = df['sma_5'] / df['sma_20']
df['sma_20_slope'] = df['sma_20'].pct_change(5)

df['dist_from_MA5'] = df['Close'] / df['sma_5']
df['dist_from_MA10'] = df['Close'] / g['Close'].transform(lambda x: x.rolling(10).mean())
df['dist_from_MA20'] = df['Close'] / df['sma_20']

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain/loss
    rsi = 100 - (100 / (1 + rs))
    binned = np.where(rsi < 30, 1, np.where(rsi > 70, -1, 0))
    return binned


df['std_5'] = g['1d_return'].transform(lambda x: x.rolling(5).std())
df['std_10'] = g['1d_return'].transform(lambda x: x.rolling(10).std())
df['vol_adj_return'] = df['1d_return'] / df['std_10']
df['high_vol_regime'] =(df['std_10'] > df['std_10'].quantile(0.9)).astype(int)


df['volume_change'] = g['Volume'].pct_change()
df['volume_avg_ratio'] = df['Volume'] / g['Volume'].transform(lambda x: x.rolling(20).mean())

df['rsi_trend'] = g['Close'].transform(calculate_rsi) * df['sma_crossover']
df['rsi_vol'] = df['rsi_trend'] * df['volume_change']

features_to_scale = ['1d_return', 'vol_adj_return', '5d_return', 'dist_from_MA20', 'dist_from_MA10', 'dist_from_MA5', 'std_5', 'std_10', 'volume_change', ' ']
# df[features_to_scale] = df.groupby('Date')[features_to_scale].transform(lambda x: (x - x.mean()) / x.std())
df[features_to_scale] = df.groupby('Date', 'Sector')[features_to_scale].transform(lambda x: (x - x.mean()) / x.std() if  x.std() > 0 else 0)

min_scaler = StandardScaler()
cols_to_minmax = [ 'volume_avg_ratio', 'sma_crossover', 'rsi_trend', 'high_vol_regime']
df.dropna(inplace=True)

X = df[features_to_scale + cols_to_minmax]
y = df['y']
split_point = int(len(df) * 0.8)

train_df = df.iloc[:split_point]
train_df[cols_to_minmax] = min_scaler.fit_transform(train_df[cols_to_minmax])
test_df = df.iloc[split_point:]
test_df[cols_to_minmax] = min_scaler.transform(test_df[cols_to_minmax])

X_train = train_df[features_to_scale + cols_to_minmax]
y_train = train_df['y']

X_test = test_df[features_to_scale + cols_to_minmax]
y_test = test_df['y']