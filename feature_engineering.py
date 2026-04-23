from sklearn.preprocessing import MinMaxScaler

from load_data import df, g

df['1d_return'] = g['Close'].pct_change()
df['5d_return'] = g['Close'].pct_change(5)
df['next_day_return'] = g['1d_return'].shift(-1)
df['y'] = (df['next_day_return'] > 0).astype(int)

df['dist_from_MA5'] = df['Close'] / g['Close'].transform(lambda x: x.rolling(5).mean())
df['dist_from_MA10'] = df['Close'] / g['Close'].transform(lambda x: x.rolling(10).mean())
df['dist_from_MA20'] = df['Close'] / g['Close'].transform(lambda x: x.rolling(20).mean())

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain/loss
    return 100 - (100 / (1 + rs))

df['std_5'] = g['1d_return'].transform(lambda x: x.rolling(5).std())
df['std_10'] = g['1d_return'].transform(lambda x: x.rolling(10).std())
df['vol_adj_return'] = df['1d_return'] / df['std_10']

df['volume_change'] = g['Volume'].pct_change()
df['volume_avg_ratio'] = df['Volume'] / g['Volume'].transform(lambda x: x.rolling(20).mean())
df['RSI'] = g['Close'].transform(calculate_rsi)

features_to_scale = ['1d_return', 'vol_adj_return', '5d_return', 'dist_from_MA20', 'dist_from_MA10', 'dist_from_MA5', 'std_5', 'std_10', 'volume_change',] # why dont u scale dist_from_MA10 or 5, volume_change, std_5 or 10
df[features_to_scale] = df.groupby('Date')[features_to_scale].transform(lambda x: (x - x.mean()) / x.std())

min_scaler = MinMaxScaler()
cols_to_minmax = ['RSI', 'volume_avg_ratio']
df[cols_to_minmax] = min_scaler.fit_transform(df[cols_to_minmax])

df.dropna(inplace=True)

X = df[features_to_scale]
y = df['y']
split_point = int(len(df) * 0.8)

train_df = df.iloc[:split_point]
test_df = df.iloc[split_point:]

X_train = train_df[features_to_scale]
y_train = train_df['y']


X_test = test_df[features_to_scale]
y_test = test_df['y']