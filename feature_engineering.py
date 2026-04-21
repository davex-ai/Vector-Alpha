from load_data import df

df['1d_return'] = df['Close'].pct_change()
df['5d_return'] = df['Close'].pct_change(5)

