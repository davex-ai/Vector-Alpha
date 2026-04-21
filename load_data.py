import yfinance as yf
import pandas as pd

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"]

df = yf.download(tickers, start="2013-01-01", end="2024-12-31", auto_adjust=True)
df = df['Close']  # cleaner for returns
nvda_ohlcv = df.xs('NVDA', axis=1)
print(df.head())
