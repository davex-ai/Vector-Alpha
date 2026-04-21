import yfinance as yf
import pandas as pd

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"]

data = yf.download(tickers, start="2013-01-01", end="2024-12-31", auto_adjust=True)
data = data['Close']  # cleaner for returns
nvda_ohlcv = data.xs('NVDA', axis=1)
print(data.head())
