import yfinance as yf
import pandas as pd

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"]

data = yf.download(tickers, start="2013-01-01", end="2024-12-31", auto_adjust=True)
df = data.stack(level=1).rename_axis(['Date', 'Ticker']).sort_index()  # cleaner for returns
g = df.groupby('Ticker')

