# Stock Signals

A personal research screen for stocks, ETFs and bond funds. It reads free Yahoo Finance data (through the yfinance library, no API key) and shows:

- Price, 50- and 200-day moving averages, and 14-day RSI
- Short-term option prices, put/call ratios and implied volatility
- Recent headlines with a sentiment score (VADER)
- A rules-based Buy / Hold / Sell score with the reasoning for each factor
- A 12-month price estimate: the analyst average, plus a simple model with a likely range
- Treasury yields

Run locally: `streamlit run app.py`

This is a rules-based screen for personal research, not investment advice. Prices may be delayed.
