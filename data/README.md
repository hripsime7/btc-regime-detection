# Data

The Binance BTC/USDT hourly file is **not redistributed** here. Download hourly klines
(2018-01-01 onward) from Binance (e.g. https://data.binance.vision) and save as a CSV with columns
`open_time, open, high, low, close, volume, taker_buy_base` (plus any others). Then:

    export BTC_CSV=/path/to/BTCUSDT_1h_1_Jan_2018.csv
