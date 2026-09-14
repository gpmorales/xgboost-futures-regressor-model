from datetime import datetime, timezone
import sys
from time import sleep

import requests
import pandas as pd
from pandas import DataFrame

API_KEY = ""
CONTRACTS_URL = "https://api.massive.com/futures/v1/contracts"  # check exact path in docs
AGGS_URL = "https://api.massive.com/futures/v1/aggs"
ROLL_BUSINESS_DAYS = 5  # switch to the next contract this many business days before expiry

"""
fetches every contract for a product that overlaps [start_date, end_date], sorted chronologically by first_trade_date.
"""
def get_product_contract_chain(product_code, start_date, end_date) -> dict:
  params = {
    "product_code": product_code,
    "limit": 1000,
    "date.gte": start_date,
    "date.lte": end_date,
    "first_trade_date.lte": end_date,
    "last_trade_date.gte": start_date,
    "sort": "date.asc",
    "apiKey": API_KEY,
  }

  results = []

  url = CONTRACTS_URL
  while url:
    resp = requests.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()
    results.extend(data.get("results", []))
    url = data.get("next_url")
    params = { "apiKey": API_KEY }
    break

  df = pd.DataFrame(results)

  # Drop non-unique tickers
  contracts = df[~df["ticker"].str.contains(r"[:\-]")].drop_duplicates("ticker")

  # Keep essential columns only, filter by last_trade_date
  contracts = contracts[["ticker", "first_trade_date", "last_trade_date"]].sort_values("last_trade_date").reset_index(drop=True)
  contracts_ending_after_end_date_mask = contracts["last_trade_date"] >= end_date
  contracts = contracts.loc[:contracts_ending_after_end_date_mask.idxmax()] if contracts_ending_after_end_date_mask.any() else contracts

  # Convert to a map with final tickers and date ranges
  rolled_back_end_dates = (pd.to_datetime(contracts["last_trade_date"]) - pd.tseries.offsets.BDay(ROLL_BUSINESS_DAYS)).dt.normalize()

  interval_ends = rolled_back_end_dates.copy()
  interval_ends.iloc[-1] = pd.Timestamp(end_date)

  interval_starts = rolled_back_end_dates.shift(1) + pd.Timedelta(days=1)
  interval_starts.iloc[0] = pd.Timestamp(start_date)

  return {
    ticker: (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    for ticker, start, end in zip(contracts["ticker"], interval_starts, interval_ends)
  }


def compute_contract_price_offset(contract_chain, resolution="1min") -> dict:
  price_offsets = {
    list(contract_chain.keys())[0]: 0
  }

  contract_chain_entries = list(contract_chain.items())
  for i in range(1, len(contract_chain_entries)):
    curr_ticker, curr_date_range = contract_chain_entries[i]
    prev_ticker, prev_date_range = contract_chain_entries[i - 1]

    # compute delta at the prev_tickers close date
    prev_contract_data = requests.get(
      f'{AGGS_URL}/{prev_ticker}',
      params={
        "limit": 1,
        "resolution": resolution,
        "window_start.gte": prev_date_range[1],
        "window_start.lt": curr_date_range[0],
        "sort": "window_start.desc",
        "apiKey": API_KEY,
      }
    ).json()

    prev_contract_final_bar = prev_contract_data['results'][0]
    prev_contract_final_close_price = prev_contract_data['results'][0]['close']

    curr_contract_data = requests.get(
      f'{AGGS_URL}/{curr_ticker}',
      params={
        "limit": 1,
        "resolution": resolution,
        "window_start.gte": prev_date_range[1],
        "window_start.lte": prev_contract_final_bar['window_start'],
        "sort": "window_start.desc",
        "apiKey": API_KEY,
      }
    ).json()

    curr_contract_close_price = curr_contract_data['results'][0]['close']
    print(f'Ci-1 final bar timestamp:   {datetime.fromtimestamp(prev_contract_data['results'][0]['window_start'] / 1_000_000_000, tz=timezone.utc)}')
    print(f'Ci-1 final bar close price: ${prev_contract_final_close_price}')

    print(f'Ci same bar timestamp:      {datetime.fromtimestamp(curr_contract_data['results'][0]['window_start'] / 1_000_000_000, tz=timezone.utc)}')
    print(f'Ci same bar close price:    ${curr_contract_close_price}\n')

    # accumulate the prev applied offsets to this current gap
    curr_gap = curr_contract_close_price - prev_contract_final_close_price
    curr_gap += list(price_offsets.values())[-1]

    # use raw gap values, ensure values are inverted before adding them to contracts
    price_offsets[contract_chain_entries[i][0]] = curr_gap
    sleep(60)

  print(price_offsets)
  return price_offsets


def build_continuous_series(ticker, start_date, end_date, resolution="1min", limit=10_000):
  #contract_chain = get_contract_chain(ticker, start_date, end_date)
  contract_chain = {
    'YMH5': ('2025-01-01', '2025-03-14'),
    'YMM5': ('2025-03-15', '2025-06-13'),
    'YMU5': ('2025-06-14', '2025-09-12'),
    'YMZ5': ('2025-09-13', '2025-12-12'),
    'YMH6': ('2025-12-13', '2026-01-01')
  }

  contract_price_offsets = compute_contract_price_offset(contract_chain=contract_chain, resolution=resolution)

  df = pd.DataFrame()

  for (ticker, contract_date_range) in contract_chain.items():

    url = f"{AGGS_URL}/{ticker}"
    params = {
      "resolution": resolution,
      "limit": limit,
      "sort": "window_start.asc",
      "apiKey": API_KEY,
    }

    results = []
    while url:
      resp = requests.get(url, params=params)
      resp.raise_for_status()
      data = resp.json()
      results.extend(data.get("results", []))
      url = data.get("next_url")
      params = {"apiKey": API_KEY}

    # for each contract slice of data, apply offset using vector operations on dataframe
    sub_df = pd.DataFrame(results)
    ohlc_cols = ['open', 'high', 'low', 'close']
    sub_df[ohlc_cols] -= contract_price_offsets[ticker]
    sub_df['dollar_volume'] -= contract_price_offsets[ticker] * sub_df['volume']
    sub_df = sub_df.drop(['ticker'], axis=1)

    df = pd.concat([df, sub_df])

  if df.empty:
    return df

  df["window_start"] = pd.to_datetime(df["window_start"], unit="ns")
  df = df.sort_values("window_start").reset_index(drop=True)
  print(df.head())
  print(df.tail())
  return df


def build_input_features(contract_continuous_series: DataFrame):
  input_feature_columns = [
    "range",
    "body",
    "close_position",
    "gap",
    "avg_trade_size",
    "vwap_gap",
    "vol_ratio",
    "volatility_5",
    "volatility_15",
    "volatility_60",
    "volatility_240",
    "momentum_5",
    "momentum_15",
    "momentum_60",
    "momentum_240",
    "minute_of_day",
    "day_of_week",
    "minutes_since_session_open",
    "days_to_expiry"
  ]



def main(argv=None):
  # Example
  start_date = "2025-01-01"
  end_date = "2026-01-01"
  bar_resolution = "1min"
  ticker = "YM"

  contract_continuous_series = build_continuous_series(ticker, start_date, end_date, resolution=bar_resolution)
  training_data = build_input_features(contract_continuous_series)


if __name__ == "__main__":
  sys.exit(main())
