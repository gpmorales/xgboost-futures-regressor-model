import sys
from typing import Dict

import requests
import pandas as pd
from pandas import DataFrame
from tabulate import tabulate
from types import ContractChainLink

API_KEY = ""
CONTRACTS_URL = "https://api.massive.com/futures/v1/contracts"  # check exact path in docs
AGGS_URL = "https://api.massive.com/futures/v1/aggs"
ROLL_BUSINESS_DAYS = 5  # switch to the next contract this many business days before expiry
ROLLING_WINDOWS = (5, 15, 60, 240)


"""
  Returns the minimal set of contracts covering [start_date, end_date], as a map of
  ticker -> (slice_start, slice_end). The slices are contiguous and do not overlap, so
  every day in the range is served by exactly one contract.

  `first_trade_date.lte=end` and `last_trade_date.gte=start` select contracts whose life
  *overlaps* the range. Note that `date.gte/lte` only trims duplicate rows; this endpoint returns
  one row per contract per day it was alive, so a single contract yields hundreds of rows.

  Two filters run client-side. Tickers holding `:` or `-` are multi-leg records like
  `YMM3-YMH4`, derived from the real contracts and carrying no new price data; the API's
  `type` field is null before 2025-03-12 so it cannot be used. The tail is then cut at the
  first contract expiring on or after `end_date`, since everything past it is redundant.

  Each slice ends ROLL_BUSINESS_DAYS before that contract's `last_trade_date`, and the next
  slice picks up the following day. See CAVEATS.md #1.
"""
def build_contract_chain(product_code, start_date, end_date, bar_resolution="1min") -> Dict[str, ContractChainLink]:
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

  # Stitch together contract slices (offset not included yet)
  basic_contract_chain: Dict = {
    ticker: (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    for ticker, start, end in zip(contracts["ticker"], interval_starts, interval_ends)
  }

  # Compute the offset to ensure normalized ohlc values
  price_offsets = compute_contract_price_offset(contract_chain=basic_contract_chain, resolution=bar_resolution)

  # Build contract chain with offset prices included
  product_contract_chain: Dict[str, ContractChainLink] = {
    ticker: ContractChainLink(start_date, end_date, price_offsets[ticker])
    for ticker, (start_date, end_date) in basic_contract_chain.items()
  }

  print(f'<<< {product_code} Contract Chain from {start_date} to {end_date} >>>')
  print(tabulate([(k, v.start_date, v.end_date, v.price_offset) for k, v in product_contract_chain.items()], headers=["Contract", "Start Date", "End Date", "Price Offset"], tablefmt="fancy_grid"))

  return product_contract_chain


"""
  Returns a map of ticker -> offset to SUBTRACT from that contract's prices, so the chain
  joins without artificial jumps. Values are stored positive.

  Two contracts quote different prices for the same moment, so concatenating them raw puts a
  fake spike at every switch. At each switch the gap is measured as `curr.close - prev.close`
  at the *same* timestamp: the old contract's final bar. Comparing its last bar against the
  new contract's first bar instead would fold real price movement into the gap.

  Offsets accumulate. The third contract needs `g1 + g2` because it has to cross two switches
  to reach the first contract's scale. Anchored on the oldest contract, which keeps its real
  prices; appending a new contract later then adds one offset without rewriting history.

  Costs 2 requests per switch. See CAVEATS.md #2.
"""
def compute_contract_price_offset(contract_chain, resolution="1min") -> Dict[str, float]:
  price_offsets = {}

  contract_chain_entries = list(contract_chain.items())
  for i in range(len(contract_chain_entries)):
    curr_ticker, curr_date_range = contract_chain_entries[i]
    prev_ticker, prev_date_range = contract_chain_entries[i - 1]

    # Oldest contract will keep true values
    if i == 0:
      price_offsets[curr_ticker] = 0
      continue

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

    # accumulate the prev applied offsets to this current gap
    curr_gap = curr_contract_close_price - prev_contract_final_close_price
    curr_gap += list(price_offsets.values())[-1]

    # use raw gap values, ensure values are inverted before adding them to contracts
    price_offsets[contract_chain_entries[i][0]] = curr_gap

  return price_offsets


"""
  Builds one continuous OHLC series from the contracts in `contract_chain`, as returned by
  `get_product_contract_chain`. Offsets are computed internally.

  Each contract is fetched only for its own slice, bounded by the next contract's start date
  so the two never overlap. The last contract has no successor, so its bound is its slice end
  plus one day. A date-only bound means midnight UTC, which is why it is `lt` on the following
  day rather than `lte` on the slice end; `lte` would drop that entire final day.

  Offsets are subtracted from `open/high/low/close` and from `dollar_volume`, the latter scaled by `volume`
   since it is a sum over trades: `sum((price - offset) * size) = dollar_volume - offset * volume`. 
  
  Note that `volume` and `transactions` are counts and stay untouched.

  Returns the bars sorted by `window_start`, with `window_start` converted from nanoseconds
  to datetime, or an empty frame if no contract returned data.
"""
def build_continuous_ohlc_series(product_code, contract_chain: Dict[str, ContractChainLink], resolution="1min", limit=5_000) -> DataFrame:
  df = pd.DataFrame()
  contract_chain_entries = list(contract_chain.items())
  for i, (contract_ticker, contract_chain_link) in enumerate(contract_chain_entries):

    # To ensure we include the entire last day of data for the current contract, set window.end to the next contract start date (its the day after, so LT works perf)
    if i < len(contract_chain_entries) - 1:
      next_contract_chain_link = contract_chain_entries[i + 1][1]
      next_contract_start_date = next_contract_chain_link.start_date
    else:
      next_contract_start_date = contract_chain_link.end_date

    url = f"{AGGS_URL}/{contract_ticker}"
    params = {
      "resolution": resolution,
      "limit": limit,
      "window_start.gte": contract_chain_link.start_date,
      "window_start.lt": next_contract_start_date,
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

    if not results:
      continue

    # for each contract slice of data, apply offset using vector operations on dataframe
    sub_df = pd.DataFrame(results)
    ohlc_cols = ['open', 'high', 'low', 'close']
    sub_df[ohlc_cols] -= contract_chain_link.price_offset
    sub_df['dollar_volume'] -= contract_chain_link.price_offset * sub_df['volume']

    # Stack contract data
    df = pd.concat([df, sub_df])

  if df.empty:
    return df

  df["window_start"] = pd.to_datetime(df["window_start"], unit="ns")
  df = df.sort_values("window_start").reset_index(drop=True)

  print(f'\n<<< Continuous OHLC series built for Contract >>>')
  print(tabulate([[product_code, len(df)]], headers=["Contract", "Row Count"], tablefmt="fancy_grid"))
  return df


"""
  Builds the model input features, one output row per input row.

  Accepts a continuous time series dataframe sorted by `window_start`, containing:

  `window_start, session_end_date, open, high, low, close, transactions, volume, dollar_volume`

  and the `contract_chain` map of ticker -> (start, end) from `get_product_contract_chain`.

  Every feature is a ratio or a difference, so absolute price levels never reach the model.
  That matters for XGBoost, which splits on fixed thresholds and cannot generalise a rule like `close > 41457` 
  to price ranges it never saw in training.

  The stitching offset is still required. Inside a single contract it cancels, since `close`
  and `prev_close` carry the same offset. At a contract switch it does not: `return`, `gap`
  and `momentum_N` compare bars from two different contracts, and any rolling window spanning
  a switch reads both sides.

  Leading rows are NaN wherever a window has no history behind it yet, up to 240 rows for the
  widest one. XGBoost handles NaN natively, so they can stay.
"""
def build_input_features(ohlc_series: DataFrame, contract_chain: dict) -> DataFrame:
  window_start_et = ohlc_series["window_start"].dt.tz_localize("UTC").dt.tz_convert("America/New_York")

  # Zero denominators would yield inf, which XGBoost cannot split on. NaN it can.
  volume = ohlc_series["volume"].replace(0, float("nan"))
  transactions = ohlc_series["transactions"].replace(0, float("nan"))
  bar_range = (ohlc_series["high"] - ohlc_series["low"]).replace(0, float("nan"))

  # Shift rows so that each row in prev_close , for some index i, is equal to close[i - 1]
  prev_close = ohlc_series["close"].shift(1)
  returns = ohlc_series["close"] / prev_close - 1

  # Read the session start directly off the data,
  # Creates a column where the session open is the date for each row in the bucket
  session_open = ohlc_series.groupby("session_end_date")["window_start"].transform("min")

  # Each slice ends on the day we switch contracts, so this counts down to the
  # switch rather than to the contract's true expiry five business days later.
  slice_ends = pd.to_datetime(pd.Series([contract_chain_link.end_date for contract_chain_link in contract_chain.values()]))
  session_end = pd.to_datetime(ohlc_series["session_end_date"])
  positions = pd.Series(slice_ends.searchsorted(session_end)).clip(upper=len(slice_ends) - 1)
  next_switch = slice_ends.to_numpy()[positions.to_numpy()]

  features = {
    "return": returns,
    "range": bar_range / ohlc_series["close"],
    "body": (ohlc_series["close"] - ohlc_series["open"]) / ohlc_series["close"],
    "close_position": (ohlc_series["close"] - ohlc_series["low"]) / bar_range,
    "gap": ohlc_series["open"] / prev_close - 1,
    "avg_trade_size": volume / transactions,
    "vwap_gap": (ohlc_series["dollar_volume"] / volume - ohlc_series["close"]) / ohlc_series["close"],
    "vol_ratio": volume / ohlc_series["volume"].rolling(60).mean(),
    "minute_of_day": window_start_et.dt.hour * 60 + window_start_et.dt.minute,
    "day_of_week": window_start_et.dt.dayofweek,
    "minutes_since_session_open": (ohlc_series["window_start"] - session_open).dt.total_seconds() // 60,
    "days_to_expiry": (next_switch - session_end).dt.days,
  }

  for window in ROLLING_WINDOWS:
    features[f"volatility_{window}"] = returns.rolling(window).std()
    features[f"momentum_{window}"] = ohlc_series["close"] / ohlc_series["close"].shift(window) - 1

  return pd.DataFrame(features, index=ohlc_series.index)


def main(argv=None):
  # Example
  start_date = "2025-01-01"
  end_date = "2026-01-01"
  bar_resolution = "1min"
  product_code = "YM"

  # Grab the chain of contract tickers and corresponding date ranges
  contract_chain = build_contract_chain(product_code, start_date, end_date)

  continuous_ohlc_series = build_continuous_ohlc_series(product_code, contract_chain, resolution=bar_resolution)
  continuous_ohlc_series.to_csv(f'./historical_data/{product_code}-FROM-{start_date}-TO-{end_date}-SERIES.csv', index=False)
  #continuous_ohlc_series = pd.read_csv(f'./historical_data/{product_code}-FROM-{start_date}-TO-{end_date}.csv')

  training_data = build_input_features(continuous_ohlc_series, contract_chain)
  training_data.to_csv(f'./historical_data/{product_code}-FROM-{start_date}-TO-{end_date}-TRAINING.csv', index=False)


if __name__ == "__main__":
  sys.exit(main())
