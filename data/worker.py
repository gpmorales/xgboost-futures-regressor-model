import sys
from datetime import date, timedelta
from typing import Dict

import requests
import polars as pl
from polars import DataFrame
from tabulate import tabulate
from data.types import ContractChainLink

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

  # infer_schema_length=None scans every row, so columns that are null early (like `type`) type correctly
  df = pl.DataFrame(results, infer_schema_length=None)

  # Drop non-unique tickers, keep essential columns only, sort by last_trade_date
  contracts = (
    df.filter(~pl.col("ticker").str.contains(r"[:\-]"))
      .unique(subset="ticker", keep="first", maintain_order=True)
      .select("ticker", "first_trade_date", "last_trade_date")
      .sort("last_trade_date")
  )

  # Cut the tail at the first contract expiring on or after end_date. Dates are ISO strings, so they sort lexically.
  contracts_ending_after_end_date_mask = contracts["last_trade_date"] >= end_date
  if contracts_ending_after_end_date_mask.any():
    contracts = contracts.head(contracts_ending_after_end_date_mask.arg_true()[0] + 1)

  # Roll each slice back off the contract's expiry. Mon-Fri week mask, no holiday calendar, same as pandas BDay.
  rolled_back_end_dates = contracts.get_column("last_trade_date").str.to_date().dt.add_business_days(-ROLL_BUSINESS_DAYS).to_list()

  # The final slice runs to end_date, and the first starts at start_date. Every other slice picks up the day after the previous one ends.
  interval_ends = rolled_back_end_dates[:-1] + [date.fromisoformat(end_date)]
  interval_starts = [date.fromisoformat(start_date)] + [d + timedelta(days=1) for d in rolled_back_end_dates[:-1]]

  # Stitch together contract slices (offset not included yet)
  basic_contract_chain: Dict = {
    ticker: (start.isoformat(), end.isoformat())
    for ticker, start, end in zip(contracts.get_column("ticker"), interval_starts, interval_ends)
  }

  # Compute the offset to ensure normalized ohlc values
  price_offsets = compute_contract_price_offset(contract_chain=basic_contract_chain, resolution=bar_resolution)

  # Build contract chain with offset prices included
  product_contract_chain: Dict[str, ContractChainLink] = {
    ticker: ContractChainLink(start_date, end_date, price_offsets[ticker])
    for ticker, (start_date, end_date) in basic_contract_chain.items()
  }

  print(f'<<< {product_code} Contract Chain from {start_date} to {end_date} >>>')
  print(
    tabulate([(k, v.start_date, v.end_date, v.price_offset) for k, v in product_contract_chain.items()],
    headers=["Contract", "Start Date", "End Date", "Price Offset"], tablefmt="fancy_grid")
  )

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
    price_offsets[curr_ticker] = curr_gap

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
  contract_slices = []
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
    price_offset = contract_chain_link.price_offset
    sub_df = pl.DataFrame(results, infer_schema_length=None).with_columns(
      (pl.col("open") - price_offset).alias("open"),
      (pl.col("high") - price_offset).alias("high"),
      (pl.col("low") - price_offset).alias("low"),
      (pl.col("close") - price_offset).alias("close"),
      (pl.col("dollar_volume") - price_offset * pl.col("volume")).alias("dollar_volume"),
    )

    contract_slices.append(sub_df)

  if not contract_slices:
    return pl.DataFrame()

  # vertical_relaxed reconciles dtypes across slices, since one contract can return ints where another returns floats
  df = (
    pl.concat(contract_slices, how="vertical_relaxed")
      .with_columns(pl.from_epoch("window_start", time_unit="ns").alias("window_start"))
      .sort("window_start")
  )

  print(f'\n<<< Continuous OHLC series built for Contract >>>')
  print(tabulate([[product_code, len(df)]], headers=["Contract", "Row Count"], tablefmt="fancy_grid"))
  return df


"""
  Builds the model input features, one output row per input row.

  Accepts a continuous time series dataframe sorted by `window_start`, containing:

  `window_start, session_end_date, open, high, low, close, transactions, volume, dollar_volume`

  and the `contract_chain` map of ticker -> (start, end) from `get_product_contract_chain`.

  Every feature is a ratio or a difference, so absolute price levels never reach the model.
  That matters for XGBoost, which splits on fixed thresholds and cannot generalise a rule like `close > 41457` to price ranges it never saw in training.

  The stitching offset is still required. Inside a single contract it cancels, since `close`
  and `prev_close` carry the same offset. At a contract switch it does not: `return`, `gap`
  and `momentum_N` compare bars from two different contracts, and any rolling window spanning
  a switch reads both sides.

  Leading rows are null wherever a window has no history behind it yet, up to 240 rows for the widest one. XGBoost reads a polars null as missing, so they can stay.
  
  Features:
  
  ┌────────────────────────────┬────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────────────┐
  │          Feature           │                  Formula                   │                                           Comments                      │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ return                     │ close / prev_close - 1                     │ Core signal. Scale-free, so the offset never affects it.                │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ range                      │ (high - low) / close                       │ How much the bar moved. Wide = active minute.                           │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ body                       │ (close - open) / close                     │ Net direction within the bar. Sign matters.                             │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ close_position             │ (close - low) / (high - low)               │ 0 = closed at the low, 1 = at the high. Guard against high == low       │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ gap                        │ open / prev_close - 1                      │ Jump between bars. Non-zero mostly at session breaks.                   │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ avg_trade_size             │ volume / transactions                      │ Many small trades vs few large ones. Guard transactions == 0.           │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ vwap_gap                   │ (dollar_volume / volume - close) / close   │ Where the average trade sat relative to the close. Guard volume == 0.   │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ vol_ratio                  │ volume / rolling_mean(volume, 60)          │ Volume vs its recent norm. Ratio, so contract size differences cancel.  │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ volatility                 │ rolling_std(return, N)                     │ N in 5, 15, 60, 240. One column per N.                                  │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ momentum                   │ close / close.shift(N) - 1                 │ N in 5, 15, 60, 240. Same as return at N=1.                             │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ minute_of_day              │ window_start hour × 60 + minute, in ET     │ Convert from UTC first.                                                 │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ day_of_week                │ window_start.dayofweek, in ET              │ Integer 0-6.                                                            │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ minutes_since_session_open │ minutes since 6:00 p.m. ET the previous    │ Sessions cross midnight, so this differs from minute_of_day.            │
  │                            │ day                                        │                                                                         │
  ├────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ days_to_expiry             │ last_trade_date - session_end_date, in     │ From your contract chain. Explains volume ramping up near a switch.     │
  │                            │ days                                       │                                                                         │
  └────────────────────────────┴────────────────────────────────────────────┴─────────────────────────────────────────────────────────────────────────┘
"""
def build_input_features(ohlc_series: DataFrame, contract_chain: dict) -> DataFrame:
  window_start_et = pl.col("window_start").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")

  # Zero denominators would yield inf, which XGBoost cannot split on. Null it can.
  volume = pl.when(pl.col("volume") == 0).then(None).otherwise(pl.col("volume"))
  transactions = pl.when(pl.col("transactions") == 0).then(None).otherwise(pl.col("transactions"))
  bar_range = pl.when(pl.col("high") - pl.col("low") == 0).then(None).otherwise(pl.col("high") - pl.col("low"))

  # Shift rows so that each row in prev_close , for some index i, is equal to close[i - 1]
  prev_close = pl.col("close").shift(1)
  returns = pl.col("close") / prev_close - 1

  # Read the session start directly off the data,
  # Creates a column where the session open is the date for each row in the bucket
  session_open = pl.col("window_start").min().over("session_end_date")

  # Each slice ends on the day we switch contracts, so this counts down to the
  # switch rather than to the contract's true expiry five business days later.
  slice_ends = pl.Series([date.fromisoformat(contract_chain_link.end_date) for contract_chain_link in contract_chain.values()])
  session_end_col = ohlc_series.get_column("session_end_date")
  session_end = session_end_col.str.to_date() if session_end_col.dtype == pl.String else session_end_col.cast(pl.Date)
  positions = slice_ends.search_sorted(session_end).clip(upper_bound=len(slice_ends) - 1)
  next_switch = slice_ends.gather(positions)

  features = ohlc_series.select(
    returns.alias("return"),
    (bar_range / pl.col("close")).alias("range"),
    ((pl.col("close") - pl.col("open")) / pl.col("close")).alias("body"),
    ((pl.col("close") - pl.col("low")) / bar_range).alias("close_position"),
    (pl.col("open") / prev_close - 1).alias("gap"),
    (volume / transactions).alias("avg_trade_size"),
    ((pl.col("dollar_volume") / volume - pl.col("close")) / pl.col("close")).alias("vwap_gap"),
    (volume / pl.col("volume").rolling_mean(window_size=60)).alias("volume_ratio"),
    # cast first: dt.hour() is Int8, so hour * 60 overflows past 02:00
    (window_start_et.dt.hour().cast(pl.Int32) * 60 + window_start_et.dt.minute()).alias("minute_of_day"),
    # polars weekday() counts 1=Monday, pandas dayofweek counted 0=Monday
    (window_start_et.dt.weekday() - 1).alias("day_of_week"),
    ((pl.col("window_start") - session_open).dt.total_minutes()).alias("minutes_since_session_open"),
    returns.shift(-1).alias("next_return"),
  ).with_columns(
    (next_switch - session_end).dt.total_days().alias("days_to_expiry"),
  )

  rolling_features = []
  for window in ROLLING_WINDOWS:
    rolling_features.append(returns.rolling_std(window_size=window).alias(f"volatility_{window}"))
    rolling_features.append((pl.col("close") / pl.col("close").shift(window) - 1).alias(f"momentum_{window}"))

  # Drop final row (has not predicted next return)
  return features.hstack(ohlc_series.select(rolling_features)).filter(pl.col('next_return').is_not_null())


def main(argv=None):
  # Example
  start_date = "2024-10-01"
  end_date = "2026-09-02"
  product_code = "YM"
  bar_resolution = "1min"

  # Grab the chain of contract tickers and corresponding date ranges
  contract_chain = build_contract_chain(product_code, start_date, end_date, bar_resolution)

  continuous_ohlc_series = build_continuous_ohlc_series(product_code, contract_chain, bar_resolution)
  continuous_ohlc_series.write_parquet(f'./historical_data/{product_code}-{start_date}--{end_date}-{bar_resolution}.parquet')
  #continuous_ohlc_series = pl.read_parquet(f'../historical_data/{product_code}-FROM-{start_date}-TO-{end_date}.parquet')

  #training_data = build_input_features(continuous_ohlc_series, contract_chain)
  #training_data.write_parquet(f'./historical_data/{product_code}-{start_date}--{end_date}-{bar_resolution}.parquet')


if __name__ == "__main__":
  sys.exit(main())
