import sys

import requests
import pandas as pd

API_KEY = ""
CONTRACTS_URL = "https://api.massive.com/futures/v1/contracts"  # check exact path in docs
AGGS_URL = "https://api.massive.com/futures/v1/aggs"
ROLL_BUSINESS_DAYS = 5  # switch to the next contract this many business days before expiry

def get_contract_chain(product_code, start_date, end_date):
    """Auto-fetch every contract for a product that overlaps [start_date, end_date],
    sorted chronologically by first_trade_date."""
    params = {
        "product_code": product_code,
        "limit": 1000,
        "date.gte": start_date,
        "date.lte": end_date,
        "last_trade_date.gte": start_date,
        "first_trade_date.lte": end_date,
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
        params = {"apiKey": API_KEY}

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


def fetch_contract_aggregate_bar_data(ticker, resolution="1min", start=None, end=None, limit=50000):
    all_results = []
    params = {
        "resolution": resolution,
        "limit": limit,
        "sort": "window_start.asc",
        "apiKey": API_KEY,
    }
    if start:
        params["window_start.gte"] = start
    if end:
        params["window_start.lte"] = end

    url = f"{AGGS_URL}/{ticker}"
    while url:
        resp = requests.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()
        all_results.extend(data.get("results", []))
        url = data.get("next_url")
        params = {"apiKey": API_KEY}

    df = pd.DataFrame(all_results)
    if df.empty:
        return df
    df["window_start"] = pd.to_datetime(df["window_start"], unit="ns")
    return df.sort_values("window_start").reset_index(drop=True)


def stitch_contracts(contract_chain, resolution="1min"):
    dfs = [fetch_contract_aggregate_bar_data(t, resolution=resolution) for t in tickers]

    segments = []
    for i, df in enumerate(dfs):
        seg = df.copy()
        if i > 0:
            seg = seg[seg["window_start"] > roll_dates[i - 1]]
        if i < len(roll_dates):
            seg = seg[seg["window_start"] <= roll_dates[i]]
        segments.append(seg)

    cumulative_offset = 0.0
    adjusted = [None] * len(segments)
    adjusted[-1] = segments[-1].copy()

    for i in range(len(segments) - 2, -1, -1):
        roll_date = roll_dates[i]
        old_at_roll = dfs[i][dfs[i]["window_start"] <= roll_date].tail(1)
        new_at_roll = dfs[i + 1][dfs[i + 1]["window_start"] > roll_date].head(1)

        if old_at_roll.empty or new_at_roll.empty:
            raise ValueError(f"No bars near roll date {roll_date} for {tickers[i]}/{tickers[i+1]}")

        gap = new_at_roll["close"].values[0] - old_at_roll["close"].values[0]
        cumulative_offset += gap

        seg = segments[i].copy()
        for col in ["open", "high", "low", "close"]:
            seg[col] = seg[col] + cumulative_offset
        adjusted[i] = seg

    continuous = pd.concat(adjusted, ignore_index=True)
    return continuous.sort_values("window_start").reset_index(drop=True)


def build_continuous_series(product_code, start_date, end_date, resolution="1min"):
    """One call: give a product (e.g. 'ES') and a date range, get back a stitched series."""
    contracts_chain = get_contract_chain(product_code, start_date, end_date)
    return stitch_contracts(contracts_chain, resolution=resolution)


def main(argv=None):
    # Example
    print(get_contract_chain("YM", "2023-01-01", "2024-01-01"))

    #df = build_continuous_series("ES", "2023-01-01", "2024-01-01", resolution="1min")
    #print(df.head())
    #print(df.tail())


if __name__ == "__main__":
    sys.exit(main())
