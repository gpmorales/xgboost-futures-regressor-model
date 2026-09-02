import sys

import requests
import pandas as pd

API_KEY = ""
CONTRACTS_URL = "https://api.massive.com/futures/v1/contracts"  # check exact path in docs
AGGS_URL = "https://api.massive.com/futures/v1/aggs"

def get_contract_chain(product_code, start_date, end_date):
    """Auto-fetch every contract for a product that overlaps [start_date, end_date],
    sorted chronologically by first_trade_date."""
    params = {
        "product_code": product_code,
        "limit": 1000,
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
        #url = data.get("next_url")
        #params = {"apiKey": API_KEY}
        if True:
            break

    df = pd.DataFrame(results)
    df = df[~df["ticker"].str.contains(r"[:\-]")]

    first_contract_to_overlap_with_range_start = df["first_trade_date"] <= start_date and df["last_trade_date"] >= start_date
    first_contract_to_overlap_with_range_end =  df["first_trade_date"] <= end_date and df["last_trade_date"] >= end_date
    contracts_in_between = df["first_trade_date"] <= end_date and df["last_trade_date"] <= end_date
    df = df[~(first_contract_to_overlap_with_range_start || first_contract_to_overlap_with_range_end || contracts_in_between)]
    return df.sort_values("first_trade_date").reset_index(drop=True)


def derive_roll_dates(contracts_df, days_before_expiry=5):
    """Roll N business days before each contract's last_trade_date (standard practice)."""
    roll_dates = []
    for i in range(len(contracts_df) - 1):
        last_trade = pd.Timestamp(contracts_df.iloc[i]["last_trade_date"])
        roll_date = (last_trade - pd.tseries.offsets.BDay(days_before_expiry)).normalize()
        roll_dates.append(roll_date)
    return roll_dates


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


def stitch_contracts(tickers, roll_dates, resolution="1min"):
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
    contracts_df = get_contract_chain(product_code, start_date, end_date)
    tickers = contracts_df["ticker"].tolist()
    roll_dates = derive_roll_dates(contracts_df)
    return stitch_contracts(tickers, roll_dates, resolution=resolution)


def main(argv=None):
    # Example
    print(get_contract_chain("YM", "2023-01-01", "2024-01-01"))

    #df = build_continuous_series("ES", "2023-01-01", "2024-01-01", resolution="1min")
    #print(df.head())
    #print(df.tail())


if __name__ == "__main__":
    sys.exit(main())
