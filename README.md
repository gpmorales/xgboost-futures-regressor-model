# XGBoost Futures Model

An exploratory project: can gradient-boosted trees find any signal in the next 1-minute return of
Dow Jones E-mini futures (YM)?

I built this to learn the full path from raw market data to a trained model. Most of the work is in
the data pipeline: turning a set of expiring contracts into one clean, continuous price series that a
model can train on without being fooled. It is an experiment, not a trading system.

Open [`docs/pipeline.html`](docs/pipeline.html) in a browser for the full pipeline diagram.

## Goal

- Build a continuous 1-minute YM series from individual futures contracts.
- Engineer per-bar features from price, volume and time.
- Train an XGBoost regressor to predict the next bar's return.
- Understand how gradient boosting works from first principles. `model/train.py` documents the math
  (residuals, similarity, gain, leaf weights) in its top comment.

## Pipeline

### Stage 1: continuous price series (`data/worker.py`)

A futures contract expires, so no single contract covers a full year. The worker stitches several
together.

1. **Contract chain**, `build_contract_chain()`: asks the Massive API for every YM contract alive in
   the date range. It drops multi-leg spread records (for example `YMM3-YMH4`) and keeps the minimal
   set of contracts that cover the range. Each contract is used until 5 business days before expiry,
   when trading moves to the next one.
2. **Price offsets**, `compute_contract_price_offset()`: two contracts trade at different prices at
   the same moment. The worker measures the gap at each switch and keeps a running total.
3. **Continuous series**, `build_continuous_ohlc_series()`: fetches 1-minute OHLCV bars for each
   contract slice and subtracts the offsets. Without this step, the series has a fake price jump at
   every rollover.

Output: `historical_data/YM-…-SERIES.parquet`

### Stage 2: features (`data/worker.py`)

`build_input_features()` builds one row per minute:

| Group | Features |
|---|---|
| Bar shape | `return`, `range`, `body`, `close_position`, `gap` |
| Volume | `avg_trade_size`, `vwap_gap`, `volume_ratio` |
| Time | `minute_of_day`, `day_of_week`, `minutes_since_session_open`, `days_to_expiry` |
| Rolling (5, 15, 60, 240 bars) | `volatility_N`, `momentum_N` |
| Target | `next_return` |

Output: `training_data/YM-…-TRAINING.parquet`

### Stage 3: model (`model/train.py`)

- **Chronological split**: first 80% of rows train, last 20% validate. A random split would put
  future bars in the training set and leak information.
- **XGBoost regressor**: `max_depth=5`, `eta=0.05`, `lambda=1`, `min_child_weight=300`, up to 500
  trees, with early stopping after 50 trees without improvement.
- **Evaluation**: prints a learning curve of RMSE per tree for train and validation. RMSE is also
  shown as R² = 1 − (RMSE / std(y))², so 0 means "no better than predicting the mean."

## Project layout

```
data/
  worker.py                    # Stages 1 and 2: API calls, contract chain, series, features
  types/contract_chain_link.py # one contract's date slice and price offset
model/
  train.py                     # Stage 3: XGBoost training and learning curve
docs/
  pipeline.html                # pipeline diagram
CAVEATS.md                     # known distortions in the continuous series, and why they are accepted
```

## Build and run

Requires Python 3 and a [Massive](https://massive.com) API key with futures data access.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install xgboost polars numpy requests tabulate scikit-learn
```

1. Set `API_KEY` in `data/worker.py`. Do not commit it.
2. Build the data from the repo root. Edit the dates and product in `main()`:
   ```bash
   python -m data.worker
   ```
3. Train from the `model/` folder:
   ```bash
   cd model && python train.py
   ```

Data files (`*.parquet`, `*.csv`) are git-ignored. Run step 2 to make them.

## What I learned

- Building a continuous futures series needs rollover rules and back-adjusted prices. Most of the
  difficulty of the project is here, not in the model. `CAVEATS.md` lists the trade-offs.
- Time-series data needs a chronological train/validation split.
- Raw RMSE cannot be compared across periods with different volatility. Normalizing by std(y) fixes
  this.
- How gradient boosting builds each tree from the residuals of the previous trees.
