# Caveats

Known distortions in the continuous series produced by `aggregated_data_worker.py`.
All of them are deliberate or accepted. None currently need fixing.

## Core

| # | Caveat | What happens | Why | Impact |
|---|---|---|---|---|
| 1 | **5-day early rollover** | Each contract's slice ends 5 business days before its `last_trade_date`, not on it. Those final 5 days are never used. | Trading drains out of a contract as it nears expiry. Its last bars are thin, gappy, and lag the market. | Intentional. The data you keep is from the contract that was actually busy. `ROLL_BUSINESS_DAYS` controls it; 3-10 are all reasonable. |
| 2 | **Price offset applied to older contracts** | Only the oldest contract keeps its real prices. Every later one is shifted by a running total of the gaps at each switch. | Two contracts trade at different prices for the same moment. Concatenating raw would put a fake jump at every switch. | Absolute price levels in the series are fiction for all but the first contract. Bar-to-bar *changes* are correct, which is all the features use. Applied to `open/high/low/close` and `dollar_volume`. |
| 3 | **One minute split into two bars** | A single `window_start` appears twice with different `session_end_date` values and different volumes. | The session changeover lands mid-minute. Trades before the cutoff get labelled to the old session, trades after to the new one. | ~1 row per 350k. Left in place. Breaks `set_index`, `resample`, and time-based joins; harmless for the current bar-count features. Merge with a `groupby("window_start")` if that changes. |
| 4 | **Sessions split across contracts at switches** | The session ending on a switch date has its first ~2 hours from the old contract and the rest from the new one. | Slice bounds are UTC calendar dates. Sessions run 6:00 p.m. to 5:00 p.m. ET, so no UTC date boundary lines up with a session boundary. The cut lands at 8:00 p.m. ET, two hours into the session. | 4 sessions per year. Prices stay comparable because of the offset. `days_to_expiry` flips mid-session on those days. Fixing it would mean cutting at 5:00 p.m. ET with nanosecond bounds. |

## Secondary

| # | Caveat | What happens | Impact |
|---|---|---|---|
| 5 | **First and last sessions are partial** | The requested range starts and ends on an arbitrary `YYYY-MM-DD`, so the sessions at both edges are cut mid-way. | 2 sessions out of ~250. Their `minutes_since_session_open` values are wrong, since the computed open is not the real one. |
| 6 | **Session open is the first *traded* minute** | `session_open` is derived as `groupby("session_end_date")["window_start"].min()`, not from a hardcoded 6:00 p.m. ET. | Deliberate — it survives other products, DST, and short holiday sessions. If the first minutes had no trades, the baseline shifts by that much. |
| 7 | **Leading NaN rows** | `volatility_240` and `momentum_240` are empty for the first 240 rows; the narrower windows for fewer. | XGBoost handles NaN natively. Drop the first 240 rows if another model can't. |
| 8 | **History depth is plan-dependent** | The aggregates endpoint returned nothing before roughly a 2-year lookback on the Basic plan. | Verify the depth on the current plan before assuming an older start date will return data. An out-of-range request returns `"results": []` with `status: OK`, not an error. |

## Notes

- `days_to_expiry` counts down to the **switch date**, not the true `last_trade_date`. Add `ROLL_BUSINESS_DAYS` for actual expiry.
- `dollar_volume` is `Σ(price × size)` in price units. No contract multiplier is applied, so it is not a dollar figure. For YM each index point is $5.
- Offsets are stored positive and **subtracted** when applied.
