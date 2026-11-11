data-description  # Data

The **raw trade tape**, not engineered features. Everything the chain knew about a token up to your decision moment — and nothing after it.

Coverage: the tape **starts on 2026-08-21 and only grows** — every daily update adds the newest day and never removes an old one, so a notebook written against an earlier version keeps finding every file it read. The labelled window inside it slides: **the last 30 full days are training, the day after them is the test day** — roughly 16,000 train tokens and about 600 test tokens, depending on how busy the market was. The last two hours before the test day are excluded from training — that gap is built into `train.csv`, nothing for you to do. Both files move forward by one day with every daily update. The tape older than the train window is there for history features — wallet or creator behaviour that needs to look back further than the label window — and its answers are in `train_archive.csv`, for validation on old days. Several GB in total and growing by roughly 0.2 GB a day; a token lives in the partition of its migration day, so you can read exactly the days you need.

## Where the data comes from

Everything here is decoded on-chain activity from the **[On-Chain Divers](https://onchaindivers.com/solana)
Solana indexer** — a ClickHouse database of parsed Solana DEX events, not a scrape of a public API.
For pump.fun it carries token creation, bonding-curve swaps, AMM migrations and PumpSwap trades with
pool reserves and the full fee breakdown, which is exactly what this competition is built on: the
creation record, the curve, the migration event, and the first minute of real trading. The curve
tape is taken from the indexer's `pumpfun_v2_swaps` table — the current decoder, which keeps every
instruction of every transaction, **including the ones that reverted**.

Amounts there are stored as integer base units, which is why the columns you get here carry both the
raw fields and the divided `sol` / `tok` versions.

We query that database, apply the universe filters described below, cut every tape at the 60-second
snapshot and ship the result as files, so you do not need access to it — but it is worth knowing what
sits behind the tables, and the same source powered the predecessor competition.

## Layout

Data is partitioned by **migration day (UTC)**: a token lives entirely in the partition of the day it migrated.

On Kaggle, folders are flattened, so files arrive as `day_YYYY-MM-DD_<table>.parquet`. Handle both layouts:

```python
if os.path.exists(f'{DATA}/trades'):
    days = sorted(glob.glob(f'{DATA}/trades/day=*'))          # folders
else:
    days = sorted(glob.glob(f'{DATA}/day_*_pumpfun_all_swaps.parquet'))   # flat
```

Reading one partition at a time keeps memory around 1 GB. Loading everything at once does not fit comfortably — read by day, and pass `columns=[...]` to `read_parquet`.

## Files

### `day_*_pumpfun_all_swaps.parquet` — bonding-curve trades

Every bonding-curve instruction for the universe tokens **before** migration, 30-day lookback,
cut at `mt + 60s`. **All raw indexer columns** are kept, plus the normalised ones:

- `mint` — token address
- `ts` — unix time, `ts_rel` — seconds relative to migration (**negative** = before it); `block_time` is the same instant as a UTC datetime
- `direction` — `buy` / `sell`
- `sol` — SOL amount (`quote_coin_amount / 1e9`), `tok` — token amount (`base_coin_amount / 1e6`)
- `wallet` — the trading wallet (`signing_wallet`)
- `virtual_sol_balance_after`, `virtual_token_balance_after` — curve state after the trade
- `new_price` — curve price from those reserves
- **`failed`** — `0` for an executed trade, `1` for a transaction that was sent and **reverted**
- `instruction_type` (`buy`, `buy_v2`, `buy_exact_quote_in_v2`, `sell`, `sell_v2`), `ix_idx` — position of the instruction inside its transaction
- `min_amount_out`, `max_amount_in` — the slippage limits the trader asked for
- `holder_rewards`, `holder_rewards_bps`, `fee`, `provided_gas_fee`, `consumed_gas`, `tip_index`, `parent_program`, `signature`, `slot`, `tx_idx` and the rest of the raw record

**About `failed`.** Across the whole tape more than half of all curve transactions never execute —
slippage limits are hit, the curve completes under someone's feet, bots collide. They are spread
very unevenly: the median universe token has a few dozen reverted attempts (about 3% of its
transactions), one token in six has none, and the hottest launches have tens of thousands. The
indexer keeps those attempts, and so do we: they are information about demand that the executed
tape does not contain. In a failed row the amounts and the reserve columns are zero (the trade did not happen),
so `sol`, `tok` and `new_price` are `0` there; `direction`, the wallet, the gas and fee fields and
the slippage limits are real. **Filter `failed == 0` for anything that counts trades, volume or
price** — the starter notebooks do, and every number on this page (including the ≥100-trades
universe rule) is computed on executed trades only.

### `day_*_pumpswap_all_swaps.parquet` — first 60 seconds on the AMM

Every PumpSwap trade from migration up to the snapshot — **cut at exactly +60s**, which is the information you are allowed at decision time. Executed trades only: the AMM decoder does not record reverted transactions, so there is no `failed` column here. All 44 raw columns, including:

- `pool_base_token_reserves_before/after`, `pool_quote_token_reserves_before/after` — pool depth around every trade
- `base_token` / `quote_token` — pair sides (quote is always SOL in this universe)
- `direction` — `B` / `S`, normalised to the token (`B` = the token was bought for SOL)
- `signing_wallet`, `fee_payer`, `pool`
- `lp_fee`, `protocol_fee`, `coin_creator_fees`, and the basis-point fields
- `virtual_quote_reserves` — the pool's virtual quote reserves (signed, lamports), the part PumpSwap adds to the SOL vault when it prices a swap; `can_boost`
- `new_price` — price from the pool's **effective** reserves after the trade: `(pool_quote_token_reserves_after + virtual_quote_reserves) / pool_base_token_reserves_after` (since the 2026-10-21 update, see the changelog); `sol`, `tok`, `ts_rel`, `mint` normalized for convenience

### `train.csv` — the last 30 days, with answers

Four columns: the token, when it migrated, and the two answers.

- `mint` — the token.
- `mt` — unix time of the migration (UTC). The snapshot is `mt + 60`; the UTC day of `mt` is the day the token belongs to.
- **`max_x`** — sustained maximum multiple within the hour (top `max(1%, 1)` prints discarded). This is what your `tp` is compared against.
- **`final_x`** — multiple at the last trade of the hour.

### `train_archive.csv` — the same four columns, for the days before the training window

`mint`, `mt`, `max_x`, `final_x` for every universe token that migrated between the start of the
tape (2026-08-21) and the first day of the current `train.csv`. Nothing overlaps: a token is in
`train_archive.csv`, in `train.csv` or in `test.csv`. The file grows by one day with every daily
update, as the training window slides past it.

It exists for honest local validation — you cannot derive these answers yourself, because the pool
tape stops 60 seconds after migration while the answers need the full hour. Use it to backtest a
pipeline on days it has not seen, with the same day-by-day walk you would use on `train.csv`. The
daily rotation does not read it; if your notebook wants it in training, it has to load it explicitly.
The 30-day training window and the two-hour gap before the test day are unchanged.

### `ranking_history.csv` — the league table, one copy per test day

The "Official standings" table from the Overview page for every test day scored so far, with the
same columns plus the date: `test_day, rank, participant, pnl_day, days_scored, takes, status`.
It is rebuilt from the rotation results every day and lands here with the next daily data update,
so it runs one day behind the table on the Overview page. It contains no token data and nothing a
notebook can use; it is there so that the history of the league is visible and verifiable.


`mint`, `mt`.

These two files are only the list of tokens and the answers. Everything you want to know about a
token — how many trades it had, how many attempts failed, the price at the snapshot — is in the
tapes and the launch record, and you compute it yourself. See "Columns that used to be in
`train.csv` / `test.csv`" below for the exact recipes.

### `sample_submission.csv`

`mint`, `tp` — all zeros. Scores exactly `0`.

### `pfamm_migrations.csv`

All migration events since the start of the tape, full raw fields: `pool`, `bonding_curve`, `sol_amount` (lamports of SOL placed into the pool at migration), `mint_amount`, `user`, `signature`, `slot`, `tx_idx`.

### `pumpfun_token_creation.csv`

Launch metadata for every universe token: `creator`, `created_ts`, `name`, `symbol`, `bundle_size`, `bundled_buys`, `bundled_buys_count`, `dev_balance`, `bundle_structure`, `curve_address`, `direct_pf_invocation`, `mayhem_mode`, and more.

## Look at it before you model it

The **first four files in the Data Explorer** on the right exist for exactly one purpose: to let you
*see* the data before writing a line of code. Each one is a small CSV cut from a single day, and the
four line up with each other — the same day, the same tokens — so you can follow one launch all the
way through:

- **`00_sample_pumpfun_swaps.csv`** — every bonding-curve transaction of six consecutive tokens, reverted ones included (`failed = 1`)
- **`01_sample_pumpswap_swaps.csv`** — the first 60 seconds on the AMM for those same six tokens
- **`02_sample_pfamm_migrations.csv`** — every migration event of that day
- **`03_sample_pumpfun_token_creation.csv`** — launch metadata for the tokens that migrated that day

Click any of them and Kaggle draws a real table: every column, scrollable sideways, with statistics
and a distribution for each field. Nothing is trimmed — full addresses, full signatures, the raw
payloads, exactly the values your code will read.

That is what the `00_`–`03_` prefixes are for. The explorer lists files alphabetically and shows
only the first few dozen of them, and the tapes themselves are parquet, which Kaggle cannot preview
at all — so these four copies are the only way to look at the data in the browser.

They are copies for reading, not inputs: everything in them is already in the files above, so a
notebook that globs `*.csv` should skip the `0*_sample_` prefix.

## How these tables were assembled

Worth reading even though the joins are already done for you: the shape of the result, and a few
of the traps, only make sense once you know where the rows came from.

**Step 1 — every token that was created.** The indexer's creation table has one row per token ever
launched on pump.fun: the deployer, the launch transaction, the bundle structure, `mayhem_mode`.
Most of those tokens never go anywhere. That table is the left edge of the funnel and it is what
you get as `pumpfun_token_creation.csv`.

**Step 2 — which of them migrated, and exactly when.** The migrations table has one row per curve
completion: the mint, the pool that opened, and `sol_amount` — the SOL actually deposited into that
pool at migration. Its `block_time` becomes **`mt`**, time zero for everything else. Every `ts_rel`
in this dataset is measured from it.

**Step 3 — the universe filters.** From the migrated set we keep a token only if:

- the pool is **quoted in SOL** (`So11111111111111111111111111111111111111112` on one side),
- at least **60 SOL** was deposited at migration — the depth floor that removes hollow pools,
- `mayhem_mode = 0`,
- the token was created inside the 30-day lookback.

**Step 4 — the curve tape.** Bonding-curve instructions are pulled for those mints from
`pumpfun_v2_swaps` — executed and reverted alike, told apart by `failed` — and cut at `mt + 60s`.
`ts_rel = ts - mt`, so curve rows are negative. Amounts are converted from raw integers:
`sol = quote_coin_amount / 1e9`, `tok = base_coin_amount / 1e6`. Curve price comes from the virtual
reserves after each trade (`virtual_sol_balance_after / virtual_token_balance_after`), not from
dividing one trade's amounts.

**Step 5 — the AMM tape, joined through migrations.** This is the step with the trap in it. A
PumpSwap pool has a base side and a quote side, and **the token is not always the base** — the pair
can sit either way round. Matching only `base_token == mint` silently drops part of the universe,
and reading price without checking the orientation inverts it.

In pandas, the rule we applied looks like this:

```python
SOL = 'So11111111111111111111111111111111111111112'

# a row belongs to our universe if the token is on either side and SOL is on the other
keep = ((amm.base_token.isin(mints)) & (amm.quote_token == SOL)) | \
       ((amm.quote_token.isin(mints)) & (amm.base_token == SOL))
amm = amm[keep]

# the token is whichever side is not SOL
amm['mint'] = np.where(amm.base_token == SOL, amm.quote_token, amm.base_token)

# price = SOL per token, read off the pool's EFFECTIVE reserves after the trade — orientation matters.
# PumpSwap prices a swap on quote_vault + virtual_quote_reserves (the "virtual" part is not in the
# vault, but the program adds it when it computes the trade), so that is the price you actually get.
eff_quote = amm.pool_quote_token_reserves_after + amm.virtual_quote_reserves
amm['price'] = np.where(
    amm.base_token == SOL,
    amm.pool_base_token_reserves_after / eff_quote,
    eff_quote / amm.pool_base_token_reserves_after)
```

You do not have to run any of that — `mint`, `new_price`, `sol` and `tok` in the shipped files are
already the result of it. It is here so that the columns are reproducible rather than magic, and
because the same orientation question comes back the moment you touch `direction` or the raw
reserve columns yourself.

**Step 6 — entry and labels.** The entry price is the pool price after the last trade at or before
`mt + 60s` — your fill; on the tape that is `new_price` of the token's last AMM row. The
label window is the hour that follows. `final_x` is the last price of that hour over the entry price;
`max_x` is the maximum over the same window **after discarding the top `max(1%, 1)` prints**, so a
single painted trade cannot create a level you could not have sold into.

### Traps worth knowing about

These bit us while building the data. Most are already handled in the shipped files, but they
matter the moment you touch a raw column or reproduce anything yourself.

- **`direction` is spelled differently in the two tapes.** On the curve it is `buy` / `sell`, on the
  AMM it is `B` / `S`. In both it is the side of the *token*: see "Buy and sell are relative to the
  token" below.
- **Units.** Raw amounts are integers: lamports (`1e9`) for SOL, base units (`1e6`) for the token.
  `sol` and `tok` are the divided versions; the raw columns are still there.
- **Order of trades.** Rows in both tapes are in chain order: by `slot`, then `tx_idx` (the position
  of the transaction in its block), then the order of swaps inside one transaction. Do not re-sort by
  `ts` or `block_time`: a second holds two or three slots, and sorting by second scrambles the trades
  inside it — "the last trade before the snapshot" then comes out wrong for about half of the tokens.
  If you need an explicit key, use `(slot, tx_idx)` and keep the file order for ties. The check that
  the order is right: the pool's base reserve after a trade equals the base reserve before the next
  one (`pool_base_token_reserves_after` → `pool_base_token_reserves_before`).
- **Duplicates, and several swaps in one transaction.** The indexer emits a small share of exact
  duplicate rows (a couple of percent); those are removed. What is *not* removed: one transaction can
  hold several swaps on the same pool, and they are all real trades, so they are all in the tape.
  The consequence: on the AMM tape `(signature, tx_idx)` is **not** a unique key — a few rows per
  thousand share it. Their order is the order of the rows in the file (each swap starts from the
  reserves the previous one left). If your code assumes one row per transaction, keep the last one:
  `drop_duplicates(['signature', 'tx_idx'], keep='last')`. On the curve the key
  `(signature, tx_idx, ix_idx)` is unique.
- **Failed rows are rows.** `len(curve)` is not the number of trades. Filter `failed == 0` first;
  otherwise trade counts, volumes and "last price" are all wrong, and a `new_price` of `0` from a
  reverted row will sneak into a minimum.
- **Prices from reserves, not from trade amounts.** A trade's own amounts include fees and can be
  quote-limited, so a price derived by dividing them drifts away from the pool's actual price — by
  10–30% on a typical first-minute trade. `new_price` in both tapes is computed from reserves; use
  it, and do not compute a price as `sol / tok`. On the AMM the reserves that matter are the
  *effective* ones: the SOL vault plus `virtual_quote_reserves`. The raw vault ratio is what the
  pool holds, not what a swap is priced on — the constant-product invariant only holds with the
  virtual part included, and the price a swap actually executes at matches the effective reserves
  (within 1%) but not the raw ones (off by 7–8%).
- **Price units.** `new_price` is the ratio of reserves (lamports of SOL per base unit of the
  token) in both tapes — one unit everywhere, no rescaling. Ratios such as `max_x` and `final_x` do
  not depend on the unit.
- **Buy and sell are relative to the token.** In the AMM tape `direction`, `sol` and `tok` are
  normalised to the token: a `B` is always a purchase of the token for SOL, whichever side of the
  pool the token sits on. The raw `base_*` / `quote_*` columns are left as the chain has them.
- **All times are UTC.** `ts`, `mt`, `created_ts` are unix epochs; every `block_time` string or
  datetime in the files is that same instant rendered in UTC. Days are UTC days.
- **Address padding.** Addresses arrive from the indexer as fixed-width strings padded with null
  bytes; the shipped columns are cleaned. If you compare an address you built yourself against a raw
  one, strip the padding first or the match silently fails.
- **Both tapes stop at the same moment.** The curve file is cut at `mt + 60s` just like the AMM file.
  There is no row anywhere in this dataset from after your decision point.

### Building your own feature table

The natural shape is one row per token, and the files are already arranged for it:

1. start from `train.csv` / `test.csv` — they define the universe and give you `mt`;
2. aggregate each tape per `mint` with whatever window logic you like, and join on `mint`;
3. join `pumpfun_token_creation.csv` on `mint` for the launch metadata;
4. anything that aggregates *across tokens* — wallet reputation, creator history, market regime —
   must respect the resolution rule: a token's outcome is only usable one hour after **its own**
   snapshot. That rule, and what happens when you break it, is worked through on the feature
   engineering page.

## Universe

A token is included only if all of the following hold:

1. **≥100 executed trades** before the snapshot (curve + first 60s combined, `failed == 0`) — no dead launches
2. **≤30 days old** at migration, and its creation record exists — so its curve history is complete
3. its pool is **quoted in SOL**
4. **≥60 SOL** actually placed into the pool at migration
5. not flagged as a manipulated launch (`mayhem_mode = 0`)

Rules 3–5 exist because raw pump.fun data contains many "migrations" that create essentially empty pools: the curve completes with almost no SOL in it, so a few dust trades print enormous multiples that could never have been sold into. Left in, roughly a third of the universe would be untradeable noise and the rate of 5x events would look nearly double what it truly is.

## Definitions used by the metric

- **entry** — price of the last trade at or before `migration + 60s`
- **max_x** — sustained maximum over `(snapshot, snapshot + 1h]`, after discarding the top `max(1%, 1)` prints
- **final_x** — price of the last trade of that window, divided by entry
- prices come from the **pool's effective reserves after each trade** (`quote + virtual_quote_reserves` over `base`), not from the ratio of a single swap's amounts

## Fair play

Test tokens are real, and their outcomes exist on-chain. Looking them up defeats the exercise — see the Rules page.

## Columns that used to be in `train.csv` / `test.csv`

Until 2026-10-01 the two files carried a few helper columns. None of them was raw data — each is
one line over the tapes, and that is where they belong:

| old column | how to get it |
|---|---|
| `day` | `pd.to_datetime(mt, unit='s').dt.strftime('%Y-%m-%d')` |
| `pre_failed` | rows of the curve tape with `failed != 0`, per `mint` |
| `pre_total` | rows of the curve tape with `failed == 0`, plus rows of the AMM tape with `new_price > 0`, per `mint` |
| `entry` | `new_price` of the token's last AMM row (file order), divided by 1000 |
| `finalx` | renamed to `final_x` |
| `win`, `pnl_take` | `max_x >= 5`, and the payoff at `tp = 5` from the Evaluation formula |

Notebooks that were already in the league when the files changed received a short compatibility
cell that rebuilds exactly these columns, so they keep producing the same numbers.

## Changelog

- **2026-10-21 — AMM price now from the pool's effective reserves** (decided 2026-10-20; in the data from the update that carries test day 2026-10-20). `new_price` on the AMM tape,
  the entry price and therefore `max_x` / `final_x` are computed as
  `(pool_quote_token_reserves_after + virtual_quote_reserves) / pool_base_token_reserves_after`
  instead of the raw vault ratio. PumpSwap prices every swap on the effective reserves (vault plus
  the pool's virtual quote reserves), so the old ratio was a few percent below the price a trade
  actually executes at — and, because the virtual part is largest right after migration, the old
  `max_x` was a few percent too generous (on one test day 9 of 34 tokens counted as reaching 5x did
  not under the executable price). All days of the tape and all labels in `train.csv` and
  `train_archive.csv` are rebuilt on the new price; the raw reserve columns are unchanged, so the
  old price is still `pool_quote_token_reserves_after / pool_base_token_reserves_after` if you need
  it. The curve tape is not affected. Standings from 2026-10-20 on are scored on the new price;
  earlier rows in `ranking_history.csv` stay as they were.

- **2026-10-15 — `ranking_history.csv` added:** the league table for every test day, same columns
  as on the Overview page plus `test_day`. Refreshed with each daily update.

- **2026-10-14 — `train_archive.csv` added:** `mint, mt, max_x, final_x` for the tokens between the
  start of the tape (2026-08-21) and the first day of the current training window, for local
  validation on old days. Requested by a participant. Nothing else changed; notebooks that do not
  read the file are unaffected.

- **2026-10-01 — `train.csv` and `test.csv` hold only the token list and the answers:**
  `mint, mt, max_x, final_x` and `mint, mt`. The helper columns (`pre_total`, `pre_failed`, `entry`,
  `day`, `win`, `pnl_take`) are gone and `finalx` is now `final_x`; see the table above.

- **2026-10-01 — trade order corrected.** Trades inside the same second used to be ordered by
  transaction index only, ignoring the slot. They are now in chain order (slot, transaction, swap),
  verified by the pool-reserve chain. Consequences: the price at the snapshot — and therefore
  `entry`, `max_x` and `final_x` — moved for roughly half of the tokens, by more than 1% for about
  one in six; no token crossed the 5x line on the day we compared. `entry` and the pre-snapshot
  trade count can be reproduced exactly from the tape you receive. All days of the tape were rebuilt.
- **2026-10-01 — several swaps in one transaction are all kept.** Before, only one row per
  transaction survived (an arbitrary one), which silently dropped real trades — about 0.2% of AMM
  rows. Now only exact duplicate rows are removed. `(signature, tx_idx)` is therefore no longer
  unique on the AMM tape; see "Duplicates, and several swaps in one transaction" above. A few more
  tokens per day pass the 100-trade threshold.
- **2026-10-01 — `direction`, `sol`, `tok` on the AMM tape are normalised to the token.** No row
  changed: every pool in this universe already has the token as base.
- **2026-10-01 — automatic leak checks before every data update:** no test answers anywhere in the
  files, no tape row after the snapshot, the two-hour gap between train and test, every train label
  resolved before the test day starts.
- **2026-09-28 — the tape starts on 2026-08-21 and only grows;** old days are no longer removed.

  