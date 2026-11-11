feature-engineering  # Feature engineering — where the signal actually lives

The raw tape is deliberately not pre-engineered. Everything below is domain knowledge about how
pump.fun launches behave; turning it into columns is the work.

None of this is a recipe that wins. It is a map of where the signal plausibly lives — what you
build from it is the competition.

---

## What you are looking at

A token's life before your decision point has two phases, and they say different things.

**The bonding curve** — hours or days of trading against a fixed price formula. This is the
audition: who showed up, how fast, and whether they stayed.

**The first 60 seconds on the AMM** — the debut. Real price discovery starts, and the crowd
either arrives or does not. Sixty seconds is short, but it is the densest, most informative
stretch of the token's life.

---

## 1. The launch itself

`pumpfun_token_creation.csv` describes how the coin was born, and birth conditions matter.

- **`bundle_size`, `bundled_buys`, `bundled_buys_count`** — a *bundle* is several transactions
  submitted together so they land in the same block. A launch where the creator's own buys are
  bundled with the mint means the creator took a position before anyone else could react. Small
  bundles are routine; large coordinated ones say the float was captured early.
- **`dev_balance`** — the creator wallet's SOL balance (in lamports) right before the creation
  transaction. It says how funded the deployer was: a wallet topped up with exactly the launch
  cost looks different from one holding hundreds of SOL. It is not the creator's token holding —
  that is the bundled buy, in `bundled_buys`.
- **age at migration** (`mt − created_ts`) — a coin that took three days to fill its curve
  attracted a slow trickle; one that filled in twenty minutes was a frenzy. Very different animals.
- **`creator`** — see the wallet section below; do not feed the raw address to a model.

## 2. The bonding-curve phase

The curve tape (`day_*_pumpfun_all_swaps.parquet`) is a complete record of who bought in and when —
and, since it also carries the attempts that reverted (`failed = 1`), of who *tried to*. Filter
`failed == 0` for anything that counts trades or volume; the failed rows are a separate signal (see
below).

Worth building:

- **Failed attempts.** Rows of the curve tape with `failed != 0` are reverted transactions before the
  snapshot; the tape has each of them with `direction`, `signing_wallet`, `min_amount_out` /
  `max_amount_in` and the fee fields, while the amounts and reserves are zero. A curve where half the
  buys bounced is a crowded one — demand that did not fit, slippage set too tight, bots colliding.
  Whether that predicts anything is an open question; it was not available in the previous dataset.
- **Filling speed and its shape.** Time from first trade to migration; the fraction of the curve
  bought in the last 10 minutes. A curve completed in a final burst is a different setup from one
  filled steadily.
- **Participation width.** Unique wallets, trades per wallet. Twenty wallets buying once each is
  not the same as one wallet buying twenty times.
- **Concentration.** Share of curve volume from the largest wallet, top-3 share, Gini or HHI over
  per-wallet volume. Concentrated buying means a small group decides what happens next.
- **Selling into the curve.** The curve is bidirectional. Wallets that bought early and sold
  *before* migration are voting with their feet — and they are the ones who knew earliest.
- **Round-trips.** Wallets that both bought and sold within the curve phase: flippers, not holders.

## 3. The first 60 seconds — the richest ground

Split the minute rather than aggregating it flat. The `0–15 / 15–30 / 30–60` split in the starter
exists because the *shape* of the first minute matters more than its total.

- **Momentum between sub-windows.** Volume in 30–60s divided by volume in 0–15s. Accelerating
  interest and a fading spike look identical in the total and opposite in the ratio.
- **Buy pressure.** Share of volume that is buying, per sub-window. Careful with `direction` —
  see the trap below.
- **Concentration again, but faster.** Top-wallet share, Gini, HHI within the minute. One wallet
  doing most of the volume in the first minute is often the same wallet that will exit into your
  position.
- **Round-trip wallets in the minute.** Someone who bought and fully sold inside sixty seconds
  was never a holder — they were working the open.
- **Pool depth and its path.** `pool_*_reserves_after` gives you the depth around each trade.
  Depth that grows through the minute means money staying in; depth that flattens means the
  inflow already stopped.
- **Price path within the minute.** First, last, max, min, and the drawdown from the intra-minute
  peak. A token already 40% off its first-minute high is telling you something.
- **Slot clustering.** Trades sharing a slot arrived together — bots and bundles. The share of
  volume landing in clustered slots separates organic arrival from machinery.
- **`fee_payer` vs `signing_wallet`.** When they differ, something is paying for someone else's
  transactions — a bot operator funding wallets. Often a stronger tell than the trade itself.

## 4. Wallet and creator identity

The most tempting direction, and the one with the sharpest edge to cut yourself on.

Never feed a raw wallet or creator address to a model — it is a high-cardinality identifier and
will simply be memorised. Turn identity into **statistics over resolved history**:

- how many prior tokens this creator launched, and how they turned out
- what fraction of the early buyers have a history of arriving in tokens that later ran

**The timing rule is absolute here.** A token's outcome is only known one hour after *its own*
snapshot. A token that migrated twenty minutes ago has not resolved yet — using it is looking
into the future. "Earlier" is not enough; it must be **earlier by at least the label window**.

```python
# for token i, count only prior tokens whose own hour has already elapsed
usable = prior[prior.mt <= row.mt - 3600]
```

And keep such counts strictly cumulative — computed over rows already visible at the decision
moment, never over the whole file. See the Rules page; this is the mistake that caught most of
the top teams in the closest comparable competition.

## 5. The leak that actually catches people

Looking up outcomes on-chain is the obvious cheat, and it is banned above. But in the closest
comparable competition the thing that actually tripped up **most of the top-10 teams** was
subtler and entirely accidental: **features computed globally across the whole dataset.**

The classic example is a per-creator token count. If you compute "how many tokens has this
creator launched" over the *entire* file, the number for an early token already reflects
launches that happened later. A creator whose coin succeeded attracts imitators *afterwards*,
so a global count quietly encodes the future. The same applies to:

- any `groupby(...).transform(...)` over train and test together
- frequency encodings and TF-IDF over all token names or symbols
- rolling or expanding windows that are not strictly backward-looking
- normalizing a feature by a statistic of the whole dataset

**The rule of thumb: a feature for token X must not change if you delete the tokens that
migrated after it from the file.** Earlier tokens may enter — cumulatively, as of X's decision
time. If deleting later rows moves the value, the feature is looking forwards in time.

Make such features safe by computing them cumulatively: only from rows that were already
resolved at the moment of the decision. And remember the timing rule from above — a token
that migrated 20 minutes earlier has not resolved yet, so it does not count either.

This is not a technicality. In that competition the host made the top teams strip these
features and re-scored: the leaderboard barely moved. The leakage was not buying anyone an
edge — it was just quietly invalidating otherwise good work.

## 6. Traps specific to this data

The Data page has a section on **how these tables were assembled** — the funnel from the creation
table through migrations to the two tapes, the orientation trap in the AMM join, units, duplicates
and price-from-reserves. If you plan to rebuild anything from raw columns, read that first; what
follows here is about the traps that survive into the assembled files.

Four things that will silently corrupt features if you miss them.

**`direction` is relative to `base_token`, not to the memecoin.** On the AMM the pair orientation
varies. When SOL is the base token, `B` means someone is buying *SOL* — that is, **selling** the
coin. Without normalising, your buy/sell features are inverted for part of the pools:

```python
raw_buy   = df.direction.str.upper().str.startswith("B")
WSOL      = "So11111111111111111111111111111111111111112"
token_buy = np.where(df.base_token == WSOL, ~raw_buy, raw_buy)
```

**The two tapes encode direction differently.** Curve trades use `buy`/`sell`; AMM trades use
`B`/`S`. Comparing against `"buy"` on the AMM silently yields zero buys.

**Price comes from pool reserves, not from trade amounts.** The ratio of a single swap's amounts
includes that swap's own slippage and fees. Use `pool_*_reserves_after`. Units: SOL has 9
decimals, the token 6, so the raw reserve ratio is `(SOL per token) × 1000`.

**Duplicates.** The shipped tapes are already de-duplicated — on `(signature, tx_idx, ix_idx)` for
the curve, `(signature, tx_idx)` for the AMM. If you ever rebuild from the raw indexer, do the same
before counting anything, or your trade counts and volumes are inflated.

## 7. Sanity checks worth keeping

- If a feature changes when you delete *other* tokens from the file, it is leaking — there is a
  ready-made detector in the Code tab.
- Never validate with shuffled folds. Split by time, leave a gap.
- Watch the median, not just the mean: the median token ends the hour around `0.06x`, so an
  average dragged up by a couple of survivors is telling you very little.
  