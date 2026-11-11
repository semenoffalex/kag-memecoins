name        content                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       
----------  ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------  
Evaluation  # Evaluation

Your score is **total simulated trading PnL** ù the sum over every token in the test set. Not an average, not an accuracy: the number is what the strategy would have earned.

## Payoff per token

Let `tp` be your submitted level for a token.

**If `tp = 0`** (skip):

```
pnl = 0
```

**If `3 <= tp <= 100`** (buy with that take-profit):

```
pnl = tp - 1 - 0.3                        if the token reached tp within the hour
pnl = max(final_x - 1 - 0.3, -1)          otherwise
```

Where:

- `0.3` is the trading cost (fees plus slippage), charged on every position you take
- `final_x` is the price of the last trade of the hour divided by your entry price
- the `-1` floor means you cannot lose more than the position

**Score** = sum of `pnl` over all test tokens. Higher is better.

## Entry, and what "reached" means

- **Entry price** is the price of the last trade at or before **migration + 60 seconds**. This is your fill; you do not choose it.
- The **evaluation window** is the next **60 minutes** after that snapshot.
- A token **reached** level `tp` if its *sustained* maximum within the window is at least `tp`.

"Sustained" is important. The maximum is computed **after discarding the top `max(1%, 1)` highest-priced trades** of the window. A single printed trade at an absurd price therefore cannot create a level you get paid at ù because in reality you could not have sold into it. If a token has too few trades for that trim to be meaningful, no level is considered reachable and the position is carried to the end of the hour.

## Worked examples

A token whose sustained maximum is `10x` and which ends the hour at `0.5x`:

| your `tp` | what happens | pnl |
|---|---|---|
| `0` | skipped | `0.00` |
| `5` | take-profit fires at 5x | `+3.70` |
| `10` | fires exactly at the top | `+8.70` |
| `20` | never fires, held to end of hour | `-0.80` |

The same token, four different opinions, four very different outcomes. Note the last row: being right that it was a good token but too greedy about the level turned a winner into a loser.

## Submission format

A CSV with one row per test token:

```
mint,tp
8UTzpiqC4EkvgyTyTg8L2MaRKvw4A88N8TAMJpGpump,0
HbC2xRuYvhCRmBxhXp7Wrntn8ALDoSELn1hUNRz9pump,7.5
...
```

- `mint` ù token id, exactly the set of rows in `sample_submission.csv`
- `tp` ù either `0`, or a real number in `[3, 100]`. Fractional values are fine (`7.5` is valid).

Any value outside that set is rejected. `sample_submission.csv` is all zeros and scores exactly `0`.

## A note on what to optimize

Because the probability of reaching a level enters the payoff directly, **calibration matters more than ranking here**. A model that sorts tokens well but is badly miscalibrated will still pick bad levels: the expected value of a level is `P(reach) * (tp - 1.3) + (1 - P(reach)) * E[held to the end]`, and a distorted `P` distorts the choice. Ranking metrics like AUC can look fine while your levels are systematically wrong.

---

# How the competition runs

## What you are actually submitting

This is the part that differs most from an ordinary Kaggle competition, so it is worth reading
twice.

**You are not submitting a trained model. You are submitting a training pipeline.**

Your notebook is run from scratch on every rotation. Each time it must:

1. read the data that is currently attached ù the labelled history (`train.csv` for the last 30 days, `train_archive.csv` for every earlier day), one day to predict
2. **train its model from that history, inside the run**
3. produce `submission.csv`

A pre-trained model is not allowed. No embedded weights, no pickled estimators, no coefficients
pasted in as literals, nothing that skips step 2. If your notebook would still work with the
training data swapped for a different window, it is correct. If it would produce the same
predictions regardless of the training data, it is not.

The reason is simple: this market changes. A model fitted once to July would quietly rot. What
is being ranked here is a **framework that can digest any 30 + 1 window and come out with a
sensible strategy** ù that is the skill worth measuring, and the only one that survives contact
with a live market.

## The window slides

Every day a new day of migrations is added and the window moves forward by one day. `train.csv`
always holds the last 30 days; the labels for every earlier day since 2026-08-21 are in
`train_archive.csv`, and that file grows by one day with every update. Your notebook may train on
`train.csv` alone or on both files ù the choice is yours. What never changes: **one day of scoring,
and a model fitted inside the run.**

The last two hours before the test day are excluded from training: a token's label is formed by
the hour after its snapshot, so tokens that migrated just before midnight would carry the test
day's market into the training labels. `train.csv` is built without them ù the gap is in the data,
not in your code, and there is nothing for you to do about it.

## Two places this runs

**The league bot ù this is the main channel.**

Submit your notebook to the bot once. After that you do nothing: every day the bot re-runs your
ranked version against the new window and updates the standings. There is no need to resubmit
every day. You only send a new file when you actually want to change your solution.

Two details worth knowing. First, a version counts only for test days that **started after it was
uploaded** (day boundary 00:00 UTC): while you were uploading, part of "yesterday" already existed
on-chain, so yesterday can never be your scored day. A new upload therefore shows up in the table
with a lag of about two days. Second, by default the ranked version is your latest eligible one;
if you want to experiment without touching the version that is being tracked, pin it with
`/use vN` ù new uploads still get an immediate trial score, but do not replace it.

And you can always see what your notebook actually did in an official run: send `/takes YYYY-MM-DD`
to the bot (or just `/takes` for the latest scored day) and it returns the `submission.csv` your
notebook produced in our rotation that day ù `tp` per token, exactly what was scored. Useful when a
local re-run does not match the standings. `/chart YYYY-MM-DD` draws that same official run as a PnL
chart (plain `/chart` shows your latest trial run on the data window it actually ran on).

**Kaggle ù the sandbox.**

Kaggle does not re-run anything. A submission there is scored once, against the window that was
attached at that moment. When the data is refreshed, your old score refers to an old window, so
if you want a current number you resubmit. Treat the Kaggle leaderboard as a convenient place to
sanity-check a run, not as the standings.

## Final scoring

When the competition closes ù 30 November 2026, 23:59 UTC, the same moment as the freeze ù the
final result is **not** taken from any leaderboard you have been watching. Instead:

1. Submissions are **frozen** ù your ranked notebook is locked in as-is.
2. Then, for **14 consecutive days** (1û14 December), the daily cycle keeps going exactly as during the season: each
   day your frozen notebook is retrained on the data available before the new test day and scored on it.
3. **The final score is the sum of those 14 daily PnLs.** Not an average over the season, not your
   best day, not the public leaderboard. Every one of those days did not exist when you froze.

Because those tokens had not been created when you froze, their outcomes could not be looked up
anywhere, and no amount of leaderboard-tuning helps. What survives is only what generalises.

Two consequences worth planning for:

- **Your notebook must run unattended, on data you have never seen.** Hard-coded token lists,
  per-token overrides, anything assuming a specific test set ù all fail here.
- **Consistency beats a lucky day.** One window decides everything, so a strategy that is
  reliably a little above zero is worth more than one that spikes and collapses.

## Solutions are published

After the competition the submitted notebooks are made public. Anyone can read them, re-run them,
and check that the rules were followed ù including the no-pre-trained-model rule. A solution
found to break the rules is disqualified.

This is deliberate: with public code, correctness is verifiable by everyone rather than taken on
trust.
  
