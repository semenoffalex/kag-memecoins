AI-assisted start  # For the AI bros

You run Claude Code, Cursor, Codex, ChatGPT — and you have never opened a parquet file, do not know
what a bonding curve is, and are not planning to learn. Good. This competition is built so that is
enough. Hammering at it with an AI is not frowned upon here — it is the intended way to play, and
half of the top entries will be made exactly like that. Nobody will ask whether you wrote the code
yourself. The notebook runs, the money is real, the rest is noise.

## Four things to hand your assistant

1. **Your Kaggle API key** — or just where it lives. Kaggle → your avatar → *Settings* → *API* →
   *Create New Token*. That downloads `kaggle.json`. Give the assistant the file, or tell it the
   path; it knows what to do with it (it puts it in `~/.kaggle/` and installs the `kaggle` CLI).
   Join the competition first (the *Join* button, accept the rules) — the key is useless before that.
2. **The competition link:** https://www.kaggle.com/competitions/memecoins-pump-or-dump — the
   assistant can read the Overview, Data, Evaluation and Rules pages from there. If yours cannot
   browse, paste them; they are long, that is on purpose.
3. **The prompt below.** One message; the result comes back on its own.
4. **Three open solutions by league participants** — hand the assistant these links as worked
   examples of what actually scores on this data (digests and the authors' comments are in the chat,
   see "Open solutions from the league" on the Overview tab):
   https://www.kaggle.com/code/parrotexplorator/pump-or-dump-solution-by-viktorparamonov-v11 ·
   https://www.kaggle.com/code/parrotexplorator/pump-or-dump-solution-by-emoslut-league-v6 ·
   https://www.kaggle.com/code/parrotexplorator/pump-or-dump-solution-by-petro-s-v1

Working on Kaggle itself is the other route: *Code → New Notebook*, attach this competition, and the
data is already mounted at `/kaggle/input/competitions/memecoins-pump-or-dump`. No key, no download.
Pasting the assistant's code into a Kaggle notebook and pressing *Run All* is a perfectly fine loop.

## The prompt

One message. Paste it as is, with your key path filled in, and let it run.

```
I am entering this Kaggle competition and you are doing the work:
https://www.kaggle.com/competitions/memecoins-pump-or-dump
My Kaggle API key is at <path to kaggle.json>. I have already joined the competition.

1. Read the Overview, Data, Evaluation, Rules and Feature engineering pages. Then tell me,
   in ten lines: what one row of train.csv is, what number we submit per token, how that
   number turns into a score, and what gets a solution disqualified. Wait for my "ok".

2. Then download the data (kaggle competitions download -c memecoins-pump-or-dump),
   take the notebook "Pump or Dump 1 — Minimal submission" from the Code tab as the base, and build a baseline
   that should not lose money. Also read these three open solutions by league participants and
   borrow what makes sense — features that use only pre-snapshot data, and a trading rule based
   on expected PnL:
   https://www.kaggle.com/code/parrotexplorator/pump-or-dump-solution-by-viktorparamonov-v11
   https://www.kaggle.com/code/parrotexplorator/pump-or-dump-solution-by-emoslut-league-v6
   https://www.kaggle.com/code/parrotexplorator/pump-or-dump-solution-by-petro-s-v1
   Code rules, non-negotiable:
   - read parquet one day at a time with columns=[...]; the whole tape does not fit in memory;
   - on the curve tape keep only failed == 0;
   - train inside the notebook, CPU only, no internet, no pre-trained weights;
   - any feature that aggregates across tokens must respect the one-hour resolution rule
     from the Feature engineering page;
   - write submission.csv with columns mint, tp — one row per test token, tp = 0 to skip.

3. Before predicting on test, run an honest walk-forward check: train on earlier days, score
   each of the last seven training days one at a time with the exact PnL rule from the
   Evaluation page, and show me the table. If most days are below zero, say so and try a
   more conservative rule before showing me anything else.

4. Give me the finished .ipynb, submit submission.csv to the competition with my key
   (kaggle competitions submit -c memecoins-pump-or-dump -f submission.csv -m "baseline"),
   and tell me exactly what to send to the Telegram bot and how.
```

What comes back is a notebook that runs, a walk-forward table, a leaderboard entry and the
file to send to the bot. One of the three open solutions above — Petro S's, among the best in the
league by total PnL — was produced from exactly this prompt, unchanged, in a single session. Send it: the bot is the run that counts, and it re-runs your notebook
on every new day by itself.

If the assistant answers step 1 with "predict `max_x`" and nothing about what to do with the
prediction, it has not understood the game — the submission is a *sell target*, `0` means do not
buy. If it plans to look tokens up online, send it back to the Rules page. That is the only part
worth reading carefully; the rest you can skim.

## After the first result

Every next message is the same one:

```
Next iteration. Before showing code, answer: could the new feature know anything that was only
visible after the token's snapshot? Did it make money on each of the last seven days, one day
at a time? Is it still better than tp = 0 for everything, which scores exactly 0?
```

Keep sending versions to the bot; `/use` picks which one is ranked. When something breaks that
neither of you can explain, ask in the bot chat — "why did my run fail" is a normal message there.

## What the assistant gets wrong the first time

- Loads every day at once and dies. Per-day, per-column reading is in the starters for a reason.
- Forgets `failed == 0` and counts reverted transactions as trades.
- Treats `direction` on the AMM tape as buy/sell; it is relative to `base_token`, which is not
  always the coin. Use the normalised `sol` / `tok` columns.
- Uses `max_x` from other tokens as a feature without the one-hour rule. That is the leak the
  Rules page is about.
- Builds a great classifier and no trading rule. The score is money; the Evaluation page shows how
  a prediction becomes `tp`.
  