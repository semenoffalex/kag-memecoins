name   content                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               
-----  ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------  
rules  # Rules

Only the binding requirements are on this page. The reasoning behind them lives on the Overview
and Feature engineering pages.

## 1. Submission format

For every token in the test set, submit one number `tp`:

- `0` ù skip
- any real number in `[3, 100]` ù buy with that take-profit level

Any other value is rejected. The file must have columns `mint` and `tp`, one row per token in
`test.csv`.

## 2. Train inside the run ù no pre-trained models

Your notebook must fit its model during the run, from the data attached at that moment.

Not allowed: weights, coefficients or fitted estimators embedded in the notebook (pickled,
base64-encoded, or pasted in as literal numbers); loading a model from outside the attached data;
any construction that would produce the same predictions regardless of the training data.

Hand-chosen hyperparameters are fine. The line is between configuring a model and shipping one
already fitted.

## 3. Do not look up outcomes

Every test token is a real Solana token whose outcome is recorded on-chain. Retrieving it ù from
an explorer, an RPC node, a public indexer, an API, or any dataset built after the snapshot ù
invalidates the submission.

Notebooks must run with **internet disabled**.

## 4. No information from the future

Features built from earlier tokens are allowed, subject to two constraints:

- **Resolution time.** A token's outcome is known only one hour after *its own* snapshot. A token
  that migrated 20 minutes earlier has not resolved and must not be used.
- **No whole-file statistics.** A feature for token X must not change if the tokens that migrated
  after it are removed from the file. Compute such features cumulatively, from what existed at the
  token's decision time.
- **One token, one decision.** The same holds for the answer itself: each token is decided at its
  own snapshot, from its own data and from the past only. `tp` for token X must not change if the
  tokens that migrated after it are removed from the file. "Buy the best N of the day", a quantile
  or a rank of the test scores, a cap on buys per day, scaling fitted on the test rows ù all of
  these use tokens that migrated later in the day. Fix every threshold from training data before
  the test day is touched.

## 5. CPU only

Solutions run on CPU. No GPU is available for scoring, and notebooks must not require one. The
sandbox gives a run 4 CPU cores, 31 GB of RAM and one hour of wall time (roughly 3.5û4 hours of a
Kaggle CPU kernel); a run that exceeds it scores `0` for that day.

## 6. Publish your notebook on Kaggle

Solutions must be published as Kaggle notebooks. All submitted notebooks become public after the
competition, so any participant can read them, re-run them and verify these rules were followed.

## 7. Submissions

- Format: CSV with columns `mint`, `tp`, matching `sample_submission.csv`.
- A daily submission limit applies on Kaggle.
- To be eligible for prizes you must, before the freeze, (a) send your notebook to the Telegram
  bot at least once and (b) link your Telegram account to your Kaggle account ù the bot gives you a
  code, you make any submission on Kaggle with that code as the description. Unlinked entries are
  scored, in the daily rotations and in the final table, under an anonymous code, but cannot be paid.
- The Kaggle competition closes at the freeze; no submissions, and therefore no linking, are
  possible after it. After the freeze the bot stops accepting new notebooks; whatever you sent last
  keeps running.
- The final standings are decided only on rotations that happen **after** the freeze.
- A run that fails scores `0`. Prizes go to positive official scores only.

The current freeze date, the exact scoring window and the rest of the league mechanics are on the
Overview page ("How this competition is built") ù they are operational settings, not rules, and
may be tuned (see section 11).

## 8. Teams

- Teams are created and merged **on Kaggle**, on the competition's Team tab.
- A team is scored on **one** notebook: the team leader's.
- Every member must have linked their Kaggle account to the bot (`/link`); a team whose leader is
  unlinked is not scored as a team.
- The team size limit (10, Kaggle's default), the leader-change timing and the composition freeze
  are league settings described on the Overview page.

## 9. Prizes and the review window

- The prize fund is **$5,000**, sponsored by Dmitry Dryomov, split across **ten places** ù the
  exact split is in the Prizes section. Community-contribution awards are paid **on top of** it, are
  not fixed in amount, and are awarded at the organisers' discretion during and after the competition.
- Every submitted solution ù each uploaded version, not only the final one ù is published when the competition closes. Submitting is consent to that.
- Prize-winning solutions stay open for a public review window; prizes are paid after it, provided
  no objection is upheld.
- A prize goes to the team as a unit; community-contribution awards follow the individual author.

## 10. Enforcement

Solutions found to break these rules are disqualified. Because every notebook is published,
verification is open to everyone, not only to the organisers.

## 11. Changes during the competition

This format has many moving parts, and some of them will only be understood while it runs. The
organisers may adjust the competition ù its operational details, settings, procedures and the way
awards are handed out ù in response to participant feedback or necessity, at their discretion.
  
