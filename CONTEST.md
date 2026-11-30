# CONTEST.md

## Competition
Kaggle `memecoins-pump-or-dump`.

## Scoring
- Per token, submission columns: `mint`, `tp`.
- `tp = 0` → skip; `pnl = 0`.
- `tp ∈ [3, 100]` → buy.
- If `max_x` in the next hour reaches `tp`: `pnl = tp - 1 - 0.3`.
- Else: `pnl = max(final_x - 1 - 0.3, -1)`.
- Cost: `0.3`. Floor: `-1`.
- Day score = sum of `pnl` (not an average).

## Embargo
A prior token's outcome may be used only one hour after its own snapshot:
`prior.mt <= row.mt - 3600`.

## Training Constraints
- Notebook must fit inside the run on attached history.
- Internet off.
- No embedded pre-trained weights.
- No pulling a test token's outcome from explorer/RPC/indexer/API.
- Hand-chosen hyperparameters are allowed.

## December Prize
- Prize score = selected notebook rerun on 1–14 December 2026, after the 30 November 2026 23:59 UTC freeze.
- In-contest daily public leaderboard has no prize weight.
- Selected kernel: `semenoffalex/memecoins-lgbm-huber-freeze` (`kaggle_nb/kaggle_freeze.py`, preset `ens_L5_h14d_m20`, `max_buys=2`).
