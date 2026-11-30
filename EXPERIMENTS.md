# EXPERIMENTS

## Scored Kaggle Submissions

| ref | rule | sandbox day | buys | public score |
|---|---|---|---|---|
| 58245037 | no-reputation LightGBM, one test buy (the file on Kaggle; not the later reputation notebook) | 2026-11-10 | 1 | +1.70 |
| 58250206 | CatBoost 80 trees depth 4, same features, margin 0.35, level 3 only | 2026-11-10 | 7-day walk sum +1.9 | -2.00 |
| 58250742 | Lopez de Prado pass: fractional diff d=0.4, meta-label = sign of contest PnL, bet size m=2*Phi(z)-1 with m>=0.15, LightGBM, levels 3/5/7 | 2026-11-10 | n/a | +1.24 |
| 58255065 | CatBoost meta-model fit on all labeled days | 2026-11-10 | 0 (tp=0 on all 385 test tokens) | 0.00 |
| 58284923 | no reputation, level 3, margin 0.35 | 2026-11-11 (438 tokens) | 0 | 0.00 |
| 58284920 | no reputation, levels 3/5/7, margin 0.15 | 2026-11-11 | 5 | +2.40 |
| 58284919 | legal lagged reputation, level 3, margin 0.35 | 2026-11-11 | 1 | +1.70 |
| 58284913 | snapshot meta-model, gate 0.15 | 2026-11-11 | 3 | -3.00 |
| 58314846 | no-reputation grid levels 3/5/7 margin 0.15, refit | 2026-11-12 (393 tokens) | 3 (two tp=5, one tp=7) | -3.00 |
| 58315104 | same grid with reputation from current train.csv only | 2026-11-12 | 10 (six 3, three 5, one 7) | -7.30 |
| 58315216 | level 3 margin 0.35, no reputation | 2026-11-12 | 0 | 0.00 |
| 58315218 | level 3 margin 0.35, with reputation | 2026-11-12 | 1 (miss) | -1.00 |
| 58316533 | level 3 margin 0.35, reputation from train_archive.csv plus current 30 days, 1h embargo | 2026-11-12 | 4 all tp=3 | +1.40 |
| 58444441 | level 3 margin 0.35, archive reputation, refit | 2026-11-15 (222 tokens) | 0 | 0.00 |
| 58444443 | levels 3/5/7 margin 0.15, same archive reputation | 2026-11-15 | 6 (one 3, two 5, three 7) | -3.30 |
| 58444445 | rule of 58444441 then first K by migration time with K=0 fixed before test | 2026-11-15 | 0 | 0.00 |
| 58444581 | ranking_history.csv day switch on own PnL; history had no completed row for semenoffalex so did not skip; base = level 3 margin 0.35 archive reputation | 2026-11-15 | 0 | 0.00 |
| 58774202 | same-day earlier-tape features added to the archive L3 m0.35 rule | 2026-11-22 (202 tokens) | 1 (mint ox1KRrtxNHGk9dXtzsb1yuWbZoAYJbSPye7Hfdepump, tp=3, EV 0.573) | -1.00 |
| 59123753 | freeze ensemble kaggle_nb/kaggle_freeze.py preset ens_L5_h14d_m20 max_buys=2, kernel v5 | 2026-11-28 (345 tokens) | 0 | 0.00 |
| 59124239 | L3 margin 0.35 archive+30d reputation, 1h embargo, no same-day tapes | 2026-11-28 | 0 | 0.00 |
| 59124242 | that L3 archive rule then first qualifying buy by mt, K=1 | 2026-11-28 | 0 | 0.00 |
| 59124247 | L3/5/7 margin 0.15 archive reputation | 2026-11-28 | 7 | -4.16503 |
| 59124250 | freeze ensemble, daily cap unset | 2026-11-28 | 0 | 0.00 |

Note: earlier same-day uploads 58284603, 58284607, 58284609, 58284612 were rejected (local test.csv still 385 rows; Kaggle expected 438). Not scored.

## Local Runs Measured and Not Submitted

| ref | rule | sandbox day | buys | public score |
|---|---|---|---|---|
| local 2026-11-18 refit | same 12 Nov +1.40 rule: L3 margin 0.35 archive+30d reputation | 2026-11-17 (324 tokens) | 2 both tp=3 (7Bmjaz6uVaizR4VHdeXSctroEPuGHhEP3LkA3jH2pump EV 1.076, F24ocQ6c7TJ8DE8vH1rjWuuFCqcTAggwmNfgf1sepump EV 0.377) | n/a |
| local 2026-11-23 counterfactual | same buy as 58774202 without the new same-day columns | 2026-11-22 | 1 same mint, EV 0.373 | n/a |

Features raised EV and changed no test decision.

### Other Measured Local (walk sums, not public)

| ref | rule | sandbox day | buys | walk score |
|---|---|---|---|---|
| n/a | reputation L3 m0.35 7-day walk | n/a | 9 | -6.3 (3 of 7 days negative) |
| n/a | volume-weighted first-minute AMM SOL from wallets with lagged history | n/a | n/a | -4.3 (3 negative days) |
| n/a | first-minute 0-15/15-30/30-60 shape | n/a | n/a | -3.2 (narrowest, 4 negative days) |
| n/a | failed curve trades and wallet concentration | n/a | n/a | -4.9 (3 negative days) |
| n/a | lagged yesterday hit-rate as margin multiplier, L3 m0.35 | n/a | n/a | -8.6 (3 negative days) |
| n/a | Random Forest 80 trees max 15 leaves, m0.15 levels 3/5/7 | n/a | n/a | -2.9 (one negative day 2026-11-04 -5.0) |
| n/a | meta-label RF vs LGBM +6.6 setup: RF | n/a | n/a | -0.3 |
| n/a | meta-label RF vs LGBM +6.6 setup: CatBoost | n/a | n/a | -1.0 |
| n/a | combined log volume, buy share, vw wallet_hit3, creator sell, hour*wallet_hit3, ffd on wallet_hit3, isotonic | n/a | n/a | -0.8 (wallet-counter bug) |
| n/a | single-lever vw shrunk wallet_hit3 on +6.6 setup | n/a | n/a | -1.9 (two negative days; feature nonzero 9439/13291 rows) |
| n/a | drop level 7 from +6.6: L3+5 | n/a | n/a | +0.28 (3 negative days) |
| n/a | drop level 7 from +6.6: L3 only | n/a | n/a | -0.16 |
| n/a | five-input meta-model | n/a | n/a | -6.9 (two negative days) |
| n/a | 30-day unchanged meta-model 12 Oct-9 Nov | n/a | 84 | +6.11 (15 negative days); without best day +0.01; three seeds without best buy signed -/+/- |
| n/a | bonding-curve paper extras on meta, 30 days: LGBM | n/a | n/a | -0.09 overall, -5.97 last 7 days |
| n/a | bonding-curve paper extras on meta, 30 days: RF | n/a | n/a | +0.43 |
| n/a | bonding-curve paper extras on meta, 30 days: CatBoost | n/a | n/a | +1.60; none positive without best day |
| n/a | extra price/count/time-gap features, 30 days: LGBM | n/a | n/a | -20.53 |
| n/a | extra price/count/time-gap features, 30 days: RF | n/a | n/a | -1.94 |
| n/a | extra price/count/time-gap features, 30 days: CatBoost | n/a | n/a | -4.99 without best day |
| n/a | computable MELT features, 30 days: LGBM | n/a | n/a | +0.01 |
| n/a | computable MELT features, 30 days: RF | n/a | n/a | +1.47 |
| n/a | computable MELT features, 30 days: CatBoost | n/a | n/a | +4.10; +0.40 without best day/trade, last week 0 |
| n/a | graduation-contest tape groups added to original meta, 30 days: LGBM | n/a | n/a | -26.28 |
| n/a | graduation-contest tape groups added to original meta, 30 days: RF | n/a | n/a | -0.81 |
| n/a | graduation-contest tape groups added to original meta, 30 days: CatBoost | n/a | n/a | +6.82 (0 negative days, last seven days 0 buys) |
| n/a | unsent file grid-archive-2026-11-12.csv: archive reputation on L3/5/7 | n/a | 10 | n/a (not uploaded) |

Note: almost all of +6.6 is 2026-11-03 +5.7 on one L7 buy mint zu7dsbueeKr4f8hTEPFruCWP1BJXNBqcT2UvqXDpump 11.7x.

## Notes

- Public +1.70 from 58245037 is one 10 Nov sandbox trade.
- +2.40 from 58284920 is 11 Nov only.
- Freeze ensemble 7903e6e with max_buys=2 was later scored 59123753 at 0.00 on 28 Nov.
- Selected freeze notebook was not changed by these experiments.
- baseline.ipynb and root submission.csv were not the scored freeze payload.
