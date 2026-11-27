"""pipeline/eval_cat_blend.py — evaluate catclf blend on saved OOF predictions."""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

OUT = "pipeline/out"
df = pd.read_parquet(f"{OUT}/oof_preds.parquet")
df = df.sort_values(["mint", "mt", "day"]).reset_index(drop=True)

days = sorted(df["day"].unique())
eval_days = days[14:]
eval_mask = df["day"].isin(eval_days)
df_e = df[eval_mask].copy()

# --- 1. Causal 14-day rolling Isotonic Huber ---
h_iso = {k: np.zeros(len(df_e)) for k in (3, 4, 5)}
for idx, d in enumerate(eval_days):
    prior = days[idx - 14: idx]
    prior_mask = df["day"].isin(prior)
    for k in (3, 4, 5):
        sub = df[prior_mask & (df["max_x"] < k)]
        if len(sub) < 2:
            continue
        X = sub["h_huber_{}".format(k)].values.reshape(-1, 1)
        y = np.clip(sub["final_x"].values - 1.3, -1.0, float(k) - 1.3)
        iso = IsotonicRegression(y_min=-1.0, y_max=float(k) - 1.3, out_of_bounds="clip")
        iso.fit(X, y)
        dm = df_e["day"] == d
        h_iso[k][dm.values] = iso.transform(df_e.loc[dm, "h_huber_{}".format(k)].values.reshape(-1, 1))

for k in (3, 4, 5):
    df_e["h_iso_{}".format(k)] = h_iso[k]

# --- Precompute per-day arrays ---
day_order = df_e["day"].unique()
n_days = len(day_order)
day_idx = {d: i for i, d in enumerate(day_order)}

cols = ["p_lgbm_3", "p_lgbm_4", "p_lgbm_5",
        "p_catclf_3", "p_catclf_4", "p_catclf_5",
        "h_const_3", "h_const_4", "h_const_5",
        "h_huber_3", "h_huber_4", "h_huber_5",
        "h_iso_3", "h_iso_4", "h_iso_5",
        "max_x", "final_x"]
A = df_e[cols].values
tp = df_e["max_x"].values
fx = df_e["final_x"].values

# --- 2. Sweep ---
results = []
for w in [1.0, 0.7, 0.5, 0.3, 0.0]:
    for miss in ["const", "huber", "huber_iso"]:
        for grid in [[3, 4], [3, 4, 5]]:
            for margin in [0.10, 0.15, 0.20, 0.25, 0.30]:
                # Build P matrix (n_days x n_tokens)
                P = np.zeros((n_days, len(df_e)))
                for j, k in enumerate(grid):
                    p_l = A[:, j]
                    p_c = A[:, 3 + j]
                    p = w * p_l + (1 - w) * p_c
                    # monotonic accumulate along token axis within each day
                    for di, d in enumerate(day_order):
                        mask = df_e["day"] == d
                        idxs = np.where(mask)[0]
                        vals = p[idxs]
                        cummin = np.minimum.accumulate(vals)
                        P[di, idxs] = cummin

                # Build EV matrix (n_days x n_tokens): expected value per token
                EV = np.zeros((n_days, len(df_e)))
                for j, k in enumerate(grid):
                    p_l = A[:, j]
                    p_c = A[:, 3 + j]
                    p = w * p_l + (1 - w) * p_c
                    # EV = p * (k - 1.3) - miss_cost
                    miss_col = {"const": "h_const_{}".format(k),
                                "huber": "h_huber_{}".format(k),
                                "huber_iso": "h_iso_{}".format(k)}[miss]
                    mi = cols.index(miss_col)
                    miss_cost = A[:, mi]
                    ev = p * (float(k) - 1.3) - miss_cost
                    for di, d in enumerate(day_order):
                        mask = df_e["day"] == d
                        idxs = np.where(mask)[0]
                        EV[di, idxs] = ev[idxs]

                # Vectorized TP & PnL computation
                best_j = EV.argmax(axis=1)
                best_ev = EV[np.arange(n_days), best_j]
                # Map best_j back to token index within each day
                # For each day, best_j gives the column index in the full n_tokens space
                # We need the actual token index: best_j is already the column index
                # tp for the best token per day
                ks = np.zeros(n_days)
                for di, d in enumerate(day_order):
                    mask = df_e["day"] == d
                    idxs = np.where(mask)[0]
                    bj = best_j[di]
                    if bj < len(idxs):
                        ks[di] = tp[idxs[bj]]
                    else:
                        ks[di] = 0.0

                # tp = max_x of the best token per day (0 if no buy)
                tp_best = np.where(best_ev > margin, ks, 0.0)

                # pnl per day: if no buy -> 0; if max_x >= tp -> tp - 1.3; else max(final_x - 1.3, -1.0)
                # We need max_x and final_x of the best token per day
                max_x_best = np.zeros(n_days)
                final_x_best = np.zeros(n_days)
                for di, d in enumerate(day_order):
                    mask = df_e["day"] == d
                    idxs = np.where(mask)[0]
                    bj = best_j[di]
                    if bj < len(idxs):
                        max_x_best[di] = tp[idxs[bj]]
                        final_x_best[di] = fx[idxs[bj]]
                    else:
                        max_x_best[di] = 0.0
                        final_x_best[di] = 0.0

                pnl = np.where(tp_best == 0, 0.0,
                               np.where(max_x_best >= tp_best,
                                        tp_best - 1.3,
                                        np.maximum(final_x_best - 1.3, -1.0)))

                # Per-day pnl
                day_pnl = pnl
                buys = int((tp_best > 0).sum())
                hit = float((pnl[tp_best > 0] > 0).mean()) if (tp_best > 0).any() else 0.0

                # no_top1_tok: bought tokens where max_x is not the top-1 for that day
                no_top1_tok = 0
                no_top1_day = 0
                for di, d in enumerate(day_order):
                    mask = df_e["day"] == d
                    idxs = np.where(mask)[0]
                    if len(idxs) == 0:
                        continue
                    top1 = idxs[np.argmax(tp[idxs])]
                    bj = best_j[di]
                    if tp_best[di] > 0 and bj < len(idxs):
                        bought_tok = idxs[bj]
                        if bought_tok != top1:
                            no_top1_tok += 1
                            no_top1_day += 1

                # 14-day rolling sums
                r14 = np.array([day_pnl[max(0, i - 13): i + 1].sum() for i in range(n_days)])
                r14_mean = float(r14.mean())
                r14_med = float(np.median(r14))
                r14_min = float(r14.min())
                r14_pct_pos = float((r14 > 0).mean())
                last14 = float(day_pnl[-14:].sum())
                results.append({
                    "w_lgbm": w, "miss": miss, "grid": str(grid), "margin": margin,
                    "total_pnl": float(day_pnl.sum()), "buys": buys, "hit_rate": hit,
                    "no_top1_tok": no_top1_tok, "no_top1_day": no_top1_day,
                    "r14_mean": r14_mean, "r14_med": r14_med, "r14_min": r14_min,
                    "r14_pct_pos": r14_pct_pos, "last14_pnl": last14,
                })

res = pd.DataFrame(results)

# --- 5. Print ---
filtered = res[(res["buys"] >= 15) & (res["no_top1_tok"] > 0)].sort_values("r14_mean", ascending=False)
print("=== Top 20 configs (by r14_mean, buys>=15, no_top1_tok>0) ===")
print(filtered.head(20).to_string(index=False))

focus = res[
    ((res["grid"] == "[3, 4, 5]") & (res["miss"] == "huber_iso") & (res["margin"].isin([0.25, 0.20]))) |
    ((res["grid"] == "[3, 4, 5]") & (res["miss"] == "const") & (res["margin"] == 0.15))
].sort_values(["margin", "miss", "w_lgbm"])
print("\n=== Focused comparison ===")
print(focus.to_string(index=False))

# --- 6. Save ---
res.to_csv(f"{OUT}/catclf_blend_sweep.csv", index=False)
print(f"\nSaved {len(res)} rows to {OUT}/catclf_blend_sweep.csv")
