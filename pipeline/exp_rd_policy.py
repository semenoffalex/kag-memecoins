import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

df = pd.read_parquet("pipeline/out/exp_today_oof.parquet")
L5 = np.array([3.0, 3.5, 4.0, 4.5, 5.0])
CAL_DAYS = 14

ens_cols = [f"p_lgbm_ens_{L:.1f}" for L in L5]
et_cols = [f"p_lgbm_et_{L:.1f}" for L in L5]

all_days = sorted(df["day"].astype(str).unique())
eval_days = all_days[CAL_DAYS:]
N_days = len(eval_days)
day_to_i = {d: i for i, d in enumerate(all_days)}
df["di"] = df["day"].astype(str).map(day_to_i)

ev_df = df[df["di"] >= CAL_DAYS].copy()
day_idx = ev_df["di"].to_numpy() - CAL_DAYS

P_all = df[ens_cols].values
et_all = df[et_cols].values
max_x_all = df["max_x"].values
final_x_all = df["final_x"].values
di_all = df["di"].values
n = len(df)

ens_raw = np.minimum.accumulate(P_all, axis=1)
ens_et15 = np.minimum.accumulate(0.85 * P_all + 0.15 * et_all, axis=1)
ens_et25 = np.minimum.accumulate(0.75 * P_all + 0.25 * et_all, axis=1)

H_lgb_raw = df[[f"h_lgb_{L:.1f}" for L in L5]].to_numpy(float)
H_lin_raw = df[[f"h_lin_{L:.1f}" for L in L5]].to_numpy(float)

ens_platt_all = np.zeros_like(P_all)
ens_iso_all = np.zeros_like(P_all)
h_lgb_14d = np.zeros_like(P_all)
h_lgb_all = np.zeros_like(P_all)
h_lin_14d = np.zeros_like(P_all)
h_lin_all = np.zeros_like(P_all)

y_miss_all = np.maximum(final_x_all - 1.3, -1.0)

logit = np.log(np.clip(P_all, 1e-6, 1 - 1e-6) / np.clip(1 - P_all, 1e-6, 1 - 1e-6))

for d in range(CAL_DAYS, len(all_days)):
    for j in range(5):
        tr_all = di_all < d
        tr_14d = (di_all >= d - 14) & (di_all < d)
        te = di_all == d

        lr = LogisticRegression(C=1.0, max_iter=2000)
        lr.fit(logit[tr_all, j].reshape(-1, 1), (max_x_all[tr_all] >= L5[j]).astype(int))
        ens_platt_all[te, j] = lr.predict_proba(logit[te, j].reshape(-1, 1))[:, 1]

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(P_all[tr_all, j], (max_x_all[tr_all] >= L5[j]).astype(float))
        ens_iso_all[te, j] = iso.predict(P_all[te, j])

        m_all = tr_all & (max_x_all < L5[j])
        m_14d = tr_14d & (max_x_all < L5[j])

        iso_lgb_all = IsotonicRegression(y_min=-1.0, y_max=0.0, out_of_bounds="clip")
        iso_lgb_all.fit(H_lgb_raw[m_all, j], y_miss_all[m_all])
        h_lgb_all[te, j] = iso_lgb_all.predict(H_lgb_raw[te, j])

        iso_lgb_14d = IsotonicRegression(y_min=-1.0, y_max=0.0, out_of_bounds="clip")
        iso_lgb_14d.fit(H_lgb_raw[m_14d, j], y_miss_all[m_14d])
        h_lgb_14d[te, j] = iso_lgb_14d.predict(H_lgb_raw[te, j])

        iso_lin_all = IsotonicRegression(y_min=-1.0, y_max=0.0, out_of_bounds="clip")
        iso_lin_all.fit(H_lin_raw[m_all, j], y_miss_all[m_all])
        h_lin_all[te, j] = iso_lin_all.predict(H_lin_raw[te, j])

        iso_lin_14d = IsotonicRegression(y_min=-1.0, y_max=0.0, out_of_bounds="clip")
        iso_lin_14d.fit(H_lin_raw[m_14d, j], y_miss_all[m_14d])
        h_lin_14d[te, j] = iso_lin_14d.predict(H_lin_raw[te, j])

h_blend_14d = 0.5 * h_lgb_14d + 0.5 * h_lin_14d
h_blend_all = 0.5 * h_lgb_all + 0.5 * h_lin_all

ens_raw = np.minimum.accumulate(ens_raw, axis=1)
ens_et15 = np.minimum.accumulate(ens_et15, axis=1)
ens_et25 = np.minimum.accumulate(ens_et25, axis=1)
ens_platt_all = np.minimum.accumulate(ens_platt_all, axis=1)
ens_iso_all = np.minimum.accumulate(ens_iso_all, axis=1)

probs = {"ens_raw": ens_raw, "ens_et15": ens_et15, "ens_et25": ens_et25, "ens_platt_all": ens_platt_all, "ens_iso_all": ens_iso_all}
misses = {"h_lgb_14d": h_lgb_14d, "h_lgb_all": h_lgb_all, "h_lin_14d": h_lin_14d, "h_lin_all": h_lin_all, "h_blend_14d": h_blend_14d, "h_blend_all": h_blend_all}

ev_mask = di_all >= CAL_DAYS
ens_raw = ens_raw[ev_mask]
ens_et15 = ens_et15[ev_mask]
ens_et25 = ens_et25[ev_mask]
ens_platt_all = ens_platt_all[ev_mask]
ens_iso_all = ens_iso_all[ev_mask]
h_lgb_14d = h_lgb_14d[ev_mask]
h_lgb_all = h_lgb_all[ev_mask]
h_lin_14d = h_lin_14d[ev_mask]
h_lin_all = h_lin_all[ev_mask]
h_blend_14d = h_blend_14d[ev_mask]
h_blend_all = h_blend_all[ev_mask]
max_x_all = max_x_all[ev_mask]
final_x_all = final_x_all[ev_mask]
probs = {k: v[ev_mask] for k, v in probs.items()}
misses = {k: v[ev_mask] for k, v in misses.items()}

def run(P, H, thr, cap, h_min=-1e9, p_min=0.0, use_ratio=False):
    EV = P * (L5[None, :] - 1.3) + (1.0 - P) * H
    EV = EV.copy()
    EV[H < h_min] = -1e9
    EV[P < p_min] = -1e9
    score = EV / np.maximum(-H, 0.25) if use_ratio else EV
    bi = np.argmax(score, axis=1)
    bs = score[np.arange(len(score)), bi]
    tp = np.where(bs >= thr, L5[bi], 0.0)
    if cap is not None:
        order = np.argsort(-bs)
        keep = np.zeros(len(bs), dtype=bool)
        for d in range(CAL_DAYS, N_days):
            m = day_idx == d
            idx = order[m]
            pos = 0
            for i in idx:
                if tp[i] > 0:
                    if pos < cap:
                        keep[i] = True
                        pos += 1
                    else:
                        break
        tp = np.where(keep, tp, 0.0)
    pnl = np.where(tp == 0.0, 0.0, np.where(max_x_all >= tp, tp - 1.3, np.maximum(final_x_all - 1.3, -1.0)))
    daily = np.bincount(day_idx, weights=pnl, minlength=N_days)
    r14 = np.convolve(daily, np.ones(14), mode="valid")
    buys = int((tp > 0).sum())
    hit_rate = float((max_x_all[tp > 0] >= tp[tp > 0]).mean()) if buys > 0 else 0.0
    no_top1_tok = int((tp == 0.0).sum())
    no_top1_day = int((daily < 0).sum())
    last14 = float(daily[-14:].sum())
    sharpe_d = float(daily.mean() / (daily.std() + 1e-9)) if daily.std() > 0 else 0.0
    return {"total_pnl": float(pnl.sum()), "buys": buys, "hit_rate": hit_rate, "no_top1_tok": no_top1_tok, "no_top1_day": no_top1_day, "r14_mean": float(r14.mean()), "r14_med": float(np.median(r14)), "r14_min": float(r14.min()), "r14_pos": float((r14 > 0).mean()), "last14": last14, "sharpe_d": sharpe_d}

rows = []
for pn, P in probs.items():
    for mn, H in misses.items():
        for thr in [0.15, 0.20, 0.25]:
            r = run(P, H, thr, None)
            rows.append({"prob": pn, "miss": mn, "thr": thr, "cap": None, "h_min": -1e9, "p_min": 0.0, "use_ratio": False, **r})

for pn in ["ens_raw", "ens_et15"]:
    for mn in ["h_lgb_14d", "h_lin_14d", "h_lin_all"]:
        for thr in [0.15, 0.18, 0.20, 0.25]:
            for cap in [1, 2, 3, 5]:
                r = run(probs[pn], misses[mn], thr, cap)
                rows.append({"prob": pn, "miss": mn, "thr": thr, "cap": cap, "h_min": -1e9, "p_min": 0.0, "use_ratio": False, **r})

for mn in ["h_lgb_14d", "h_lin_14d"]:
    for thr in [0.15, 0.20]:
        for h_min in [-1.0, -0.85, -0.80, -0.75]:
            for p_min in [0.0, 0.20, 0.25, 0.30]:
                r = run(probs["ens_raw"], misses[mn], thr, None, h_min=h_min, p_min=p_min)
                rows.append({"prob": "ens_raw", "miss": mn, "thr": thr, "cap": None, "h_min": h_min, "p_min": p_min, "use_ratio": False, **r})

for mn in ["h_lgb_14d", "h_lin_14d", "h_lin_all"]:
    for thr in [0.20, 0.25, 0.30, 0.35]:
        for cap in [None, 2, 3]:
            r = run(probs["ens_raw"], misses[mn], thr, cap, use_ratio=True)
            rows.append({"prob": "ens_raw", "miss": mn, "thr": thr, "cap": cap, "h_min": -1e9, "p_min": 0.0, "use_ratio": True, **r})

res = pd.DataFrame(rows)
res.to_csv("pipeline/out/exp_rd_policy.csv", index=False)

base = res[(res.prob == "ens_raw") & (res.miss == "h_lgb_14d") & (res.thr == 0.20) & (res.cap.isna()) & (res.use_ratio == False)].iloc[0]
print("BASELINE", base.to_dict())

t1 = res[res.buys >= 10].sort_values(["r14_min", "r14_med", "r14_mean"], ascending=False).head(20)
print("TOP20 r14_min/med/mean")
print(t1.to_string(index=False))

t2 = res[res.buys >= 10].sort_values(["r14_mean", "r14_med", "r14_min"], ascending=False).head(20)
print("TOP20 r14_mean/med/min")
print(t2.to_string(index=False))

secA = res[(res.thr == 0.20) & (res.use_ratio == False) & (res.cap.isna()) & (res.h_min == -1e9) & (res.p_min == 0.0)].sort_values("r14_mean", ascending=False)
print("SECTION A thr=0.20")
print(secA.to_string(index=False))
