"""
pipeline/cv_and_slots.py — Walk-forward rolling CV + multi-slot evaluation.

Usage:
    python pipeline/cv_and_slots.py --input pipeline/features_cache.parquet --warmup 30 --step 1
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.features import BASE_COLS, MICRO_COLS

LEVELS = [3, 5, 7]
EV_THRESHOLD = 0.35
EMBARGO = 7200
DAY_S = 86400.0

LGB = dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=50,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbosity=-1)
HUBER = dict(objective="huber", n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=50,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbosity=-1)
SLOTS = ["slot1_l3_control","slot1_grid_control","slot2_huber_miss",
         "slot3_microstructure","slot3_micro_l3","slot4_archive_decay_cal"]

def pnl(tp, mx, fx):
    out = np.zeros(len(tp)); b = tp > 0
    if not np.any(b): return out
    out[b] = np.where(mx[b] >= tp[b], tp[b] - 1.3, np.maximum(fx[b] - 1.3, -1.0))
    return out

def h_const(fx, mx, k):
    m = mx < k
    return float(np.mean(np.clip(fx[m] - 1.3, -1.0, None))) if np.any(m) else -1.0

def ev_arr(ph, k, hm):
    return ph * (k - 1.3) + (1.0 - ph) * hm

def fit_clf(X, y, sw=None):
    c = lgb.LGBMClassifier(**LGB)
    if sw is not None:
        c.fit(X, y, sample_weight=sw)
    else:
        c.fit(X, y)
    return c

def fit_hub(X, y, sw=None):
    r = lgb.LGBMRegressor(**HUBER)
    if sw is not None:
        r.fit(X, y, sample_weight=sw)
    else:
        r.fit(X, y)
    return r

def proba(c, X): return c.predict_proba(X)[:, 1]

def summarize(daily):
    d = pd.Series(daily)
    n = len(d)
    r14 = d.tail(14); r7 = d.tail(7)
    return dict(total_pnl=float(d.sum()), mean_day=float(d.mean()), std_day=float(d.std(ddof=1) if n>1 else 0.0),
                sharpe_day=float(d.mean()/d.std(ddof=1)) if n>1 and d.std(ddof=1)>0 else 0.0,
                roll14_mean=float(r14.mean()), roll14_median=float(r14.median()), roll14_min=float(r14.min()),
                roll14_pct_pos=float((r14>0).mean()), last14_pnl=float(r14.sum()), last7_pnl=float(r7.sum()),
                n_eval_days=n)

def run_slot(name, day_df, hist, df_day, test_mode=False, test_mt=None):
    """Returns (pnl_array, buys, hit_rate, max_ev) for one eval day (or test)."""
    cols = BASE_COLS + (MICRO_COLS if name in ("slot3_microstructure","slot3_micro_l3","slot4_archive_decay_cal") else [])
    mx, fx = day_df["max_x"].values, day_df["final_x"].values
    n = len(day_df)
    tp = np.zeros(n); ev = np.zeros(n)

    if name == "slot1_l3_control":
        Xh, yh = hist[cols].values, (hist["max_x"] >= 3).astype(int)
        c = fit_clf(Xh, yh); p3 = proba(c, day_df[cols].values)
        ev = ev_arr(p3, 3, h_const(fx, mx, 3))
        b = ev > EV_THRESHOLD; tp[b] = 3.0

    elif name == "slot1_grid_control":
        best_ev = np.zeros(n); best_tp = np.zeros(n)
        for k in LEVELS:
            c = fit_clf(hist[cols].values, (hist["max_x"] >= k).astype(int))
            pk = proba(c, day_df[cols].values)
            ek = ev_arr(pk, k, h_const(fx, mx, k))
            b = (ek > EV_THRESHOLD) & (ek > best_ev)
            best_ev[b] = ek[b]; best_tp[b] = float(k)
            ev = np.maximum(ev, ek)
        tp = best_tp

    elif name == "slot2_huber_miss":
        for k in LEVELS:
            c = fit_clf(hist[cols].values, (hist["max_x"] >= k).astype(int))
            pk = proba(c, day_df[cols].values)
            miss = hist["max_x"] < k
            if np.sum(miss) >= 20:
                hr = fit_hub(hist.loc[miss, cols].values, np.clip(hist.loc[miss, "final_x"] - 1.3, -1.0, k - 1.3))
                hm = hr.predict(day_df[cols].values)
            else:
                hm = np.full(n, h_const(fx, mx, k))
            ek = ev_arr(pk, k, hm)
            b = (ek > EV_THRESHOLD) & (ek > ev)
            ev[b] = ek[b]; tp[b] = float(k)

    elif name == "slot3_micro_l3":
        c = fit_clf(hist[cols].values, (hist["max_x"] >= 3).astype(int))
        p3 = proba(c, day_df[cols].values)
        ev = ev_arr(p3, 3, h_const(fx, mx, 3))
        b = ev > EV_THRESHOLD; tp[b] = 3.0

    elif name == "slot3_microstructure":
        best_ev = np.zeros(n); best_tp = np.zeros(n)
        for k in LEVELS:
            c = fit_clf(hist[cols].values, (hist["max_x"] >= k).astype(int))
            pk = proba(c, day_df[cols].values)
            ek = ev_arr(pk, k, h_const(fx, mx, k))
            b = (ek > EV_THRESHOLD) & (ek > best_ev)
            best_ev[b] = ek[b]; best_tp[b] = float(k)
            ev = np.maximum(ev, ek)
        tp = best_tp

    elif name == "slot4_archive_decay_cal":
        # Weighted training on all prior history
        day_start = day_df["mt"].min() if not test_mode else test_mt
        wts = 0.5 ** ((day_start - hist["mt"].values) / (DAY_S * 20.0))
        # Platt calibration: last 10 days before embargo as val, train strictly before cal_start
        cal_start = day_start - EMBARGO
        cal_val = hist[(hist["mt"] > cal_start - 10*DAY_S) & (hist["mt"] <= cal_start)]
        cal_train = hist[hist["mt"] <= cal_start - 10*DAY_S]
        calibs = {}
        for k in LEVELS:
            if len(cal_train) < 50 or len(cal_val) < 20:
                calibs[k] = lambda x: x
                continue
            c_tr = fit_clf(cal_train[cols].values, (cal_train["max_x"] >= k).astype(int))
            oof = proba(c_tr, cal_val[cols].values)
            logits = np.log(np.clip(oof, 1e-7, 1-oof) / (1 - np.clip(oof, 1e-7, 1-oof)))
            cal = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
            cal.fit(logits.reshape(-1,1), (cal_val["max_x"] >= k).astype(int))
            calibs[k] = lambda p, cal=cal: cal.predict_proba(np.log(np.clip(p,1e-7,1-p)/(1-np.clip(p,1e-7,1-p))).reshape(-1,1))[:,1]
        # Train weighted models on full history
        best_ev = np.zeros(n); best_tp = np.zeros(n)
        raw_probs = {}
        for k in LEVELS:
            c = fit_clf(hist[cols].values, (hist["max_x"] >= k).astype(int), sw=wts)
            pk_raw = proba(c, day_df[cols].values)
            pk = calibs[k](pk_raw)
            raw_probs[k] = pk
            # Huber miss with weights
            miss = hist["max_x"] < k
            if np.sum(miss) >= 20:
                hr = fit_hub(hist.loc[miss, cols].values, np.clip(hist.loc[miss, "final_x"] - 1.3, -1.0, k - 1.3), sw=wts[miss])
                hm = hr.predict(day_df[cols].values)
            else:
                hm = np.full(n, h_const(fx, mx, k))
            ek = ev_arr(pk, k, hm)
            b = (ek > EV_THRESHOLD) & (ek > best_ev)
            best_ev[b] = ek[b]; best_tp[b] = float(k)
            ev = np.maximum(ev, ek)
        # Monotonic: P3 >= P5 >= P7
        p3, p5, p7 = raw_probs[3], raw_probs[5], raw_probs[7]
        p5 = np.minimum(p3, p5); p7 = np.minimum(p5, p7)
        # Recompute EV with monotonic probs
        best_ev = np.zeros(n); best_tp = np.zeros(n)
        for k, pk in zip(LEVELS, [p3, p5, p7]):
            miss = hist["max_x"] < k
            if np.sum(miss) >= 20:
                hr = fit_hub(hist.loc[miss, cols].values, np.clip(hist.loc[miss, "final_x"] - 1.3, -1.0, k - 1.3), sw=wts[miss])
                hm = hr.predict(day_df[cols].values)
            else:
                hm = np.full(n, h_const(fx, mx, k))
            ek = ev_arr(pk, k, hm)
            b = (ek > EV_THRESHOLD) & (ek > best_ev)
            best_ev[b] = ek[b]; best_tp[b] = float(k)
        tp = best_tp

    p = pnl(tp, mx, fx)
    buys = int((tp > 0).sum())
    hr = float((mx[tp>0] >= tp[tp>0]).mean()) if buys > 0 else 0.0
    return p, buys, hr, float(ev.max()) if len(ev) else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="pipeline/features_cache.parquet")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--out-dir", default="pipeline/out")
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    df["day"] = pd.to_datetime(df["day"])
    labeled = df[df["split"] != "test"].copy()
    test = df[df["split"] == "test"].copy()
    labeled_days = sorted(labeled["day"].unique())
    eval_days = labeled_days[args.warmup::args.step]
    print(f"Labeled: {len(labeled_days)} days, Eval: {len(eval_days)} days, Test rows: {len(test)}")

    # 30d window filter helper
    def get_hist(day, day_start):
        h = labeled[labeled["mt"] <= day_start - EMBARGO]
        return h[h["mt"] >= day_start - 30*DAY_S]

    daily_pnls = {s: [] for s in SLOTS}
    buys_arr = {s: [] for s in SLOTS}
    hr_arr = {s: [] for s in SLOTS}
    maxev_arr = {s: [] for s in SLOTS}

    for i, day in enumerate(eval_days):
        if (i+1) % 10 == 0:
            print(f"  eval day {i+1}/{len(eval_days)}: {day.date()}", flush=True)
        day_df = labeled[labeled["day"] == day].sort_values("mt")
        day_start = day_df["mt"].min()
        hist = get_hist(day, day_start)
        if len(hist) < 100:
            for s in SLOTS:
                daily_pnls[s].append(0.0); buys_arr[s].append(0); hr_arr[s].append(0.0); maxev_arr[s].append(0.0)
            continue
        for s in SLOTS:
            p, b, hr, me = run_slot(s, day_df, hist, day_df)
            daily_pnls[s].append(float(p.sum())); buys_arr[s].append(b); hr_arr[s].append(hr); maxev_arr[s].append(me)

    # Test predictions
    test_mt_min = test["mt"].min()
    test_hist_full = labeled[labeled["mt"] <= test_mt_min - EMBARGO]
    test_sorted = test.sort_values("mt")
    test_cols = BASE_COLS + MICRO_COLS
    print("Fitting test models...")

    for s in SLOTS:
        p, b, hr, me = run_slot(s, test_sorted, test_hist_full, test_sorted, test_mode=True, test_mt=test_mt_min)
        # Pre-flight gate
        assert len(p) == len(test), f"{s}: len mismatch {len(p)} vs {len(test)}"
        assert not np.isnan(p).any(), f"{s}: NaN in pnl"
        print(f"  {s}: test buys={b}, hit_rate={hr:.4f}, max_ev={me:.4f}")

    # Save outputs
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    daily_df = pd.DataFrame({s: daily_pnls[s] for s in SLOTS}, index=pd.Index(eval_days, name="day"))
    daily_df.to_csv(out / "cv_daily_pnl.csv", index=False)

    sum_rows = []
    for s in SLOTS:
        d = pd.Series(daily_pnls[s])
        sm = summarize(d)
        sm["slot"] = s
        sm["buys"] = int(sum(buys_arr[s]))
        sm["buys_per_day"] = float(np.mean(buys_arr[s]))
        sm["hit_rate"] = float(np.mean(hr_arr[s]))
        sm["no_top1_tok"] = int((np.array(buys_arr[s]) == 0).sum())
        sm["no_top1_day"] = float((np.array(buys_arr[s]) == 0).mean())
        sum_rows.append(sm)
    pd.DataFrame(sum_rows).to_csv(out / "cv_summary.csv", index=False)

    # Print summary table
    print("\n" + "="*80)
    print(f"{'Slot':<28} {'PnL':>8} {'Mean':>7} {'Sharpe':>7} {'Buys':>5} {'Hit%':>6} {'R14m':>7} {'R14med':>7} {'R14min':>7} {'R14%+':>6} {'L14':>8} {'L7':>7} {'Days':>4}")
    print("="*80)
    for s in SLOTS:
        d = pd.Series(daily_pnls[s]); sm = summarize(d)
        print(f"{s:<28} {sm['total_pnl']:>8.1f} {sm['mean_day']:>7.3f} {sm['sharpe_day']:>7.3f} "
              f"{int(sum(buys_arr[s])):>5} {np.mean(hr_arr[s])*100:>5.1f}% {sm['roll14_mean']:>7.3f} "
              f"{sm['roll14_median']:>7.3f} {sm['roll14_min']:>7.3f} {sm['roll14_pct_pos']*100:>5.1f}% "
              f"{sm['last14_pnl']:>8.1f} {sm['last7_pnl']:>7.1f} {sm['n_eval_days']:>4}")
    print("="*80)

if __name__ == "__main__":
    main()
