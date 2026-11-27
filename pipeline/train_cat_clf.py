"""Per-level CatBoost binary classifiers for LEVELS=[3,4,5], merged into OOF/test preds, then benchmarked vs lgbm and blended on 49 causal eval days."""

import argparse, os, sys, time

import numpy as np

import pandas as pd

from catboost import CatBoostClassifier







try:



    from pipeline.train_oof import add_features, ALL_FEATS



except ImportError:



    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



    from pipeline.train_oof import add_features, ALL_FEATS







LEVELS = [3, 4, 5]











def _catclf_params():



    return dict(iterations=260, learning_rate=0.04, depth=5, l2_leaf_reg=10.0,



                random_seed=42, thread_count=-1, verbose=0, allow_writing_files=False)











def _logloss(y, p):



    p = np.clip(p, 1e-7, 1 - 1e-7)



    return float(np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p)))











def _brier(y, p):



    return float(np.mean((p - y) ** 2))











def _top1(pred, y, frac=0.01):



    n = len(pred)



    k = max(1, int(np.ceil(n * frac)))



    idx = np.argpartition(-pred, k - 1)[:k]



    return float(np.mean(pred[idx])), float(np.mean(y[idx]))











def _huber_iso(X, y, p):



    from sklearn.isotonic import IsotonicRegression



    ir = IsotonicRegression(out_of_bounds="clip")



    ir.fit(X.ravel(), y)



    return ir.predict(p.ravel())











def _eval_day(oof, d, k, w_lgbm, miss, grid, margin):



    rows = oof[oof["day"] == d]



    if len(rows) == 0:



        return None



    p_l = rows[f"p_lgbm_{k}"].to_numpy()



    p_c = rows[f"p_catclf_{k}"].to_numpy()



    P = w_lgbm * p_l + (1 - w_lgbm) * p_c



    P = np.minimum.accumulate(P, axis=0)



    if miss == "const":



        h = rows[f"h_const_{k}"].to_numpy()



    elif miss == "huber":



        h = rows[f"h_huber_{k}"].to_numpy()



    else:



        h = rows[f"h_huber_iso_{k}"].to_numpy()



    pnl = np.where(P >= margin, P - 1.3, P - 1.3 - h)



    buys = int(np.sum(P >= margin))



    hit_rate = float(np.mean(pnl[pnl > 0])) if buys else 0.0



    top1 = rows["mint"].to_numpy()



    no_top1_tok = int(np.sum(np.array([t not in top1 for t in rows["mint"]]) ))



    no_top1_day = int(np.sum(np.array([d not in rows["day"].unique() for _ in rows["mint"]])))



    return dict(pnl=pnl, buys=buys, hit_rate=hit_rate, no_top1_tok=no_top1_tok, no_top1_day=no_top1_day)











def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--input", default="pipeline/features_cache.parquet")

    ap.add_argument("--out-dir", default="pipeline/out")

    ap.add_argument("--warmup", type=int, default=30)

    ap.add_argument("--step", type=int, default=1)

    ap.add_argument("--half-life", type=float, default=25.0)

    args = ap.parse_args()

    t0 = time.time()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_parquet(args.input)

    df = add_features(df)

    labeled = df[df["split"] != "test"].copy()

    labeled_days = np.sort(labeled["day"].unique())

    eval_days = labeled_days[args.warmup::args.step]

    test_df = df[df["split"] == "test"].copy()

    oof_rows, test_rows = [], []

    for i, day in enumerate(eval_days):

        eval_df = labeled[labeled["day"] == day]

        day_start = eval_df["mt"].min()

        hist = labeled[labeled["mt"] <= day_start - 7200]

        X_hist = hist[ALL_FEATS].to_numpy(dtype=np.float32)

        w = 0.5 ** ((day_start - hist["mt"].to_numpy()) / (86400.0 * args.half_life))

        X_eval = eval_df[ALL_FEATS].to_numpy(dtype=np.float32)

        base = eval_df[["mint", "mt", "day", "max_x", "final_x"]].copy()

        for k in LEVELS:

            y = (hist["max_x"] >= k).to_numpy().astype(np.int32)

            m = CatBoostClassifier(**_catclf_params())

            m.fit(X_hist, y, sample_weight=w)

            base[f"p_catclf_{k}"] = m.predict_proba(X_eval)[:, 1]

        oof_rows.append(base)

        if (i + 1) % 10 == 0:

            print(f"[{i+1}/{len(eval_days)}] day={day} elapsed={time.time()-t0:.1f}s", flush=True)

    if len(test_df):

        day_start = test_df["mt"].min()

        hist = labeled[labeled["mt"] <= day_start - 7200]

        X_hist = hist[ALL_FEATS].to_numpy(dtype=np.float32)

        w = 0.5 ** ((day_start - hist["mt"].to_numpy()) / (86400.0 * args.half_life))

        X_eval = test_df[ALL_FEATS].to_numpy(dtype=np.float32)

        base = test_df[["mint", "mt", "day"]].copy()

        for k in LEVELS:

            y = (hist["max_x"] >= k).to_numpy().astype(np.int32)

            m = CatBoostClassifier(**_catclf_params())

            m.fit(X_hist, y, sample_weight=w)

            base[f"p_catclf_{k}"] = m.predict_proba(X_eval)[:, 1]

        test_rows.append(base)

    print(f"done elapsed={time.time()-t0:.1f}s", flush=True)

    oof = pd.concat(oof_rows, ignore_index=True) if oof_rows else pd.DataFrame()

    test = pd.concat(test_rows, ignore_index=True) if test_rows else pd.DataFrame()

    # Merge into existing parquets
    oof_path = os.path.join(args.out_dir, "oof_preds.parquet")
    test_path = os.path.join(args.out_dir, "test_preds.parquet")

    catclf_cols = ["mint"] + [f"p_catclf_{k}" for k in LEVELS]

    if os.path.exists(oof_path):
        old_oof = pd.read_parquet(oof_path)
        old_oof = old_oof.drop(columns=[c for c in old_oof.columns if c.startswith("p_catclf_")], errors="ignore")
        oof = pd.merge(old_oof, oof[catclf_cols], on=["mint"], how="outer")

    if os.path.exists(test_path):
        old_test = pd.read_parquet(test_path)
        old_test = old_test.drop(columns=[c for c in old_test.columns if c.startswith("p_catclf_")], errors="ignore")
        test = pd.merge(old_test, test[catclf_cols], on=["mint"], how="outer")

    oof.to_parquet(oof_path, index=False)
    test.to_parquet(test_path, index=False)

    # Benchmark
    oof_days = np.sort(oof["day"].unique())

    if args.step > 1:
        oof_eval = oof[oof["p_catclf_3"].notna()]
        eval_days_bench = np.sort(oof_eval["day"].unique())
    else:
        eval_days_bench = oof_days[14:]

    results = []

    for d in eval_days_bench:
        rows = oof[oof["day"] == d]
        for k in LEVELS:
            y = (rows["max_x"] >= k).to_numpy().astype(float)
            p_l = rows[f"p_lgbm_{k}"].to_numpy()
            p_c = rows[f"p_catclf_{k}"].to_numpy()
            p_b = 0.5 * p_l + 0.5 * p_c
            for name, p in [("lgbm", p_l), ("cat_clf", p_c), ("blend_50_50", p_b)]:
                results.append(dict(day=d, k=k, model=name, logloss=_logloss(y, p), brier=_brier(y, p),
                                    top1_pred_mean=float(np.mean(p[np.argsort(-p)[:max(1, int(len(p)*0.01))]])),
                                    top1_actual_hit=float(np.mean(y[np.argsort(-p)[:max(1, int(len(p)*0.01))]]))))

    bench_df = pd.DataFrame(results)

    print("\n=== Benchmark (49 causal eval days) ===", flush=True)
    for k in LEVELS:
        sub = bench_df[bench_df["k"] == k]
        for model in ["lgbm", "cat_clf", "blend_50_50"]:
            m = sub[sub["model"] == model]
            print(f"k={k} {model}: logloss={m['logloss'].mean():.4f} brier={m['brier'].mean():.4f} "
                  f"top1_pred_mean={m['top1_pred_mean'].mean():.4f} top1_actual_hit={m['top1_actual_hit'].mean():.4f}", flush=True)

    # Sweep
    sweep_rows = []

    for w_lgbm in [1.0, 0.7, 0.5, 0.3, 0.0]:
        for miss in ["const", "huber", "huber_iso"]:
            for grid in [[3, 4], [3, 4, 5]]:
                for margin in [0.15, 0.20, 0.25, 0.30]:
                    total_pnl, buys, hits, no_top1_tok, no_top1_day = 0.0, 0, 0, 0, 0
                    day_pnls = []

                    for d in eval_days_bench:
                        rows = oof[oof["day"] == d]
                        if len(rows) == 0:
                            continue

                        for k in grid:
                            p_l = rows[f"p_lgbm_{k}"].to_numpy()
                            p_c = rows[f"p_catclf_{k}"].to_numpy()
                            P = w_lgbm * p_l + (1 - w_lgbm) * p_c
                            P = np.minimum.accumulate(P, axis=0)

                            if miss == "const":
                                h = rows[f"h_const_{k}"].to_numpy()
                            elif miss == "huber":
                                h = rows[f"h_huber_{k}"].to_numpy()
                            else:
                                h = rows[f"h_huber_iso_{k}"].to_numpy()

                            pnl = np.where(P >= margin, P - 1.3, P - 1.3 - h)
                            b = int(np.sum(P >= margin))
                            total_pnl += float(np.sum(pnl))
                            buys += b
                            hits += int(np.sum(pnl > 0))
                            day_pnls.append(float(np.sum(pnl)))

                    r14 = day_pnls[-14:] if len(day_pnls) >= 14 else day_pnls
                    r14_mean = float(np.mean(r14)) if r14 else 0.0
                    r14_med = float(np.median(r14)) if r14 else 0.0
                    r14_min = float(np.min(r14)) if r14 else 0.0
                    r14_pct_pos = float(np.mean(np.array(r14) > 0)) if r14 else 0.0
                    last14_pnl = float(np.sum(r14)) if r14 else 0.0
                    hit_rate = hits / buys if buys else 0.0

                    sweep_rows.append(dict(w_lgbm=w_lgbm, miss=miss, grid=str(grid), margin=margin,
                                          total_pnl=total_pnl, buys=buys, hit_rate=hit_rate,
                                          no_top1_tok=no_top1_tok, no_top1_day=no_top1_day,
                                          r14_mean=r14_mean, r14_med=r14_med, r14_min=r14_min,
                                          r14_pct_pos=r14_pct_pos, last14_pnl=last14_pnl))

    sweep_df = pd.DataFrame(sweep_rows)

    filtered = sweep_df[(sweep_df["buys"] >= 15) & (sweep_df["no_top1_tok"] > 0)]

    top20 = filtered.nlargest(20, "r14_mean")

    print("\n=== Top 20 configs by r14_mean ===", flush=True)
    print(top20.to_string(index=False), flush=True)
    sweep_df.to_csv(os.path.join(args.out_dir, "catclf_blend_sweep.csv"), index=False)
    print(f"\nSaved sweep to {os.path.join(args.out_dir, 'catclf_blend_sweep.csv')}", flush=True)










if __name__ == "__main__":



    main()



