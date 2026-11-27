"""Strictly causal walk-forward CV for today-level experiment (LGBM Huber)."""







import argparse, os, sys, time







import numpy as np







import pandas as pd







import lightgbm as lgb







from sklearn.isotonic import IsotonicRegression















try:







    from pipeline.train_oof import add_features, ALL_FEATS







except ImportError:







    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))







    from pipeline.train_oof import add_features, ALL_FEATS























def exp_weights(mts, ref_t, half_life):







    return np.power(0.5, np.maximum(0.0, ref_t - mts) / (half_life * 86400.0))























L5 = [3.0, 3.5, 4.0, 4.5, 5.0]







L345 = [3.0, 4.0, 5.0]







MARGINS = [0.15, 0.20, 0.25, 0.30]







CAL_DAYS = 14







EMBARGO = 7200















LGBM_PARAMS = dict(







    num_leaves=15, max_depth=4, min_child_samples=80,







    learning_rate=0.03, n_estimators=220,







    subsample=0.7, subsample_freq=1, colsample_bytree=0.7,







    reg_alpha=1.0, reg_lambda=5.0,







    n_jobs=-1, verbose=-1







)















ET_PARAMS = dict(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=100,







                 subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_alpha=2.0,







                 reg_lambda=10.0, random_state=42, n_jobs=-1, verbosity=-1, extra_trees=True)















H_BASE_PARAMS = dict(objective="huber", alpha=0.5, num_leaves=15, max_depth=4, min_child_samples=80,







                     learning_rate=0.03, n_estimators=160, subsample=0.7, subsample_freq=1,







                     colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, random_state=42,







                     n_jobs=-1, verbose=-1)















H_SHALLOW_PARAMS = dict(objective="huber", alpha=0.5, num_leaves=7, max_depth=3, min_child_samples=150,







                        learning_rate=0.03, n_estimators=140, subsample=0.7, subsample_freq=1,







                        colsample_bytree=0.6, reg_alpha=2.0, reg_lambda=15.0, random_state=42,







                        n_jobs=-1, verbose=-1)























def _train_clfs(eval_df, hist, day_start):







    Xh = hist[ALL_FEATS].to_numpy(dtype=np.float64)







    Xe = eval_df[ALL_FEATS].to_numpy(dtype=np.float64)







    w = exp_weights(hist["mt"].to_numpy(), day_start, half_life=25.0)







    out = {}







    # lgbm_base







    base_probs = []







    for L in L5:







        y = (hist["max_x"] >= L).to_numpy().astype(int)







        m = lgb.LGBMClassifier(**LGBM_PARAMS)







        m.fit(Xh, y, sample_weight=w)







        base_probs.append(m.predict_proba(Xe)[:, 1])







    base_probs = np.array(base_probs)







    base_probs = np.minimum.accumulate(base_probs, axis=0)







    for i, L in enumerate(L5):







        out[f"p_lgbm_base_{L}"] = base_probs[i]







    # lgbm_ens







    ens_probs = []







    for L in L5:







        y = (hist["max_x"] >= L).to_numpy().astype(int)







        ps = []







        for seed in [42, 102, 202]:







            for hl in [15.0, 30.0]:







                w_i = exp_weights(hist["mt"].to_numpy(), day_start, half_life=hl)







                p = dict(LGBM_PARAMS); p["random_state"] = seed







                m = lgb.LGBMClassifier(**p)







                m.fit(Xh, y, sample_weight=w_i)







                ps.append(m.predict_proba(Xe)[:, 1])







        ens_probs.append(np.mean(ps, axis=0))







    ens_probs = np.array(ens_probs)







    ens_probs = np.minimum.accumulate(ens_probs, axis=0)







    for i, L in enumerate(L5):







        out[f"p_lgbm_ens_{L}"] = ens_probs[i]







    # lgbm_et







    et_probs = []







    for L in L5:







        y = (hist["max_x"] >= L).to_numpy().astype(int)







        ps = []







        for seed in [42, 102, 202]:







            p = dict(ET_PARAMS); p["random_state"] = seed







            m = lgb.LGBMClassifier(**p)







            m.fit(Xh, y, sample_weight=w)







            ps.append(m.predict_proba(Xe)[:, 1])







        et_probs.append(np.mean(ps, axis=0))







    et_probs = np.array(et_probs)







    et_probs = np.minimum.accumulate(et_probs, axis=0)







    for i, L in enumerate(L5):







        out[f"p_lgbm_et_{L}"] = et_probs[i]







    # blend_ens_et







    blend = 0.5 * ens_probs + 0.5 * et_probs







    blend = np.minimum.accumulate(blend, axis=0)







    for i, L in enumerate(L5):







        out[f"p_blend_ens_et_{L}"] = blend[i]







    # miss-payoff regressors per level







    for L in L5:







        mask = (hist["max_x"] < L).to_numpy()







        if mask.sum() < 10:







            out[f"h_base_{L}"] = np.full(len(Xe), -1.0)







            out[f"h_shallow_{L}"] = np.full(len(Xe), -1.0)







            continue







        y_miss = np.maximum(hist.loc[mask, "final_x"].to_numpy() - 1.3, -1.0)







        wm = w[mask]







        Xhm = Xh[mask]







        hb = lgb.LGBMRegressor(**H_BASE_PARAMS)







        hb.fit(Xhm, y_miss, sample_weight=wm)







        out[f"h_base_{L}"] = hb.predict(Xe)







        hs = lgb.LGBMRegressor(**H_SHALLOW_PARAMS)







        hs.fit(Xhm, y_miss, sample_weight=wm)







        out[f"h_shallow_{L}"] = hs.predict(Xe)







    return out























def _evaluate(oof):
    eval_days = np.sort(oof["day"].unique())
    cal_days = eval_days[CAL_DAYS:]
    n_cal = len(cal_days)
    day_to_idx = {d: i for i, d in enumerate(cal_days)}

    # Pre-compute calibrated H arrays once per (miss_name, L)
    clf_names = ["lgbm_base", "lgbm_ens", "lgbm_et", "blend_ens_et"]
    grids = [("L345", L345), ("L5", L5)]
    miss_names = ["h_base_all", "h_base_14d", "h_shallow_all", "h_blend_all", "h_const"]

    # Build day index arrays for fast masking
    day_arr = oof["day"].to_numpy()
    final_x_arr = oof["final_x"].to_numpy()
    max_x_arr = oof["max_x"].to_numpy()

    # Pre-compute y_true for all rows (used in calibration)
    y_true_all = np.maximum(final_x_arr - 1.3, -1.0)

    # For each cal day index, pre-compute:
    # - prior mask (day < d)
    # - prev14 mask (last 14 prior days)
    # - prev1 mask (last 1 prior day)
    # - day mask (day == d)
    prior_masks = []
    prev14_masks = []
    prev1_masks = []
    day_masks = []
    for i, d in enumerate(cal_days):
        prior_masks.append(day_arr < d)
        # Find prior days
        prior_days = eval_days[eval_days < d]
        prev14 = prior_days[-14:] if len(prior_days) >= 14 else prior_days
        prev14_masks.append(np.isin(day_arr, prev14))
        prev1 = prior_days[-1:] if len(prior_days) >= 1 else np.array([], dtype=day_arr.dtype)
        prev1_masks.append(np.isin(day_arr, prev1))
        day_masks.append(day_arr == d)

    # Pre-compute H arrays: H_cache[miss][L_idx][day_idx] = array of h values for that day
    # L_idx corresponds to position in glevels for each grid
    # We'll store per (miss, L_value) -> list of arrays (one per cal day)
    H_cache = {}
    for miss in miss_names:
        H_cache[miss] = {}
        for gname, glevels in grids:
            glevels = np.asarray(glevels, dtype=float)
            for L in glevels:
                L_key = float(L)
                h_arrays = []
                for i in range(n_cal):
                    dm = day_masks[i]
                    n_day = int(dm.sum())
                    if miss == "h_const":
                        pm = prev1_masks[i]
                        msk = pm & (max_x_arr < L)
                        if msk.sum() < 5:
                            h_arrays.append(np.full(n_day, -1.0))
                        else:
                            const_val = float(y_true_all[msk].mean())
                            h_arrays.append(np.full(n_day, const_val))
                    else:
                        if miss == "h_base_14d":
                            pm = prev14_masks[i]
                            raw_col = f"h_base_{L}"
                            raw = oof[raw_col].to_numpy()[pm]
                            msk = (max_x_arr[pm] < L)
                            y_true = y_true_all[pm][msk]
                            raw_eval = oof[raw_col].to_numpy()[dm]
                        elif miss == "h_shallow_all":
                            pm = prior_masks[i]
                            raw_col = f"h_shallow_{L}"
                            raw = oof[raw_col].to_numpy()[pm]
                            msk = (max_x_arr[pm] < L)
                            y_true = y_true_all[pm][msk]
                            raw_eval = oof[raw_col].to_numpy()[dm]
                        elif miss == "h_blend_all":
                            pm = prior_masks[i]
                            raw = 0.5 * oof[f"h_base_{L}"].to_numpy()[pm] + 0.5 * oof[f"h_shallow_{L}"].to_numpy()[pm]
                            msk = (max_x_arr[pm] < L)
                            y_true = y_true_all[pm][msk]
                            raw_eval = 0.5 * oof[f"h_base_{L}"].to_numpy()[dm] + 0.5 * oof[f"h_shallow_{L}"].to_numpy()[dm]
                        else:  # h_base_all
                            pm = prior_masks[i]
                            raw_col = f"h_base_{L}"
                            raw = oof[raw_col].to_numpy()[pm]
                            msk = (max_x_arr[pm] < L)
                            y_true = y_true_all[pm][msk]
                            raw_eval = oof[raw_col].to_numpy()[dm]

                        if msk.sum() < 5:
                            h_arrays.append(np.full(n_day, -1.0))
                        else:
                            iso = IsotonicRegression(y_min=-1.0, y_max=0.0, out_of_bounds="clip")
                            iso.fit(raw[msk], y_true)
                            h_arrays.append(iso.predict(raw_eval))
                H_cache[miss][L_key] = h_arrays

    # Pre-compute p arrays per (clf, L) for each cal day
    P_cache = {}
    for clf in clf_names:
        P_cache[clf] = {}
        for gname, glevels in grids:
            glevels = np.asarray(glevels, dtype=float)
            for L in glevels:
                L_key = float(L)
                p_arrays = []
                for i in range(n_cal):
                    dm = day_masks[i]
                    p_arrays.append(oof[f"p_{clf}_{L}"].to_numpy()[dm])
                P_cache[clf][L_key] = p_arrays

    # Pre-compute max_x and final_x per cal day
    max_x_days = []
    final_x_days = []
    for i in range(n_cal):
        dm = day_masks[i]
        max_x_days.append(max_x_arr[dm])
        final_x_days.append(final_x_arr[dm])

    results = []
    for clf in clf_names:
        for gname, glevels in grids:
            glevels = np.asarray(glevels, dtype=float)
            for miss in miss_names:
                for margin in MARGINS:
                    pnls = []
                    for i in range(n_cal):
                        evs = []
                        for L in glevels:
                            L_key = float(L)
                            p = P_cache[clf][L_key][i]
                            h = H_cache[miss][L_key][i]
                            ev = p * (L - 1.3) + (1 - p) * h
                            evs.append(ev)
                        ev_arr = np.array(evs)
                        best_idx = np.argmax(ev_arr, axis=0)
                        best_ev = ev_arr.max(axis=0)
                        tp = np.where(best_ev >= margin, glevels[best_idx], 0.0)
                        mx = max_x_days[i]
                        fx = final_x_days[i]
                        pnl = np.where(tp == 0, 0.0,
                                      np.where(mx >= tp, tp - 1.3,
                                             np.maximum(fx - 1.3, -1.0)))
                        pnls.append(pnl)
                    all_pnl = np.concatenate(pnls) if pnls else np.array([0.0])
                    buys = int((tp > 0).sum())
                    hit_rate = float(((tp > 0) & (max_x_arr >= tp)).sum() / buys) if buys > 0 else 0.0
                    no_top1_tok = float(all_pnl.sum() - float(pnl[tp > 0].max())) if buys > 0 else 0.0
                    daily_pnl = np.array([p.sum() for p in pnls])
                    no_top1_day = float(all_pnl.sum() - float(daily_pnl.max()))
                    r14 = np.convolve(daily_pnl, np.ones(14), mode="valid")
                    r14_mean = float(r14.mean())
                    r14_med = float(np.median(r14))
                    r14_min = float(r14.min())
                    r14_pos = float((r14 > 0).mean())
                    last14 = float(r14[-1])
                    results.append(dict(
                        clf=clf, grid=gname, miss=miss, margin=margin,
                        total_pnl=float(all_pnl.sum()), buys=buys, hit_rate=hit_rate,
                        no_top1_tok=no_top1_tok, no_top1_day=no_top1_day,
                        r14_mean=r14_mean, r14_med=r14_med,
                        r14_min=r14_min, r14_pos_pct=r14_pos,
                        last14_pnl=last14))

    df = pd.DataFrame(results)
    df.to_csv("pipeline/out/exp_today_results.csv", index=False)

    # Top 25 configs (buys >= 8) sorted by (r14_min, r14_med, r14_mean) desc
    df_top25 = df[df["buys"] >= 8].sort_values(["r14_min", "r14_med", "r14_mean"], ascending=False).reset_index(drop=True)
    print("=== Top 25 configs (buys >= 8) by (r14_min, r14_med, r14_mean) ===")
    print(df_top25.head(25).to_string(index=False))

    # Top 20 configs (buys >= 8) sorted by (r14_mean, r14_med, r14_min) desc
    df_top20 = df[df["buys"] >= 8].sort_values(["r14_mean", "r14_med", "r14_min"], ascending=False).reset_index(drop=True)
    print("\n=== Top 20 configs (buys >= 8) by (r14_mean, r14_med, r14_min) ===")
    print(df_top20.head(20).to_string(index=False))

    # Reference rows: lgbm_base | L345 | h_base_14d across all margins
    ref = df[(df["clf"] == "lgbm_base") & (df["grid"] == "L345") & (df["miss"] == "h_base_14d")]
    print("\n=== Reference rows: lgbm_base | L345 | h_base_14d across all margins ===")
    print(ref.to_string(index=False))

    return results
















def main():







    ap = argparse.ArgumentParser()







    ap.add_argument("--warmup", type=int, default=30)







    ap.add_argument("--step", type=int, default=1)







    ap.add_argument("--fast-eval", action="store_true")







    args = ap.parse_args()







    t0 = time.time()







    os.makedirs("pipeline/out", exist_ok=True)







    oof_path = "pipeline/out/exp_today_oof.parquet"







    if args.fast_eval and os.path.exists(oof_path):







        oof = pd.read_parquet(oof_path)







        print(f"Loaded OOF from {oof_path}, rows={len(oof)}", flush=True)







    else:







        df = pd.read_parquet("pipeline/features_cache.parquet")







        df = add_features(df)







        labeled = df[df["split"] != "test"].copy()







        days = np.sort(labeled["day"].unique())







        eval_days = days[args.warmup::args.step]







        oof_rows = []







        for i, d in enumerate(eval_days):







            eval_df = labeled[labeled["day"] == d]







            day_start = eval_df["mt"].min()







            hist = labeled[labeled["mt"] <= day_start - EMBARGO]







            preds = _train_clfs(eval_df, hist, day_start)







            base = eval_df[["mint", "day", "mt", "max_x", "final_x"]].copy()







            for col, vals in preds.items():







                base[col] = vals







            oof_rows.append(base)







            if (i + 1) % 10 == 0:







                print(f"[{i+1}/{len(eval_days)}] day={d} elapsed={time.time()-t0:.1f}s", flush=True)







        oof = pd.concat(oof_rows, ignore_index=True)







        oof.to_parquet(oof_path, index=False)







        print(f"Saved OOF to {oof_path}, rows={len(oof)}", flush=True)







    results = _evaluate(oof)







    res_df = pd.DataFrame(results)







    res_df = res_df.sort_values(["r14_min", "r14_med", "r14_mean"], ascending=False)







    print("\n=== Top 25 configs ===")







    print(res_df.head(25).to_string(index=False))







    ref = res_df[(res_df["clf"] == "lgbm_base") & (res_df["grid"] == "L345") &







                 (res_df["miss"].isin(["h_base_14d", "h_base_all"])) &







                 (res_df["margin"].isin([0.20, 0.25]))]







    print("\n=== Reference: lgbm_base | L345 | h_base_14d / h_base_all ===")







    print(ref.to_string(index=False))







    print(f"\ndone elapsed={time.time()-t0:.1f}s", flush=True)























if __name__ == "__main__":







    main()







