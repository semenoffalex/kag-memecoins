"""pipeline/gen_today_5slots.py — train CV-verified models, emit 10 candidate submissions."""



import os, time



import numpy as np



import pandas as pd



import lightgbm as lgb



from sklearn.isotonic import IsotonicRegression



from pipeline.train_oof import add_features, ALL_FEATS







L5 = [3.0, 3.5, 4.0, 4.5, 5.0]



L345 = [3.0, 4.0, 5.0]



SEEDS = [42, 102, 202]



HALF_LIVES = [15.0, 30.0]



LGBM_PARAMS = dict(num_leaves=15, max_depth=4, min_child_samples=80, learning_rate=0.03,



                    n_estimators=220, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,



                    reg_alpha=1.0, reg_lambda=5.0, n_jobs=-1, verbose=-1)



H_BASE_PARAMS = dict(objective="huber", alpha=0.5, num_leaves=15, max_depth=4, min_child_samples=80,



                     learning_rate=0.03, n_estimators=160, subsample=0.7, subsample_freq=1,



                     colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1)



H_SHALLOW_PARAMS = dict(objective="huber", alpha=0.5, num_leaves=7, max_depth=3, min_child_samples=150,



                        learning_rate=0.03, n_estimators=140, subsample=0.7, subsample_freq=1,



                        colsample_bytree=0.6, reg_alpha=2.0, reg_lambda=15.0, random_state=42, n_jobs=-1, verbose=-1)







def exp_weights(mt, ref_t, half_life):



    return np.power(0.5, np.maximum(0.0, ref_t - mt) / (half_life * 86400.0))







def main():
    t0 = time.time()
    df = pd.read_parquet("pipeline/features_cache.parquet")
    df = add_features(df)
    test_csv = pd.read_csv("test.csv")
    test = df[df["split"] == "test"].set_index("mint").loc[test_csv["mint"]].reset_index()
    test_day_start = float(test["mt"].min())
    hist = df[(df["split"] != "test") & (df["mt"] <= test_day_start - 7200.0)].copy()
    Xh = hist[ALL_FEATS].values
    mints = test["mint"].values
    Xtest = test[ALL_FEATS].values

    lgbm_base = {}
    for L in L5:
        w = exp_weights(hist["mt"].values, test_day_start, 25.0)
        y = (hist["max_x"].values >= L).astype(int)
        mdl = lgb.LGBMClassifier(**LGBM_PARAMS, random_state=42)
        mdl.fit(Xh, y, sample_weight=w)
        lgbm_base[L] = mdl.predict_proba(Xtest)[:, 1]
    lgbm_base = np.minimum.accumulate(np.column_stack([lgbm_base[L] for L in L5]), axis=1)

    lgbm_ens = {}
    for L in L5:
        w = exp_weights(hist["mt"].values, test_day_start, 25.0)
        y = (hist["max_x"].values >= L).astype(int)
        preds = []
        for seed in SEEDS:
            for hl in HALF_LIVES:
                w_hl = exp_weights(hist["mt"].values, test_day_start, hl)
                mdl = lgb.LGBMClassifier(**LGBM_PARAMS, random_state=seed)
                mdl.fit(Xh, y, sample_weight=w_hl)
                preds.append(mdl.predict_proba(Xtest)[:, 1])
        lgbm_ens[L] = np.mean(preds, axis=0)
    lgbm_ens = np.minimum.accumulate(np.column_stack([lgbm_ens[L] for L in L5]), axis=1)

    h_base_raw, h_shallow_raw = {}, {}
    for L in L5:
        m = hist["max_x"] < L
        w = exp_weights(hist.loc[m, "mt"].values, test_day_start, 25.0)
        hb = lgb.LGBMRegressor(**H_BASE_PARAMS)
        hb.fit(Xh[m], np.maximum(hist.loc[m, "final_x"] - 1.3, -1.0), sample_weight=w)
        h_base_raw[L] = hb.predict(Xtest)
        hs = lgb.LGBMRegressor(**H_SHALLOW_PARAMS)
        hs.fit(Xh[m], np.maximum(hist.loc[m, "final_x"].values - 1.3, -1.0), sample_weight=w)
        h_shallow_raw[L] = hs.predict(Xtest)

    days = sorted(hist["day"].unique())[-14:]
    h_base_14d, h_shallow_all, h_blend, h_const = {}, {}, {}, {}
    oof_parquet = "pipeline/out/exp_today_oof.parquet"
    oof_df = pd.read_parquet(oof_parquet) if os.path.exists(oof_parquet) else None
    for L in L5:
        oof_p, oof_y = [], []
        for d in days:
            d_start = float(hist.loc[hist["day"] == d, "mt"].min())
            tr = hist["mt"] <= d_start - 7200.0
            te = hist["day"] == d
            mtr = tr & (hist["max_x"] < L)
            w = exp_weights(hist.loc[mtr, "mt"].values, d_start, 25.0)
            mdl = lgb.LGBMRegressor(**H_BASE_PARAMS)
            mdl.fit(Xh[mtr], np.maximum(hist.loc[mtr, "final_x"] - 1.3, -1.0), sample_weight=w)
            day_df = hist[te]
            p_d = mdl.predict(day_df[ALL_FEATS].values)
            m_d = day_df["max_x"].to_numpy() < L
            oof_p.append(p_d[m_d])
            oof_y.append(np.maximum(day_df["final_x"].to_numpy()[m_d] - 1.3, -1.0))
        iso = IsotonicRegression(y_min=-1.0, y_max=0.0, out_of_bounds="clip")
        iso.fit(np.concatenate(oof_p), np.concatenate(oof_y))
        h_base_14d[L] = iso.transform(h_base_raw[L])
        if oof_df is not None:
            col = f"h_lgb_{L:.1f}"
            m2 = oof_df["max_x"] < L
            iso2 = IsotonicRegression(y_min=-1.0, y_max=0.0, out_of_bounds="clip")
            iso2.fit(oof_df.loc[m2, col].values, np.maximum(oof_df.loc[m2, "final_x"] - 1.3, -1.0))
            h_shallow_all[L] = iso2.transform(h_shallow_raw[L])
        else:
            h_shallow_all[L] = h_shallow_raw[L]
        h_blend[L] = 0.5 * h_base_14d[L] + 0.5 * h_shallow_all[L]
        m3 = hist["max_x"] < L
        w3 = exp_weights(hist.loc[m3, "mt"].values, test_day_start, 25.0)
        h_const[L] = np.full(len(mints), float(np.average(np.maximum(hist.loc[m3, "final_x"] - 1.3, -1.0), weights=w3)))
        print(f"[diag] L={L:.1f} P_base_mean={lgbm_base[:, L5.index(L)].mean():.4f} "
              f"P_ens_mean={lgbm_ens[:, L5.index(L)].mean():.4f} H14d_mean={h_base_14d[L].mean():.4f} "
              f"Hblend_mean={h_blend[L].mean():.4f} Hconst={h_const[L][0]:.4f}")

    os.makedirs("submit", exist_ok=True)
    def make(name, pmat, Ls, h, margin):
        idxs = [L5.index(L) for L in Ls]
        P = pmat[:, idxs]
        H = np.column_stack([h[L] for L in Ls])
        Lv = np.asarray(Ls, dtype=float)[None, :]
        EV = P * (Lv - 1.3) + (1.0 - P) * H
        best_idx = np.argmax(EV, axis=1)
        best_ev = EV[np.arange(len(mints)), best_idx]
        tp = np.where(best_ev >= margin, np.asarray(Ls, dtype=float)[best_idx], 0.0)
        out = pd.DataFrame({"mint": mints, "tp": tp})
        path = os.path.join("submit", name)
        out.to_csv(path, index=False)
        buys = int((tp > 0).sum())
        counts = {float(c): int((tp == c).sum()) for c in sorted(set(tp.tolist()))}
        print(f"\n=== {name} === buys={buys} tp_counts={counts}")
        order = np.argsort(-best_ev)
        for j in order[:5]:
            print(f"  mint={mints[j]} tp={tp[j]:.1f} ev={best_ev[j]:.4f}")
        if buys > 0:
            bought = tp > 0
            for j in np.where(bought)[0]:
                print(f"  BOUGHT mint={mints[j]} tp={tp[j]:.1f} ev={best_ev[j]:.4f}")
        return path

    cands = [
        ("today-ens-L5-h14d-m20.csv", lgbm_ens, L5, h_base_14d, 0.20),
        ("today-ens-L5-hblend-m20.csv", lgbm_ens, L5, h_blend, 0.20),
        ("today-ens-L345-h14d-m20.csv", lgbm_ens, L345, h_base_14d, 0.20),
        ("today-ens-L5-h14d-m15.csv", lgbm_ens, L5, h_base_14d, 0.15),
        ("today-ens-L345-h14d-m15.csv", lgbm_ens, L345, h_base_14d, 0.15),
        ("today-ens-L5-hblend-m15.csv", lgbm_ens, L5, h_blend, 0.15),
        ("today-ens-L5-hconst-m20.csv", lgbm_ens, L5, h_const, 0.20),
        ("today-ens-L5-hconst-m15.csv", lgbm_ens, L5, h_const, 0.15),
        ("today-ens-L5-h14d-m10.csv", lgbm_ens, L5, h_base_14d, 0.10),
        ("today-base-L5-h14d-m25.csv", lgbm_base, L5, h_base_14d, 0.25),
    ]
    paths = [make(n, p, Ls, h, m) for n, p, Ls, h, m in cands]

    print("\n=== uniqueness ===")
    frames = {os.path.basename(p): pd.read_csv(p) for p in paths}
    ref_path = "kaggle_nb/out/submission.csv"
    if os.path.exists(ref_path):
        frames["REF"] = pd.read_csv(ref_path)
    names = list(frames.keys())
    for i, a in enumerate(names):
        for b in names[:i]:
            same = frames[a].equals(frames[b])
            print(f"  {a} vs {b}: {'UNIQUE' if not same else 'DUP OF ' + b}")
        if "REF" in frames and a != "REF":
            same = frames[a].equals(frames["REF"])
            print(f"  {a} vs REF: {'UNIQUE' if not same else 'DUP OF REF'}")
    print(f"\n[done] {time.time() - t0:.1f}s")




if __name__ == "__main__":



    main()



