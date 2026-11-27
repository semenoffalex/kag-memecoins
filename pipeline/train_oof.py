"""BUG: X_stack used np.repeat (row-major) but y_stack/w_stack/log_level are level-major; must use np.tile(X, 5, axis=0) so each row's log_level matches its target."""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier

# sys.path guard so `python pipeline/train_oof.py` also works, not just `python -m pipeline.train_oof`
try:
    from pipeline.features import BASE_COLS, MICRO_COLS
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipeline.features import BASE_COLS, MICRO_COLS

LEVELS = [3, 4, 5, 7, 10]
LOG_LEVELS = np.log(np.array(LEVELS, dtype=np.float64))

REGIME_AND_RATIO_COLS = [
    "rg_mig_6h", "rg_mig_24h", "rg_hit3_24h", "rg_hit5_24h", "rg_mean_miss_24h",
    "amm_to_curve_sol", "amm_sol_per_tx", "amm_sol_per_wallet", "curve_sol_per_wallet",
    "amm_net_ratio", "amm_last10_share", "amm_first10_share", "amm_flow_accel",
    "log_age_s", "log_amm_sol",
]
ALL_FEATS = BASE_COLS + MICRO_COLS + REGIME_AND_RATIO_COLS


def add_features(df):
    df = df.copy()
    mts = np.sort(df["mt"].to_numpy())
    t = df["mt"].to_numpy()
    df["rg_mig_6h"] = np.searchsorted(mts, t, "left") - np.searchsorted(mts, t - 21600, "left")
    df["rg_mig_24h"] = np.searchsorted(mts, t, "left") - np.searchsorted(mts, t - 86400, "left")

    lab = df[df["split"] != "test"]
    lm = lab["mt"].to_numpy()
    lm_sorted = np.sort(lm)
    h3 = (lab["max_x"] >= 3).to_numpy().astype(np.float64)
    h5 = (lab["max_x"] >= 5).to_numpy().astype(np.float64)
    miss = np.clip(lab["final_x"].to_numpy() - 1.3, -1.0, 0.0)
    order = np.argsort(lm, kind="stable")
    psum_h3 = np.concatenate([[0.0], np.cumsum(h3[order])])
    psum_h5 = np.concatenate([[0.0], np.cumsum(h5[order])])
    psum_miss = np.concatenate([[0.0], np.cumsum(miss[order])])

    lo = np.searchsorted(lm_sorted, t - 90000, "left")
    hi = np.searchsorted(lm_sorted, t - 3600, "right")
    cnt = (hi - lo).astype(np.float64)
    df["rg_hit3_24h"] = (psum_h3[hi] - psum_h3[lo] + 2.0 * 0.14) / (cnt + 2.0)
    df["rg_hit5_24h"] = (psum_h5[hi] - psum_h5[lo] + 2.0 * 0.06) / (cnt + 2.0)
    raw_mean = np.where(cnt > 0, (psum_miss[hi] - psum_miss[lo]) / np.maximum(cnt, 1), -0.9)
    df["rg_mean_miss_24h"] = (raw_mean * cnt + (-0.9) * 5.0) / (cnt + 5.0)

    df["amm_to_curve_sol"] = df["amm_sol"] / (df["curve_buy_sol"] + df["curve_sell_sol"] + 1e-6)
    df["amm_sol_per_tx"] = df["amm_sol"] / (df["amm_n"] + 1e-6)
    df["amm_sol_per_wallet"] = df["amm_sol"] / (df["amm_wallets"] + 1e-6)
    df["curve_sol_per_wallet"] = (df["curve_buy_sol"] + df["curve_sell_sol"]) / (df["curve_wallets"] + 1e-6)
    df["amm_net_ratio"] = df["amm_net"] / (df["amm_sol"] + 1e-6)
    df["amm_last10_share"] = df["amm_sol_last10"] / (df["amm_sol"] + 1e-6)
    df["amm_first10_share"] = df["amm_sol_first10"] / (df["amm_sol"] + 1e-6)
    df["amm_flow_accel"] = df["amm_net_last10"] - df["amm_net_first10"] / 6.0
    df["log_age_s"] = np.log1p(np.maximum(df["age_s"], 0.0))
    df["log_amm_sol"] = np.log1p(np.maximum(df["amm_sol"], 0.0))
    return df


def _lgbm_clf_params():
    return dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=60,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=1.0,
                reg_lambda=5.0, random_state=42, n_jobs=-1, verbosity=-1)


def _lgbm_surv_params():
    # monotone_constraints: 0 (no constraint) for ALL_FEATS, -1 (non-increasing) for the appended log_level col
    return dict(n_estimators=200, learning_rate=0.03, num_leaves=23, min_child_samples=100,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=1.0,
                reg_lambda=5.0, random_state=43, n_jobs=-1, verbosity=-1,
                monotone_constraints=[0] * len(ALL_FEATS) + [-1])


def _cat_surv_params(mono):
    return dict(iterations=240, depth=5, learning_rate=0.05, l2_leaf_reg=10.0,
                monotone_constraints=mono, random_seed=42, thread_count=-1, verbose=0,
                allow_writing_files=False)


def _huber_params():
    return dict(objective="huber", alpha=0.5, n_estimators=160, learning_rate=0.04,
                num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=5.0, random_state=42, n_jobs=-1, verbosity=-1)


def predict_day(eval_df, hist, day_start, half_life):
    X_hist = hist[ALL_FEATS].to_numpy(dtype=np.float64)
    w = 0.5 ** (((day_start - hist["mt"].to_numpy()) / 86400.0) / half_life)
    X_eval = eval_df[ALL_FEATS].to_numpy(dtype=np.float64)
    out = {}
    imp_sum = np.zeros(len(ALL_FEATS))

    clf_models = []
    for k in LEVELS:
        y = (hist["max_x"] >= k).to_numpy().astype(int)
        m = lgb.LGBMClassifier(**_lgbm_clf_params())
        m.fit(X_hist, y, sample_weight=w)
        clf_models.append(m)
        out[f"p_lgbm_{k}"] = m.predict_proba(X_eval)[:, 1]
    for m in (clf_models[0], clf_models[1]):
        imp_sum += np.asarray(m.booster_.feature_importance("gain"), dtype=np.float64)

    n = len(X_hist)
    X_stack = np.hstack([np.tile(X_hist, (len(LEVELS), 1)),
                         np.repeat(LOG_LEVELS, n).reshape(-1, 1)]).astype(np.float32)
    y_stack = np.concatenate([(hist["max_x"] >= k).to_numpy().astype(int) for k in LEVELS])
    w_stack = np.tile(w, len(LEVELS))
    assert all(np.allclose(X_stack[i*n:(i+1)*n, -1], LOG_LEVELS[i]) and np.allclose(y_stack[i*n:(i+1)*n], (hist["max_x"] >= LEVELS[i]).to_numpy().astype(int)) for i in range(len(LEVELS)))

    surv = lgb.LGBMClassifier(**_lgbm_surv_params())
    surv.fit(X_stack, y_stack, sample_weight=w_stack)
    X_eval_stack = np.hstack([np.tile(X_eval, (len(LEVELS), 1)),
                              np.repeat(LOG_LEVELS, len(X_eval)).reshape(-1, 1)]).astype(np.float32)
    p_surv = surv.predict_proba(X_eval_stack)[:, 1]
    for i, k in enumerate(LEVELS):
        out[f"p_surv_{k}"] = p_surv[i*len(X_eval):(i+1)*len(X_eval)]

    mono = [0] * len(ALL_FEATS) + [-1]
    cat = CatBoostClassifier(**_cat_surv_params(mono))
    cat.fit(X_stack, y_stack, sample_weight=w_stack)
    p_cat = cat.predict_proba(X_eval_stack)[:, 1]
    for i, k in enumerate(LEVELS):
        out[f"p_cat_{k}"] = p_cat[i*len(X_eval):(i+1)*len(X_eval)]

    for k in LEVELS:
        mask = (hist["max_x"] < k).to_numpy()
        y_miss = np.clip(hist.loc[mask, "final_x"].to_numpy() - 1.3, -1.0, float(k) - 1.3)
        wm = w[mask]
        out[f"h_const_{k}"] = np.full(len(X_eval), np.average(y_miss, weights=wm))
        hub = lgb.LGBMRegressor(**_huber_params())
        hub.fit(X_hist[mask], y_miss, sample_weight=wm)
        out[f"h_huber_{k}"] = np.clip(hub.predict(X_eval), -1.0, float(k) - 1.3)

    for v in out.values():
        assert len(v) == len(eval_df)
    return out, imp_sum

def _logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p)))


def _brier(y, p):
    return float(np.mean((p - y) ** 2))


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
    imp_acc = np.zeros(len(ALL_FEATS))
    n_imp_days = 0
    for i, day in enumerate(eval_days):
        eval_df = labeled[labeled["day"] == day]
        day_start = eval_df["mt"].min()
        hist = labeled[labeled["mt"] <= day_start - 7200]
        preds, imp = predict_day(eval_df, hist, day_start, args.half_life)
        imp_acc += imp
        n_imp_days += 1
        base = eval_df[["mint", "mt", "day", "max_x", "final_x"]].copy()
        for col, vals in preds.items():
            base[col] = vals
        oof_rows.append(base)
        if (i + 1) % 5 == 0:
            print(f"[{i+1}/{len(eval_days)}] day={day} elapsed={time.time()-t0:.1f}s", flush=True)

    if len(test_df):
        day_start = test_df["mt"].min()
        hist = labeled[labeled["mt"] <= day_start - 7200]
        preds, imp = predict_day(test_df, hist, day_start, args.half_life)
        imp_acc += imp
        n_imp_days += 1
        base = test_df[["mint", "mt", "day"]].copy()
        for col, vals in preds.items():
            base[col] = vals
        test_rows.append(base)
    print(f"done elapsed={time.time()-t0:.1f}s", flush=True)

    oof = pd.concat(oof_rows, ignore_index=True) if oof_rows else pd.DataFrame()
    test = pd.concat(test_rows, ignore_index=True) if test_rows else pd.DataFrame()
    oof.to_parquet(os.path.join(args.out_dir, "oof_preds.parquet"), index=False)
    test.to_parquet(os.path.join(args.out_dir, "test_preds.parquet"), index=False)
    if n_imp_days:
        pd.DataFrame({"feature": ALL_FEATS,
                      "importance": (imp_acc / n_imp_days).astype(np.float64)}
                     ).to_csv(os.path.join(args.out_dir, "feature_importance.csv"), index=False)

    if len(oof):
        for k in LEVELS:
            y = (oof["max_x"] >= k).to_numpy().astype(float)
            pl = oof[f"p_lgbm_{k}"].to_numpy()
            ps = oof[f"p_surv_{k}"].to_numpy()
            pc = oof[f"p_cat_{k}"].to_numpy()
            blend = (pl + ps + pc) / 3.0
            print(f"k={k} logloss lgbm={_logloss(y, pl):.4f} surv={_logloss(y, ps):.4f} "
                  f"cat={_logloss(y, pc):.4f} blend={_logloss(y, blend):.4f} | "
                  f"brier lgbm={_brier(y, pl):.4f} surv={_brier(y, ps):.4f} "
                  f"cat={_brier(y, pc):.4f} blend={_brier(y, blend):.4f}", flush=True)


if __name__ == "__main__":
    main()
