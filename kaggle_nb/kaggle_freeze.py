import argparse, time

from pathlib import Path

import numpy as np

import pandas as pd

import lightgbm as lgb

from sklearn.isotonic import IsotonicRegression

SOURCE_COMMIT = "aa8fcfd70bda78218182c58dfa739abd24fdc087"

BASE_COLS = ["curve_n","curve_wallets","curve_buy_sol","curve_sell_sol","curve_last60",
    "amm_n","amm_wallets","amm_sol","amm_buy","amm_net","amm_ret",
    "age_s","log_dev","log_bundled","hour"]

MICRO_COLS = ["cv_failed_n","cv_failed_share","cv_feepayer_diff","cv_slot_cluster",
    "cv_buy_ratio","cv_last60_sol","cv_log_gas_mean",
    "amm_net_first10","amm_net_last10","amm_sol_first10","amm_sol_last10",
    "amm_ret_first10","amm_ret_last10","amm_max_ret","amm_off_max",
    "amm_max_dd","amm_tmax_rel","amm_liq_growth","amm_liq_off_max","amm_buy_ratio",
    "tx_net_buy_share","tx_two_sided_share","amm_flip_wallet_share",
    "amm_feepayer_diff","amm_slot_cluster","amm_log_gas_mean",
    "sn_first_slot_sol","sn_first_slot_share",
    "cr_curve_buy_sol","cr_amm_sell_sol",
    "h_top1_share","h_top5_share",
    "bundle_size","bundled_buys_count","direct_pf_invocation","log_gas_used",
    "is_cashback_enabled","name_len","name_upper_ratio",
    "mig_sol_amount","mig_fee"]

REGIME_AND_RATIO_COLS = ["amm_to_curve_sol","amm_sol_per_tx","amm_sol_per_wallet","curve_sol_per_wallet",
    "amm_net_ratio","amm_last10_share","amm_first10_share","amm_flow_accel",
    "log_age_s","log_amm_sol"]

ALL_FEATS = BASE_COLS + MICRO_COLS + REGIME_AND_RATIO_COLS

CURVE_COLS = ["mint","wallet","signing_wallet","fee_payer","direction","sol","tok","ts_rel","slot","failed","provided_gas_fee","fee"]

AMM_COLS = ["mint","signing_wallet","fee_payer","direction","sol","tok","ts_rel","new_price","slot","signature","provided_gas_fee","pool_quote_token_reserves_after","virtual_quote_reserves","coin_creator"]

PRESETS = {
    "slot1_huber_iso": dict(levels=[3,4,5], miss_mode="huber_iso", margin=0.25, half_life=25.0),
    "slot2_const_m15": dict(levels=[3,4,5], miss_mode="const", margin=0.15, half_life=25.0),
    "slot1_huber_m20": dict(levels=[3,4,5], miss_mode="huber_iso", margin=0.20, half_life=25.0),
    "ens_L5_h14d_m20": {"levels": [3.0, 3.5, 4.0, 4.5, 5.0], "miss_mode": "huber_iso", "margin": 0.20, "half_life": 25.0, "seeds": [42, 102, 202], "half_lives": [15.0, 30.0], "clf_params_mode": "exp_cv"},
}

def _detect_base_dir() -> Path:
    candidates = [
        Path("/kaggle/input/competitions/memecoins-pump-or-dump"),
        Path("/kaggle/input/memecoins-pump-or-dump"),
    ]
    for d in candidates:
        if d.exists():
            return d
    for p in Path("/kaggle/input").glob("**/train.csv"):
        return p.parent
    return Path(".")

def _load_day(base_dir, day):
    curve = pd.read_parquet(base_dir / f"day_{day}_pumpfun_all_swaps.parquet", columns=CURVE_COLS)
    curve = curve[curve["ts_rel"] <= 60]
    amm = pd.read_parquet(base_dir / f"day_{day}_pumpswap_all_swaps.parquet", columns=AMM_COLS)
    amm = amm[amm["ts_rel"] <= 60]
    return curve, amm

def _curve_features(curve):
    if curve.empty: return pd.DataFrame(columns=["mint"])
    ex = curve[curve["failed"] == 0].copy(); fail = curve[curve["failed"] == 1]
    g = ex.groupby("mint")
    cn = g.size().rename("curve_n"); cw = g["wallet"].nunique().rename("curve_wallets")
    ib = ex["direction"] == "buy"
    cbs = ex[ib].groupby("mint")["sol"].sum().rename("curve_buy_sol")
    css = ex[~ib].groupby("mint")["sol"].sum().rename("curve_sell_sol")
    l60 = ex[ex["ts_rel"] > -60]; cl60 = l60.groupby("mint").size().rename("curve_last60")
    fl = fail.groupby("mint").size().rename("cv_failed_n")
    fs = fl / (fl + cn + 1e-9)
    fpd = (ex["fee_payer"] != ex["signing_wallet"]).astype(np.int8).groupby(ex["mint"]).mean().rename("cv_feepayer_diff")
    sc = cn / (g["slot"].nunique() + 1e-9)
    br = cbs / (cbs + css + 1e-9)
    l60s = l60.groupby("mint")["sol"].sum().rename("cv_last60_sol")
    lgm = np.log1p(g["provided_gas_fee"].mean()).rename("cv_log_gas_mean")
    return pd.DataFrame({"mint": cn.index, "curve_n": cn, "curve_wallets": cw, "curve_buy_sol": cbs,
        "curve_sell_sol": css, "curve_last60": cl60, "cv_failed_n": fl, "cv_failed_share": fs,
        "cv_feepayer_diff": fpd, "cv_slot_cluster": sc, "cv_buy_ratio": br,
        "cv_last60_sol": l60s, "cv_log_gas_mean": lgm})

def _amm_features(amm, curve, creator_map):
    if amm.empty: return pd.DataFrame(columns=["mint"])
    ib = amm["direction"] == "B"; is_ = amm["direction"] == "S"
    a = amm.copy()
    a["buy_sol"] = np.where(ib, a["sol"], 0.0); a["sell_sol"] = np.where(is_, a["sol"], 0.0)
    a["net_sol"] = a["buy_sol"] - a["sell_sol"]
    a["vp"] = a["new_price"].where(a["new_price"] > 0)
    a["eff_liq"] = a["pool_quote_token_reserves_after"] + a["virtual_quote_reserves"]
    g = a.groupby("mint")
    an = g.size().rename("amm_n"); aw = g["signing_wallet"].nunique().rename("amm_wallets")
    asol = g["sol"].sum().rename("amm_sol"); abuy = g["buy_sol"].sum().rename("amm_buy")
    anet = g["net_sol"].sum().rename("amm_net")
    vp = a[a["vp"].notna()]
    if not vp.empty:
        fp = vp.groupby("mint")["vp"].first(); lp = vp.groupby("mint")["vp"].last()
        mp = vp.groupby("mint")["vp"].max()
        ret = (lp / fp); mret = (mp / fp); off = (lp / mp)
        imax = vp.groupby("mint")["vp"].idxmax()
        tmax = vp.loc[imax, "ts_rel"].groupby(vp.loc[imax, "mint"]).first()
        v2 = vp.copy(); v2["cm"] = v2.groupby("mint")["vp"].cummax()
        v2["ldd"] = np.log(v2["vp"] / v2["cm"]); mdd = v2.groupby("mint")["ldd"].min()
        ve = vp[vp["ts_rel"] <= 10]; vl = vp[vp["ts_rel"] > 50]
        le = ve.groupby("mint")["vp"].last() if not ve.empty else pd.Series(dtype=float)
        fl_ = vl.groupby("mint")["vp"].first() if not vl.empty else pd.Series(dtype=float)
        rf10 = le / fp; rl10 = lp / fl_
    else:
        fp = lp = mp = ret = mret = off = tmax = mdd = rf10 = rl10 = pd.Series(dtype=float)
    em = a["ts_rel"] <= 10; lm = a["ts_rel"] > 50
    nf10 = a[em].groupby("mint")["net_sol"].sum(); nl10 = a[lm].groupby("mint")["net_sol"].sum()
    sf10 = a[em].groupby("mint")["sol"].sum(); sl10 = a[lm].groupby("mint")["sol"].sum()
    flq = g["eff_liq"].first(); llq = g["eff_liq"].last(); mlq = g["eff_liq"].max()
    lg = llq / flq; lo = llq / mlq; abr = abuy / (asol + 1e-9)
    txa = a.groupby(["mint","signature"]).agg(tb=("buy_sol","sum"), ts=("sell_sol","sum")).reset_index()
    txa["tna"] = (txa["tb"] - txa["ts"]).abs(); txa["tt"] = txa["tb"] + txa["ts"]
    txa["tbh"] = ((txa["tb"] > 0) & (txa["ts"] > 0)).astype(np.int8)
    tm = txa.groupby("mint").agg(tns=("tna","sum"), tts=("tt","sum"), tbc=("tbh","sum"), tsc=("tbh","count"))
    tnb = tm["tns"] / (tm["tts"] + 1e-9); tts2 = tm["tbc"] / (tm["tsc"] + 1e-9)
    a["ib"] = ib.astype(np.int8); a["is"] = is_.astype(np.int8)
    wa = a.groupby(["mint","signing_wallet"]).agg(hb=("ib","max"), hs=("is","max")).reset_index()
    wa["fl"] = ((wa["hb"] == 1) & (wa["hs"] == 1)).astype(np.int8)
    fm = wa.groupby("mint").agg(fc=("fl","sum"), wc=("fl","count"))
    fws = fm["fc"] / (fm["wc"] + 1e-9)
    afd = (a["fee_payer"] != a["signing_wallet"]).astype(np.int8).groupby(a["mint"]).mean()
    asc = an / (g["slot"].nunique() + 1e-9); alg = np.log1p(g["provided_gas_fee"].mean())
    ms = g["slot"].min(); a["ms"] = a["mint"].map(ms)
    fsb = a[a["slot"] == a["ms"]].groupby("mint")["buy_sol"].sum()
    fss = fsb / (abuy + 1e-9)
    if "coin_creator" in a.columns:
        cm = (a["signing_wallet"] == a["coin_creator"])
        cas = a[cm & is_].groupby("mint")["sol"].sum()
    else: cas = pd.Series(dtype=float)
    ccb = pd.Series(dtype=float)
    if not curve.empty and creator_map is not None and len(creator_map) > 0:
        c = curve.copy()
        c["creator"] = c["mint"].map(creator_map)
        c_ok = c[c["creator"].notna()]
        c_ok = c_ok[(c_ok["direction"] == "buy") & (c_ok["failed"] == 0)]
        c_ok = c_ok[(c_ok["wallet"] == c_ok["creator"]) | (c_ok["signing_wallet"] == c_ok["creator"])]
        if not c_ok.empty:
            ccb = c_ok.groupby("mint")["sol"].sum()
    ws = a[ib].groupby(["mint","signing_wallet"])["sol"].sum().reset_index()
    if not ws.empty:
        ws = ws.sort_values(["mint","sol"], ascending=[True, False])
        ws["rk"] = ws.groupby("mint").cumcount() + 1
        t1 = ws[ws["rk"] == 1].groupby("mint")["sol"].sum(); t5 = ws[ws["rk"] <= 5].groupby("mint")["sol"].sum()
        tb = a.groupby("mint")["buy_sol"].sum()
        h1 = t1 / (tb + 1e-9); h5 = t5 / (tb + 1e-9)
    else: h1 = h5 = pd.Series(dtype=float)
    idx = an.index
    return pd.DataFrame({"mint": idx, "amm_n": an, "amm_wallets": aw, "amm_sol": asol,
        "amm_buy": abuy, "amm_net": anet, "amm_ret": ret,
        "amm_net_first10": nf10, "amm_net_last10": nl10, "amm_sol_first10": sf10, "amm_sol_last10": sl10,
        "amm_ret_first10": rf10, "amm_ret_last10": rl10, "amm_max_ret": mret, "amm_off_max": off,
        "amm_max_dd": mdd, "amm_tmax_rel": tmax, "amm_liq_growth": lg, "amm_liq_off_max": lo,
        "amm_buy_ratio": abr, "tx_net_buy_share": tnb, "tx_two_sided_share": tts2,
        "amm_flip_wallet_share": fws, "amm_feepayer_diff": afd, "amm_slot_cluster": asc,
        "amm_log_gas_mean": alg, "sn_first_slot_sol": fsb, "sn_first_slot_share": fss,
        "cr_curve_buy_sol": ccb, "cr_amm_sell_sol": cas, "h_top1_share": h1, "h_top5_share": h5})

def _base_meta(amm, curve):
    mints = pd.Index(amm["mint"].unique())
    age = amm.groupby("mint")["ts_rel"].max().reindex(mints)
    if "coin_creator" in amm.columns:
        ib = amm["direction"] == "B"
        ds = amm[(amm["signing_wallet"] == amm["coin_creator"]) & ib].groupby("mint")["sol"].sum().reindex(mints)
    else: ds = pd.Series(np.nan, index=mints)
    if not curve.empty:
        ms = curve.groupby("mint")["slot"].min(); c = curve.copy()
        c["ms"] = c["mint"].map(ms)
        fc = c[(c["slot"] == c["ms"]) & (c["direction"] == "buy") & (c["failed"] == 0)].groupby("mint").size().reindex(mints)
    else: fc = pd.Series(0.0, index=mints)
    hour = (age / 3600.0) % 24.0
    return pd.DataFrame({"mint": mints, "age_s": age, "log_dev": np.log1p(ds), "log_bundled": np.log1p(fc), "hour": hour})

def _meta_features(mint_meta, mints):
    cols = ["bundle_size","bundled_buys_count","direct_pf_invocation","log_gas_used",
            "is_cashback_enabled","name_len","name_upper_ratio","mig_sol_amount","mig_fee"]
    if mint_meta is None or mint_meta.empty:
        df = pd.DataFrame({c: np.nan for c in cols}, index=mints); df.index.name = "mint"; return df
    mm = mint_meta
    if "mint" in mm.columns: mm = mm.drop_duplicates(subset="mint", keep="first").set_index("mint")
    else:
        mm = mm.drop_duplicates(keep="first")
        if mm.index.name is None: mm.index.name = "mint"
    out = {}
    out["bundle_size"] = mm.get("bundle_size", pd.Series(np.nan, index=mm.index)).reindex(mints)
    out["bundled_buys_count"] = mm.get("bundled_buys", pd.Series(np.nan, index=mm.index)).reindex(mints)
    out["direct_pf_invocation"] = mm.get("direct_pf_invocation", pd.Series(np.nan, index=mm.index)).reindex(mints)
    out["log_gas_used"] = np.log1p(mm.get("gas_used", pd.Series(np.nan, index=mm.index)).reindex(mints))
    out["is_cashback_enabled"] = mm.get("is_cashback_enabled", pd.Series(np.nan, index=mm.index)).reindex(mints)
    tn = mm.get("name", pd.Series("", index=mm.index)).reindex(mints).fillna("")
    out["name_len"] = tn.str.len()
    out["name_upper_ratio"] = tn.str.upper().eq(tn).astype(float)
    out["mig_sol_amount"] = mm.get("sol_amount", pd.Series(np.nan, index=mm.index)).reindex(mints)
    out["mig_fee"] = mm.get("pool_migration_fee", pd.Series(np.nan, index=mm.index)).reindex(mints)
    df = pd.DataFrame(out, index=mints); df.index.name = "mint"; return df

def _compute_meta_columns(feat, mint_meta):
    mm = mint_meta
    if "mint" in mm.columns: mm = mm.set_index("mint")
    feat["day"] = pd.to_datetime(feat["mt"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    created_ts_map = mm["created_ts"].reindex(feat["mint"]).values
    dev_map = mm["dev_balance"].reindex(feat["mint"]).fillna(0).to_numpy()
    bundled_map = mm["bundled_buys"].reindex(feat["mint"]).fillna(0).to_numpy()
    name_map = mm["name"].reindex(feat["mint"]).fillna("").astype(str).str.strip()
    feat["age_s"] = (feat["mt"] - created_ts_map).astype("float64")
    feat["log_dev"] = np.log1p(np.maximum(dev_map, 0))
    feat["log_bundled"] = np.log1p(np.maximum(bundled_map, 0))
    feat["name_len"] = name_map.str.len().to_numpy(dtype="float64")
    feat["name_upper_ratio"] = name_map.map(lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1)).to_numpy(dtype="float64")
    mig_sol_map = mm["sol_amount"].reindex(feat["mint"]).fillna(0).to_numpy()
    mig_fee_map = mm["pool_migration_fee"].reindex(feat["mint"]).fillna(0).to_numpy()
    feat["mig_sol_amount"] = mig_sol_map.astype("float64") / 1e9
    feat["mig_fee"] = mig_fee_map.astype("float64") / 1e9
    feat["hour"] = (feat["mt"] // 3600) % 24

def _safe_fillna(feat):
    protected = {"day","mint","split","max_x","final_x",
        "amm_ret","amm_ret_first10","amm_ret_last10","amm_max_ret",
        "amm_off_max","amm_max_dd","amm_tmax_rel","amm_liq_growth","amm_liq_off_max"}
    for col in feat.columns:
        if col in protected: continue
        if col in ("mint","day","split"): continue
        feat[col] = pd.to_numeric(feat[col], errors="coerce").fillna(0.0).astype("float64")

def build_day_features(base_dir, day, mint_meta=None):
    def _as_mint_col(df):
        if "mint" in df.columns: df = df.reset_index(drop=True)
        else: df = df.reset_index().rename(columns={"index": "mint"})
        return df
    curve, amm = _load_day(base_dir, day)
    creator_map = None
    if mint_meta is not None and not mint_meta.empty:
        mm = mint_meta
        if "mint" in mm.columns: mm = mm.set_index("mint")
        if "creator" in mm.columns:
            creator_map = mm["creator"].dropna()
    cf = _curve_features(curve); af = _amm_features(amm, curve, creator_map); bm = _base_meta(amm, curve)
    mints = pd.Index(amm["mint"].unique()); mf = _meta_features(mint_meta, mints)
    af = _as_mint_col(af); cf = _as_mint_col(cf); bm = _as_mint_col(bm); mf = _as_mint_col(mf)
    feat = pd.DataFrame({"mint": mints})
    feat = feat.merge(af, on="mint", how="left")
    feat = feat.merge(cf, on="mint", how="left")
    feat = feat.merge(bm, on="mint", how="left")
    feat = feat.merge(mf, on="mint", how="left")
    feat["day"] = day
    return feat

def build_all_features(base_dir, cache_path=None, force=False):
    base_dir = Path(base_dir)
    days = sorted(p.name.removeprefix("day_").removesuffix("_pumpfun_all_swaps.parquet")
                  for p in base_dir.glob("day_*_pumpfun_all_swaps.parquet"))
    label_frames = []
    for fname, split in [("train_archive.csv","archive"),("train.csv","train"),("test.csv","test")]:
        fp = base_dir / fname
        if fp.exists():
            df = pd.read_csv(fp); df["split"] = split
            if split == "test": df["max_x"] = np.nan; df["final_x"] = np.nan
            label_frames.append(df)
    labels = pd.concat(label_frames, ignore_index=True)
    labels = labels.drop_duplicates(subset="mint", keep="last")
    labels["day"] = pd.to_datetime(labels["mt"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    creation = pd.read_csv(base_dir / "pumpfun_token_creation.csv").drop_duplicates(subset="mint", keep="first")
    mig = pd.read_csv(base_dir / "pfamm_migrations.csv").drop_duplicates(subset="mint", keep="first")
    mint_meta = creation.merge(mig[["mint","sol_amount","pool_migration_fee"]], on="mint", how="left")
    mint_meta = mint_meta.drop_duplicates(subset="mint", keep="first").set_index("mint")
    day_frames = []
    for idx, day in enumerate(days, 1):
        day_frames.append(build_day_features(base_dir, day, mint_meta=mint_meta))
        if idx % 10 == 0: print(f"Built features for {idx}/{len(days)} days", flush=True)
    day_feats = pd.concat(day_frames, ignore_index=True)
    if isinstance(day_feats.index, pd.Index) and day_feats.index.name == "mint":
        day_feats = day_feats.reset_index()
    elif "mint" not in day_feats.columns:
        day_feats = day_feats.reset_index()
        day_feats.columns = [c if c != "index" else "mint" for c in day_feats.columns]
    day_feats = day_feats.drop_duplicates(subset="mint", keep="last")
    feat = labels.merge(day_feats, on="mint", how="left")
    _compute_meta_columns(feat, mint_meta)
    _safe_fillna(feat)
    all_cols = list(BASE_COLS) + list(MICRO_COLS)
    for col in all_cols:
        if col not in feat.columns: feat[col] = np.nan
        feat[col] = feat[col].astype("float64")
    return feat

def add_features(df):
    df = df.copy()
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

def _lgbm_clf_params(mode="exp_cv", seed=42):
    if mode == "exp_cv":
        return dict(num_leaves=15, max_depth=4, min_child_samples=80, learning_rate=0.03,
                    n_estimators=220, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
                    reg_alpha=1.0, reg_lambda=5.0, random_state=seed, n_jobs=-1, verbosity=-1,
                    deterministic=True, force_row_wise=True)
    return dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=60,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=1.0,
                reg_lambda=5.0, random_state=seed, n_jobs=-1, verbosity=-1,
                deterministic=True, force_row_wise=True)

def _huber_params(mode="exp_cv"):
    if mode == "exp_cv":
        return dict(objective="huber", alpha=0.5, num_leaves=15, max_depth=4, min_child_samples=80,
                    learning_rate=0.03, n_estimators=160, subsample=0.7, subsample_freq=1,
                    colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, random_state=42,
                    n_jobs=-1, verbosity=-1, deterministic=True, force_row_wise=True)
    return dict(objective="huber", alpha=0.5, n_estimators=160, learning_rate=0.04,
                num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=5.0, random_state=42, n_jobs=-1, verbosity=-1,
                deterministic=True, force_row_wise=True)

def _fit_models(hist, day_start, half_life, levels, miss_mode, seeds, half_lives, iso_ymax, clf_params_mode, test_day):
    X_hist = hist[ALL_FEATS].to_numpy(dtype=np.float64)
    mt_h = hist["mt"].to_numpy()
    clf_models = {}
    for i, k in enumerate(levels):
        y = (hist["max_x"] >= k).to_numpy().astype(int)
        clf_models[k] = []
        for seed in seeds:
            for hl in half_lives:
                w0 = 0.5 ** (np.maximum(0.0, day_start - mt_h) / (hl * 86400.0))
                m = lgb.LGBMClassifier(**_lgbm_clf_params(clf_params_mode, seed))
                m.fit(X_hist, y, sample_weight=w0)
                clf_models[k].append(m)
    hub_models = {}
    iso_models = {}
    for i, k in enumerate(levels):
        mask = (hist["max_x"] < k).to_numpy()
        if miss_mode == "huber_iso":
            y_miss = np.clip(hist.loc[mask, "final_x"].to_numpy() - 1.3, -1.0, float(k) - 1.3)
            w0 = 0.5 ** (np.maximum(0.0, day_start - mt_h) / (half_life * 86400.0))
            hub = lgb.LGBMRegressor(**_huber_params(clf_params_mode))
            hub.fit(X_hist[mask], y_miss, sample_weight=w0[mask])
            hub_models[k] = hub
            labeled_days = np.sort(hist["day"].unique())
            before = [d for d in labeled_days if d < test_day][-14:]
            h_oof_all, y_miss_oof_all = [], []
            for d in before:
                d_rows = hist[hist["day"] == d]
                d_start = pd.Timestamp(d, tz="UTC").timestamp()
                sub_hist = hist[hist["mt"] <= d_start - 7200]
                m_sub = (sub_hist["max_x"] < k).to_numpy()
                m_eval = (d_rows["max_x"] < k).to_numpy()
                if m_sub.sum() >= 100 and m_eval.sum() >= 5:
                    y_sub = np.clip(sub_hist.loc[m_sub, "final_x"].to_numpy() - 1.3, -1.0, float(k) - 1.3)
                    y_eval = np.clip(d_rows.loc[m_eval, "final_x"].to_numpy() - 1.3, -1.0, float(k) - 1.3)
                    w_sub = 0.5 ** (np.maximum(0.0, d_start - sub_hist["mt"].to_numpy()) / (half_life * 86400.0))
                    hub_sub = lgb.LGBMRegressor(**_huber_params(clf_params_mode))
                    hub_sub.fit(sub_hist[ALL_FEATS].to_numpy(dtype=np.float64)[m_sub], y_sub, sample_weight=w_sub[m_sub])
                    h_oof = hub_sub.predict(d_rows[ALL_FEATS].to_numpy(dtype=np.float64)[m_eval])
                    h_oof_all.append(h_oof)
                    y_miss_oof_all.append(y_eval)
            if h_oof_all:
                iso = IsotonicRegression(y_min=-1.0, y_max=float(k) - 1.3, out_of_bounds="clip")
                iso.fit(np.concatenate(h_oof_all), np.concatenate(y_miss_oof_all))
                iso_models[k] = iso
            else:
                iso_models[k] = None
        elif miss_mode == "const":
            y_miss = np.clip(hist.loc[mask, "final_x"].to_numpy() - 1.3, -1.0, float(k) - 1.3)
            w0 = 0.5 ** (np.maximum(0.0, day_start - mt_h) / (half_life * 86400.0))
            hub_models[k] = np.average(y_miss, weights=w0[mask])
            iso_models[k] = None
        else:
            hub_models[k] = 0.0
            iso_models[k] = None
    return clf_models, hub_models, iso_models

def _score_eval(eval_df, clf_models, hub_models, iso_models, levels, miss_mode):
    X_eval = eval_df[ALL_FEATS].to_numpy(dtype=np.float64)
    P = np.zeros((len(X_eval), len(levels)))
    H = np.zeros((len(X_eval), len(levels)))
    for i, k in enumerate(levels):
        models = clf_models[k]
        prob_sum = np.zeros(len(X_eval))
        for m in models:
            prob_sum += m.predict_proba(X_eval)[:, 1]
        P[:, i] = prob_sum / len(models)
        if miss_mode == "const":
            H[:, i] = np.full(len(X_eval), hub_models[k])
        elif miss_mode == "huber_iso":
            h_raw = hub_models[k].predict(X_eval)
            if iso_models[k] is not None:
                H[:, i] = iso_models[k].transform(h_raw)
            else:
                H[:, i] = h_raw
        else:
            H[:, i] = 0.0
    P = np.minimum.accumulate(P, axis=1)
    return P, H

def _compute_tp(eval_df, clf_models, hub_models, iso_models, levels, miss_mode, margin):
    P, H = _score_eval(eval_df, clf_models, hub_models, iso_models, levels, miss_mode)
    ks = np.array(levels, dtype=np.float64)
    EV = P * (ks[None, :] - 1.3) + (1.0 - P) * H
    best = np.argmax(EV, axis=1)
    max_ev = EV[np.arange(len(EV)), best]
    tp = np.where(max_ev > margin, ks[best], 0.0)
    return tp, max_ev

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ens_L5_h14d_m20")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--cache", default="")
    args, _ = ap.parse_known_args()
    try:
        t0 = time.time()
        cfg = PRESETS[args.preset]
        levels = cfg["levels"]; miss_mode = cfg["miss_mode"]; margin = cfg["margin"]; half_life = cfg["half_life"]
        seeds = cfg.get("seeds") or [42]
        half_lives = cfg.get("half_lives") or [half_life]
        iso_ymax = cfg.get("iso_ymax")
        clf_params_mode = cfg.get("clf_params_mode", "legacy")
        base_dir = _detect_base_dir()
        df = build_all_features(base_dir, cache_path=None)
        feat_before = df.copy()
        df = add_features(df)
        labeled = df[df["split"] != "test"].copy()
        test_df = df[df["split"] == "test"].copy()
        assert test_df["mint"].is_unique
        test_day_str = test_df["day"].iloc[0]
        day_start = pd.Timestamp(test_day_str, tz="UTC").timestamp()
        cutoff = day_start - 7200
        hist = labeled[labeled["mt"] <= cutoff].copy()
        clf_models, hub_models, iso_models = _fit_models(hist, day_start, half_life, levels, miss_mode, seeds, half_lives, iso_ymax, clf_params_mode, test_day_str)
        tp, max_ev = _compute_tp(test_df, clf_models, hub_models, iso_models, levels, miss_mode, margin)
        P_full, H_full = _score_eval(test_df, clf_models, hub_models, iso_models, levels, miss_mode)
        print(f"[diag] L={P_full.mean():.4f} P_mean={P_full.mean():.4f} H_mean={H_full.mean():.4f}")
        tp_map = dict(zip(test_df["mint"].to_numpy(), tp))
        test_csv = pd.read_csv(base_dir / "test.csv")
        test_mints = set(test_csv["mint"].tolist())
        pred_mints = set(test_df["mint"].tolist())
        missing = test_mints - pred_mints
        extra = pred_mints - test_mints
        if missing:
            raise RuntimeError(f"missing mints in predictions: {missing}")
        if extra:
            raise RuntimeError(f"extra mints in predictions: {extra}")
        merged = test_csv[["mint"]].merge(pd.DataFrame({"mint": test_df["mint"].to_numpy(), "tp": tp}), on="mint", how="left", validate="one_to_one")
        assert merged["tp"].notna().all()
        assert len(merged) == len(test_csv)
        assert not merged["mint"].duplicated().any()
        assert np.isfinite(merged["tp"].to_numpy()).all()
        assert ((merged["tp"] == 0) | ((merged["tp"] >= 3) & (merged["tp"] <= 100))).all()
        sub = pd.DataFrame({"mint": merged["mint"].values, "tp": merged["tp"].values})
        assert list(sub.columns) == ["mint", "tp"]
        assert len(sub) == len(test_csv)
        assert (sub["mint"].values == test_csv["mint"].values).all()
        assert not sub["tp"].isna().any()
        assert ((sub["tp"] == 0) | ((sub["tp"] >= 3) & (sub["tp"] <= 100))).all()
        causal_ok = True
        if len(test_df) >= 3:
            idx_max_mt = int(test_df["mt"].idxmax())
            mint_A = test_df.loc[idx_max_mt, "mint"]
            eval_A = test_df[test_df["mint"] != mint_A].copy()
            tp_A, _ = _compute_tp(eval_A, clf_models, hub_models, iso_models, levels, miss_mode, margin)
            tp_A_map = dict(zip(eval_A["mint"].to_numpy(), tp_A))
            ok_A = True
            for mint in eval_A["mint"]:
                if tp_A_map[mint] != tp_map[mint]:
                    ok_A = False; break
            if ok_A:
                feat_A_before = feat_before[feat_before["mint"] != mint_A].copy()
                feat_A = add_features(feat_A_before)
                feat_A_test = feat_A[feat_A["split"] == "test"].reset_index(drop=True)
                eval_A_reset = eval_A.reset_index(drop=True)
                for col in ALL_FEATS:
                    a = feat_A_test[col].to_numpy(dtype=np.float64)
                    b = eval_A_reset[col].to_numpy(dtype=np.float64)
                    if not np.array_equal(a, b, equal_nan=True):
                        ok_A = False; break
            if not ok_A: causal_ok = False
            perm = np.random.RandomState(0).permutation(len(test_df))
            eval_B = test_df.iloc[perm].copy()
            tp_B, _ = _compute_tp(eval_B, clf_models, hub_models, iso_models, levels, miss_mode, margin)
            tp_B_map = dict(zip(eval_B["mint"].to_numpy(), tp_B))
            ok_B = True
            for mint in eval_B["mint"]:
                if tp_B_map[mint] != tp_map[mint]:
                    ok_B = False; break
            if not ok_B: causal_ok = False
            idx_c = len(test_df) // 3
            mint_C = test_df.iloc[idx_c]["mint"]
            if mint_C == mint_A:
                idx_c = (idx_c + 1) % len(test_df)
                mint_C = test_df.iloc[idx_c]["mint"]
            eval_C = test_df[test_df["mint"] != mint_C].copy()
            tp_C, _ = _compute_tp(eval_C, clf_models, hub_models, iso_models, levels, miss_mode, margin)
            tp_C_map = dict(zip(eval_C["mint"].to_numpy(), tp_C))
            ok_C = True
            for mint in eval_C["mint"]:
                if tp_C_map[mint] != tp_map[mint]:
                    ok_C = False; break
            if ok_C:
                feat_C_before = feat_before[feat_before["mint"] != mint_C].copy()
                feat_C = add_features(feat_C_before)
                feat_C_test = feat_C[feat_C["split"] == "test"].reset_index(drop=True)
                eval_C_reset = eval_C.reset_index(drop=True)
                for col in ALL_FEATS:
                    a = feat_C_test[col].to_numpy(dtype=np.float64)
                    b = eval_C_reset[col].to_numpy(dtype=np.float64)
                    if not np.array_equal(a, b, equal_nan=True):
                        ok_C = False; break
            if not ok_C: causal_ok = False
        if not causal_ok:
            raise RuntimeError("causality check failed")
        sub.to_csv(args.out, index=False)
        elapsed = time.time() - t0
        buys = int((tp > 0).sum())
        tp_counts = pd.Series(tp).value_counts().to_dict()
        print(f"SOURCE_COMMIT={SOURCE_COMMIT}")
        print(f"cutoff_unix={cutoff:.0f} cutoff_utc={pd.Timestamp(cutoff, unit='s', tz='UTC')}")
        print(f"train rows={len(hist)} test rows={len(test_df)}")
        print(f"ALL_FEATS={ALL_FEATS}")
        print(f"runtime_seconds={elapsed:.1f}")
        print(f"tp_value_counts={tp_counts}")
        print(f"buys={buys}")
        print(f"CAUSAL_OK={causal_ok}")
        print("FIT_OK")
    except Exception as e:
        print(f"FALLBACK_ZERO {type(e).__name__}: {e}")
        try:
            fb = pd.read_csv(_detect_base_dir() / "test.csv")
        except Exception:
            raise
        fb_sub = pd.DataFrame({"mint": fb["mint"].values, "tp": 0})
        fb_sub.to_csv(args.out, index=False)
        return

if __name__ == "__main__":
    main()
