"""
pipeline/features.py — Memecoins Pump-or-Dump feature engineering.

Builds BASE_COLS + MICRO_COLS for every mint across all days.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

BASE_COLS = [
    "curve_n", "curve_wallets", "curve_buy_sol", "curve_sell_sol", "curve_last60",
    "amm_n", "amm_wallets", "amm_sol", "amm_buy", "amm_net", "amm_ret",
    "age_s", "log_dev", "log_bundled", "hour",
]
MICRO_COLS = [
    "cv_failed_n", "cv_failed_share", "cv_feepayer_diff", "cv_slot_cluster",
    "cv_buy_ratio", "cv_last60_sol", "cv_log_gas_mean",
    "amm_net_first10", "amm_net_last10", "amm_sol_first10", "amm_sol_last10",
    "amm_ret_first10", "amm_ret_last10", "amm_max_ret", "amm_off_max",
    "amm_max_dd", "amm_tmax_rel", "amm_liq_growth", "amm_liq_off_max",
    "amm_buy_ratio",
    "tx_net_buy_share", "tx_two_sided_share", "amm_flip_wallet_share",
    "amm_feepayer_diff", "amm_slot_cluster", "amm_log_gas_mean",
    "sn_first_slot_sol", "sn_first_slot_share",
    "cr_curve_buy_sol", "cr_amm_sell_sol",
    "h_top1_share", "h_top5_share",
    "bundle_size", "bundled_buys_count", "direct_pf_invocation", "log_gas_used",
    "is_cashback_enabled", "name_len", "name_upper_ratio",
    "mig_sol_amount", "mig_fee",
]
ALL_FEATURE_COLS = BASE_COLS + MICRO_COLS

CURVE_COLS = ["mint","wallet","signing_wallet","fee_payer","direction","sol","tok","ts_rel","slot","failed","provided_gas_fee","fee"]
AMM_COLS = ["mint","signing_wallet","fee_payer","direction","sol","tok","ts_rel","new_price","slot","signature","provided_gas_fee","pool_quote_token_reserves_after","virtual_quote_reserves","coin_creator"]

def _detect_base_dir() -> Path:
    k = Path("/kaggle/input/competitions/memecoins-pump-or-dump")
    return k if k.exists() else Path(".")

def _load_day(base_dir: Path, day: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cp = base_dir / f"day_{day}_pumpfun_all_swaps.parquet"
    ap = base_dir / f"day_{day}_pumpswap_all_swaps.parquet"
    curve = pd.read_parquet(cp, columns=CURVE_COLS)
    curve = curve[curve["ts_rel"] <= 60]
    amm = pd.read_parquet(ap, columns=AMM_COLS)
    amm = amm[amm["ts_rel"] <= 60]
    return curve, amm

def _curve_features(curve: pd.DataFrame) -> pd.DataFrame:
    if curve.empty:
        return pd.DataFrame(columns=["mint"])
    ex = curve[curve["failed"] == 0].copy()
    fail = curve[curve["failed"] == 1]
    g = ex.groupby("mint")
    cn = g.size().rename("curve_n")
    cw = g["wallet"].nunique().rename("curve_wallets")
    ib = ex["direction"] == "buy"
    cbs = ex[ib].groupby("mint")["sol"].sum().rename("curve_buy_sol")
    css = ex[~ib].groupby("mint")["sol"].sum().rename("curve_sell_sol")
    l60 = ex[ex["ts_rel"] > -60]
    cl60 = l60.groupby("mint").size().rename("curve_last60")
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

def _amm_features(amm: pd.DataFrame) -> pd.DataFrame:
    if amm.empty:
        return pd.DataFrame(columns=["mint"])
    ib = amm["direction"] == "B"; is_ = amm["direction"] == "S"
    a = amm.copy()
    a["buy_sol"] = np.where(ib, a["sol"], 0.0)
    a["sell_sol"] = np.where(is_, a["sol"], 0.0)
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
        v2["ldd"] = np.log(v2["vp"] / v2["cm"])
        mdd = v2.groupby("mint")["ldd"].min()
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
    lg = llq / flq; lo = llq / mlq
    abr = abuy / (asol + 1e-9)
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
    asc = an / (g["slot"].nunique() + 1e-9)
    alg = np.log1p(g["provided_gas_fee"].mean())
    ms = g["slot"].min(); a["ms"] = a["mint"].map(ms)
    fsb = a[a["slot"] == a["ms"]].groupby("mint")["buy_sol"].sum()
    fss = fsb / (abuy + 1e-9)
    if "coin_creator" in a.columns:
        cm = (a["signing_wallet"] == a["coin_creator"])
        ccb = a[cm & ib].groupby("mint")["sol"].sum(); cas = a[cm & is_].groupby("mint")["sol"].sum()
    else:
        ccb = cas = pd.Series(dtype=float)
    ws = a[ib].groupby(["mint","signing_wallet"])["sol"].sum().reset_index()
    if not ws.empty:
        ws = ws.sort_values(["mint","sol"], ascending=[True, False])
        ws["rk"] = ws.groupby("mint").cumcount() + 1
        t1 = ws[ws["rk"] == 1].groupby("mint")["sol"].sum()
        t5 = ws[ws["rk"] <= 5].groupby("mint")["sol"].sum()
        tb = a.groupby("mint")["buy_sol"].sum()
        h1 = t1 / (tb + 1e-9); h5 = t5 / (tb + 1e-9)
    else:
        h1 = h5 = pd.Series(dtype=float)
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

def _base_meta(amm: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    mints = pd.Index(amm["mint"].unique())
    age = amm.groupby("mint")["ts_rel"].max().reindex(mints)
    if "coin_creator" in amm.columns:
        ib = amm["direction"] == "B"
        ds = amm[(amm["signing_wallet"] == amm["coin_creator"]) & ib].groupby("mint")["sol"].sum().reindex(mints)
    else:
        ds = pd.Series(np.nan, index=mints)
    if not curve.empty:
        ms = curve.groupby("mint")["slot"].min(); c = curve.copy()
        c["ms"] = c["mint"].map(ms)
        fc = c[(c["slot"] == c["ms"]) & (c["direction"] == "buy") & (c["failed"] == 0)].groupby("mint").size().reindex(mints)
    else:
        fc = pd.Series(0.0, index=mints)
    hour = (age / 3600.0) % 24.0
    return pd.DataFrame({"mint": mints, "age_s": age, "log_dev": np.log1p(ds), "log_bundled": np.log1p(fc), "hour": hour})

def _meta_features(mint_meta: Optional[pd.DataFrame], mints: pd.Index) -> pd.DataFrame:
    cols = ["bundle_size","bundled_buys_count","direct_pf_invocation","log_gas_used",
            "is_cashback_enabled","name_len","name_upper_ratio","mig_sol_amount","mig_fee"]
    if mint_meta is None or mint_meta.empty:
        df = pd.DataFrame({c: np.nan for c in cols}, index=mints)
        df.index.name = "mint"
        return df
    mm = mint_meta
    if "mint" in mm.columns:
        mm = mm.drop_duplicates(subset="mint", keep="first").set_index("mint")
    else:
        mm = mm.drop_duplicates(keep="first")
        if mm.index.name is None:
            mm.index.name = "mint"
    out = {}
    out["bundle_size"] = mm.get("bundle_size", pd.Series(np.nan, index=mm.index)).reindex(mints)
    out["bundled_buys_count"] = mm.get("bundled_buys_count", pd.Series(np.nan, index=mm.index)).reindex(mints)
    out["direct_pf_invocation"] = mm.get("direct_pf_invocation", pd.Series(np.nan, index=mm.index)).reindex(mints)
    out["log_gas_used"] = np.log1p(mm.get("gas_used", pd.Series(np.nan, index=mm.index)).reindex(mints))
    out["is_cashback_enabled"] = mm.get("is_cashback_enabled", pd.Series(np.nan, index=mm.index)).reindex(mints)
    tn = mm.get("token_name", pd.Series("", index=mm.index)).reindex(mints).fillna("")
    out["name_len"] = tn.str.len()
    out["name_upper_ratio"] = tn.str.upper().eq(tn).astype(float)
    out["mig_sol_amount"] = mm.get("mig_sol_amount", pd.Series(np.nan, index=mm.index)).reindex(mints)
    out["mig_fee"] = mm.get("mig_fee", pd.Series(np.nan, index=mm.index)).reindex(mints)
    df = pd.DataFrame(out, index=mints)
    df.index.name = "mint"
    return df


def _compute_meta_columns(feat: pd.DataFrame, mint_meta: pd.DataFrame) -> None:
    """Compute metadata and day columns in-place on feat."""
    mm = mint_meta
    if "mint" in mm.columns:
        mm = mm.set_index("mint")

    # day from mt
    feat["day"] = pd.to_datetime(feat["mt"], unit="s", utc=True).dt.strftime("%Y-%m-%d")

    # From pumpfun_token_creation.csv (already deduped)
    created_ts_map = mm["created_ts"].reindex(feat["mint"]).values
    dev_map = mm["dev_balance"].reindex(feat["mint"]).fillna(0).to_numpy()
    bundled_map = mm["bundled_buys"].reindex(feat["mint"]).fillna(0).to_numpy()
    name_map = mm["name"].reindex(feat["mint"]).fillna("").astype(str).str.strip()

    feat["age_s"] = (feat["mt"] - created_ts_map).astype("float64")
    feat["log_dev"] = np.log1p(np.maximum(dev_map, 0))
    feat["log_bundled"] = np.log1p(np.maximum(bundled_map, 0))
    feat["name_len"] = name_map.str.len().to_numpy(dtype="float64")
    feat["name_upper_ratio"] = name_map.map(lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1)).to_numpy(dtype="float64")

    # From pfamm_migrations.csv (already deduped)
    mig_sol_map = mm["sol_amount"].reindex(feat["mint"]).fillna(0).to_numpy()
    mig_fee_map = mm["pool_migration_fee"].reindex(feat["mint"]).fillna(0).to_numpy()
    feat["mig_sol_amount"] = mig_sol_map.astype("float64") / 1e9
    feat["mig_fee"] = mig_fee_map.astype("float64") / 1e9

    feat["hour"] = (feat["mt"] // 3600) % 24

def _safe_fillna(feat: pd.DataFrame) -> None:
    """Fill NaN with 0 for all numeric columns EXCEPT the protected ones."""
    protected = {
        "day", "mint", "split", "max_x", "final_x",
        "amm_ret", "amm_ret_first10", "amm_ret_last10", "amm_max_ret",
        "amm_off_max", "amm_max_dd", "amm_tmax_rel",
        "amm_liq_growth", "amm_liq_off_max",
    }
    for col in feat.columns:
        if col in protected:
            continue
        if col in ("mint", "day", "split"):
            continue
        feat[col] = pd.to_numeric(feat[col], errors="coerce").fillna(0.0).astype("float64")


def build_day_features(base_dir: Path, day: str, mint_meta: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Build features for a single day using day-specific parquet files in base_dir."""
    def _as_mint_col(df: pd.DataFrame) -> pd.DataFrame:
        if "mint" in df.columns:
            df = df.reset_index(drop=True)
        else:
            df = df.reset_index().rename(columns={"index": "mint"})
        return df

    day_dir = Path(base_dir)
    curve, amm = _load_day(day_dir, day)
    cf = _curve_features(curve)
    af = _amm_features(amm)
    bm = _base_meta(amm, curve)
    mints = pd.Index(amm["mint"].unique())
    mf = _meta_features(mint_meta, mints)

    af = _as_mint_col(af)
    cf = _as_mint_col(cf)
    bm = _as_mint_col(bm)
    mf = _as_mint_col(mf)

    feat = pd.DataFrame({"mint": mints})
    feat = feat.merge(af, on="mint", how="left")
    feat = feat.merge(cf, on="mint", how="left")
    feat = feat.merge(bm, on="mint", how="left")
    feat = feat.merge(mf, on="mint", how="left")
    feat["day"] = day
    return feat


def build_all_features(base_dir, cache_path=None, force=False):
    base_dir = Path(base_dir)
    if cache_path is not None and Path(cache_path).exists() and not force:
        return pd.read_parquet(cache_path)

    days = sorted(
        p.name.removeprefix("day_").removesuffix("_pumpfun_all_swaps.parquet")
        for p in base_dir.glob("day_*_pumpfun_all_swaps.parquet")
    )

    label_frames = []
    for fname, split in [("train_archive.csv", "archive"), ("train.csv", "train"), ("test.csv", "test")]:
        fp = base_dir / fname
        if fp.exists():
            df = pd.read_csv(fp)
            df["split"] = split
            if split == "test":
                df["max_x"] = np.nan
                df["final_x"] = np.nan
            label_frames.append(df)
    labels = pd.concat(label_frames, ignore_index=True)
    labels = labels.drop_duplicates(subset="mint", keep="last")
    labels["day"] = pd.to_datetime(labels["mt"], unit="s", utc=True).dt.strftime("%Y-%m-%d")

    creation_fp = base_dir / "pumpfun_token_creation.csv"
    mig_fp = base_dir / "pfamm_migrations.csv"
    creation = pd.read_csv(creation_fp).drop_duplicates(subset="mint", keep="first")
    mig = pd.read_csv(mig_fp).drop_duplicates(subset="mint", keep="first")
    mint_meta = creation.merge(mig[["mint", "sol_amount", "pool_migration_fee"]], on="mint", how="left")
    mint_meta = mint_meta.drop_duplicates(subset="mint", keep="first").set_index("mint")

    day_frames = []
    for idx, day in enumerate(days, 1):
        df_d = build_day_features(base_dir, day, mint_meta=mint_meta)
        day_frames.append(df_d)
        if idx % 10 == 0:
            print(f"Built features for {idx}/{len(days)} days", flush=True)
    day_feats = pd.concat(day_frames, ignore_index=True)
    if isinstance(day_feats.index, pd.Index) and day_feats.index.name == "mint":
        day_feats = day_feats.reset_index()
    elif "mint" not in day_feats.columns:
        day_feats = day_feats.reset_index()
        day_feats.columns = [c if c != "index" else "mint" for c in day_feats.columns]
    day_feats = day_feats.drop_duplicates(subset="mint", keep="last")

    feat = labels.merge(day_feats, on="mint", how="left")

    # Compute metadata + day columns
    _compute_meta_columns(feat, mint_meta)

    # Safe fillna (skip protected columns)
    _safe_fillna(feat)

    all_cols = list(BASE_COLS) + list(MICRO_COLS)
    for col in all_cols:
        if col not in feat.columns:
            feat[col] = np.nan
        feat[col] = feat[col].astype("float64")

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        feat.to_parquet(cp)

    return feat


def patch_meta_in_cache(base_dir, cache_path='pipeline/features_cache.parquet'):
    """
    Update ONLY the metadata + day columns in an existing cache parquet
    without re-reading swap parquets. Runs in ~2 seconds.
    """
    cache_path = Path(cache_path)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}")

    feat = pd.read_parquet(cache_path)

    base_dir = Path(base_dir)
    creation_fp = base_dir / "pumpfun_token_creation.csv"
    mig_fp = base_dir / "pfamm_migrations.csv"

    creation = pd.read_csv(creation_fp).drop_duplicates(subset="mint", keep="first")
    mig = pd.read_csv(mig_fp).drop_duplicates(subset="mint", keep="first")
    mint_meta = creation.merge(mig[["mint", "sol_amount", "pool_migration_fee"]], on="mint", how="left")
    mint_meta = mint_meta.drop_duplicates(subset="mint", keep="first").set_index("mint")

    _compute_meta_columns(feat, mint_meta)

    feat.to_parquet(cache_path)
    return feat


def main():
    import time
    t0 = time.time()
    feat = build_all_features(_detect_base_dir(), cache_path="pipeline/features_cache.parquet", force=True)
    elapsed = time.time() - t0
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"Shape: {feat.shape}")
    print("Split counts:\n", feat["split"].value_counts())
    nan_counts = feat.isna().sum().sort_values(ascending=False)
    print("Top NaN columns:\n", nan_counts.head(15))


if __name__ == "__main__":
    main()
