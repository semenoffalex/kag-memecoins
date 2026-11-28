"""Level 3 only, EV margin 0.35, archive + 30-day reputation.

Kaggle script. Fit is LightGBM on the current train.csv window only.
Archive rows update lagged creator/wallet counters; they are not extra
LightGBM rows. No same-day tape columns. Embargo: prior.mt <= row.mt - 3600.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

# Fixed before any test rows are read.
LEVELS = [3]
MARGIN = 0.35
FIRST_K = None
RANDOM_STATE = 42

FEAT_BASE = [
    "curve_n", "curve_wallets", "curve_buy_sol", "curve_sell_sol", "curve_last60",
    "amm_n", "amm_wallets", "amm_sol", "amm_buy", "amm_net", "amm_ret",
    "age_s", "log_dev", "log_bundled", "hour",
]
FEAT_COLS = FEAT_BASE + ["creator_n", "creator_hit3", "wallet_n", "wallet_hit3"]
REP_COLS = ["creator_n", "creator_hit3", "wallet_n", "wallet_hit3"]


def detect_base_dir() -> Path:
    candidates = [
        Path("/kaggle/input/competitions/memecoins-pump-or-dump"),
        Path("/kaggle/input/memecoins-pump-or-dump"),
    ]
    for d in candidates:
        if d.exists():
            return d
    if Path("/kaggle/input").exists():
        for p in Path("/kaggle/input").glob("**/train.csv"):
            return p.parent
    return Path(".")


def utc_day(mt) -> pd.Series:
    return pd.to_datetime(mt, unit="s", utc=True).dt.strftime("%Y-%m-%d")


def creator_key(val):
    if pd.isna(val):
        return "__missing_creator__"
    return val


def day_features(frame: pd.DataFrame, day: str, base: Path) -> pd.DataFrame:
    mints = set(frame["mint"])
    curve_path = base / f"day_{day}_pumpfun_all_swaps.parquet"
    amm_path = base / f"day_{day}_pumpswap_all_swaps.parquet"
    out = frame.copy()

    if curve_path.exists():
        curve = pd.read_parquet(
            curve_path,
            columns=["mint", "ts_rel", "direction", "sol", "wallet", "failed"],
        )
        curve = curve[(curve["failed"] == 0) & (curve["mint"].isin(mints))]
        if not curve.empty:
            buy = curve["direction"] == "buy"
            curve_agg = pd.DataFrame({
                "curve_n": curve.groupby("mint").size(),
                "curve_wallets": curve.groupby("mint")["wallet"].nunique(),
                "curve_buy_sol": curve.loc[buy].groupby("mint")["sol"].sum(),
                "curve_sell_sol": curve.loc[~buy].groupby("mint")["sol"].sum(),
                "curve_last60": curve.assign(_l=(curve["ts_rel"] > -60).astype(np.int32))
                .groupby("mint")["_l"].sum(),
            }).reset_index()
            out = out.merge(curve_agg, on="mint", how="left")
        else:
            for c in ["curve_n", "curve_wallets", "curve_buy_sol", "curve_sell_sol", "curve_last60"]:
                out[c] = np.nan
    else:
        for c in ["curve_n", "curve_wallets", "curve_buy_sol", "curve_sell_sol", "curve_last60"]:
            out[c] = np.nan

    if amm_path.exists():
        amm = pd.read_parquet(
            amm_path,
            columns=["mint", "ts_rel", "direction", "sol", "new_price", "signing_wallet"],
        )
        amm = amm[amm["mint"].isin(mints)]
        if not amm.empty:
            is_b = amm["direction"] == "B"
            is_s = amm["direction"] == "S"
            amm_buy = is_b.groupby(amm["mint"]).mean().rename("amm_buy")
            buy_sol = amm.loc[is_b].groupby("mint")["sol"].sum()
            sell_sol = amm.loc[is_s].groupby("mint")["sol"].sum()
            amm_net = (buy_sol.sub(sell_sol, fill_value=0)).rename("amm_net")
            amm_s = amm.sort_values(["mint", "ts_rel"], kind="mergesort")
            g = amm_s.groupby("mint", sort=False)
            first_p = g["new_price"].first()
            last_p = g["new_price"].last()
            amm_ret = (last_p / first_p.replace(0, np.nan)).rename("amm_ret")
            amm_agg = pd.DataFrame({
                "amm_n": amm.groupby("mint").size(),
                "amm_wallets": amm.groupby("mint")["signing_wallet"].nunique(),
                "amm_sol": amm.groupby("mint")["sol"].sum(),
                "amm_buy": amm_buy,
                "amm_net": amm_net,
                "amm_ret": amm_ret,
            }).reset_index()
            out = out.merge(amm_agg, on="mint", how="left")
        else:
            for c in ["amm_n", "amm_wallets", "amm_sol", "amm_buy", "amm_net", "amm_ret"]:
                out[c] = np.nan
    else:
        for c in ["amm_n", "amm_wallets", "amm_sol", "amm_buy", "amm_net", "amm_ret"]:
            out[c] = np.nan

    count_sum_cols = [
        "curve_n", "curve_wallets", "curve_buy_sol", "curve_sell_sol", "curve_last60",
        "amm_n", "amm_wallets", "amm_sol", "amm_net",
    ]
    out[count_sum_cols] = out[count_sum_cols].fillna(0)
    out["amm_ret"] = out["amm_ret"].fillna(1)
    out["amm_buy"] = out["amm_buy"].fillna(0)
    out["age_s"] = out["mt"] - out["created_ts"]
    out["log_dev"] = np.log1p(out["dev_balance"])
    out["log_bundled"] = np.log1p(out["bundled_buys"])
    out["hour"] = pd.to_datetime(out["mt"], unit="s", utc=True).dt.hour
    return out


def build_wallets_by_mint(base: Path, days) -> dict:
    wallets = {}
    days = sorted(set(days))
    for i, day in enumerate(days, 1):
        path = base / f"day_{day}_pumpfun_all_swaps.parquet"
        if not path.exists():
            continue
        df_day = pd.read_parquet(path, columns=["mint", "wallet", "failed"])
        df_day = df_day[df_day["failed"] == 0]
        if df_day.empty:
            continue
        for mint, group in df_day.groupby("mint", sort=False):
            wallets[mint] = set(group["wallet"].tolist())
        if i % 10 == 0:
            print(f"wallets {i}/{len(days)} days", flush=True)
    return wallets


def add_reputation(rows: pd.DataFrame, wallets_by_mint: dict) -> pd.DataFrame:
    df = rows.copy()
    df["_ord"] = np.arange(len(df))
    df = df.sort_values(["mt", "mint"], kind="mergesort").reset_index(drop=True)
    creator_count, creator_hits = {}, {}
    wallet_count, wallet_hits = {}, {}
    ptr = 0
    n = len(df)
    creator_n = np.zeros(n, dtype=np.float64)
    creator_hit3 = np.zeros(n, dtype=np.float64)
    wallet_n = np.zeros(n, dtype=np.float64)
    wallet_hit3 = np.zeros(n, dtype=np.float64)
    mts = df["mt"].to_numpy()
    for i in range(n):
        threshold = mts[i] - 3600
        while ptr < i and mts[ptr] <= threshold:
            mx = df.at[ptr, "max_x"]
            if pd.notna(mx):
                c = creator_key(df.at[ptr, "creator"])
                creator_count[c] = creator_count.get(c, 0) + 1
                if mx >= 3:
                    creator_hits[c] = creator_hits.get(c, 0) + 1
                for w in wallets_by_mint.get(df.at[ptr, "mint"], ()):
                    wallet_count[w] = wallet_count.get(w, 0) + 1
                    if mx >= 3:
                        wallet_hits[w] = wallet_hits.get(w, 0) + 1
            ptr += 1
        c = creator_key(df.at[i, "creator"])
        c_cnt = creator_count.get(c, 0)
        creator_n[i] = c_cnt
        creator_hit3[i] = (creator_hits.get(c, 0) / c_cnt) if c_cnt else 0.0
        w_cnt = 0
        w_hit_sum = 0.0
        for w in wallets_by_mint.get(df.at[i, "mint"], ()):
            wc = wallet_count.get(w, 0)
            if wc > 0:
                w_cnt += 1
                w_hit_sum += wallet_hits.get(w, 0) / wc
        wallet_n[i] = w_cnt
        wallet_hit3[i] = (w_hit_sum / w_cnt) if w_cnt else 0.0
    df["creator_n"] = creator_n
    df["creator_hit3"] = creator_hit3
    df["wallet_n"] = wallet_n
    df["wallet_hit3"] = wallet_hit3
    return df.sort_values("_ord", kind="mergesort").drop(columns=["_ord"]).reset_index(drop=True)


def prefix_embargo_ok(rows: pd.DataFrame, wallets_by_mint: dict) -> bool:
    if len(rows) < 4:
        return True
    ranked = rows.sort_values(["mt", "mint"], kind="mergesort")
    cut = max(1, len(ranked) // 2)
    prefix = ranked.iloc[:cut].copy()
    a = add_reputation(prefix, wallets_by_mint).set_index("mint")[REP_COLS]
    b = add_reputation(ranked, wallets_by_mint).iloc[:cut].set_index("mint")[REP_COLS]
    a = a.reindex(prefix["mint"]).astype(np.float64)
    b = b.reindex(prefix["mint"]).astype(np.float64)
    return np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


def lgbm():
    return lgb.LGBMClassifier(
        n_estimators=80,
        num_leaves=15,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
        deterministic=True,
    )


def decide(train_rows: pd.DataFrame, eval_rows: pd.DataFrame):
    X_train = train_rows[FEAT_COLS].fillna(0)
    X_eval = eval_rows[FEAT_COLS].fillna(0)
    preds = {}
    h_k_vals = {}
    for k in LEVELS:
        y = (train_rows["max_x"] >= k).astype(int)
        model = lgbm()
        model.fit(X_train, y)
        preds[k] = model.predict_proba(X_eval)[:, 1]
        miss = train_rows["max_x"] < k
        if miss.any():
            h_k_vals[k] = float(np.mean(np.maximum(train_rows.loc[miss, "final_x"] - 1.3, -1.0)))
        else:
            h_k_vals[k] = -1.0
    for i in range(1, len(LEVELS)):
        preds[LEVELS[i]] = np.minimum(preds[LEVELS[i]], preds[LEVELS[i - 1]])
    n = len(eval_rows)
    tp = np.zeros(n, dtype=np.float64)
    max_ev = np.full(n, -np.inf)
    for k in LEVELS:
        P = preds[k]
        ev = P * (k - 1.3) + (1.0 - P) * h_k_vals[k]
        take = (ev > MARGIN) & (ev > max_ev)
        tp = np.where(take, float(k), tp)
        max_ev = np.maximum(max_ev, ev)
    return tp, max_ev, h_k_vals


def keep_first_k(eval_rows: pd.DataFrame, tp: np.ndarray) -> np.ndarray:
    if FIRST_K is None:
        return tp
    buy = np.flatnonzero(tp > 0)
    if buy.size <= FIRST_K:
        return tp
    mt = eval_rows["mt"].to_numpy()
    mint = eval_rows["mint"].astype(str).to_numpy()
    order = np.lexsort((mint[buy], mt[buy]))
    keep = set(buy[order[:FIRST_K]].tolist())
    out = tp.copy()
    for i in buy:
        if i not in keep:
            out[i] = 0.0
    return out


def main():
    t0 = pd.Timestamp.utcnow()
    np.random.seed(RANDOM_STATE)
    base = detect_base_dir()
    creation = pd.read_csv(base / "pumpfun_token_creation.csv").drop_duplicates(subset="mint", keep="first")
    meta_cols = [c for c in ["mint", "created_ts", "dev_balance", "bundled_buys", "creator"] if c in creation.columns]

    frames = []
    for fname, split in [("train_archive.csv", "archive"), ("train.csv", "train"), ("test.csv", "test")]:
        fp = base / fname
        if not fp.exists():
            continue
        df = pd.read_csv(fp)
        df["split"] = split
        if split == "test":
            df["max_x"] = np.nan
            df["final_x"] = np.nan
        frames.append(df)
    labels = pd.concat(frames, ignore_index=True)
    labels = labels.drop_duplicates(subset="mint", keep="last")
    labels = labels.merge(creation[meta_cols], on="mint", how="left")
    labels["day"] = utc_day(labels["mt"])

    wallets_by_mint = build_wallets_by_mint(base, labels["day"].unique())

    feat_parts = []
    feat_days = sorted(labels.loc[labels["split"].isin(["train", "test"]), "day"].unique())
    for i, day in enumerate(feat_days, 1):
        subset = labels[labels["day"] == day].copy()
        feat_parts.append(day_features(subset, day, base))
        if i % 10 == 0:
            print(f"features {i}/{len(feat_days)} days", flush=True)
    feat = pd.concat(feat_parts, ignore_index=True)

    arch = labels[labels["split"] == "archive"][["mint", "mt", "max_x", "final_x", "creator", "split", "day"]].copy()
    for c in FEAT_BASE:
        if c not in arch.columns:
            arch[c] = 0.0
    rep_in = pd.concat([arch, feat], ignore_index=True, sort=False)
    rep_in = add_reputation(rep_in, wallets_by_mint)

    if prefix_embargo_ok(rep_in, wallets_by_mint):
        print("LEAK_OK")
    else:
        print("LEAK_FAIL")

    train_rows = rep_in[rep_in["split"] == "train"].copy()
    test_rows = rep_in[rep_in["split"] == "test"].copy()
    test_csv = pd.read_csv(base / "test.csv")
    test_rows = test_csv[["mint"]].merge(test_rows, on="mint", how="left")

    tp, max_ev, h_k_vals = decide(train_rows, test_rows)
    tp = keep_first_k(test_rows, tp)

    sub = pd.DataFrame({"mint": test_csv["mint"].values, "tp": tp})
    assert list(sub.columns) == ["mint", "tp"]
    assert len(sub) == len(test_csv)
    assert (sub["mint"].values == test_csv["mint"].values).all()
    assert not sub["tp"].isna().any()
    assert ((sub["tp"] == 0) | ((sub["tp"] >= 3) & (sub["tp"] <= 100))).all()
    sub.to_csv("submission.csv", index=False)

    buys = int((tp > 0).sum())
    print(f"levels={LEVELS} margin={MARGIN} first_k={FIRST_K}")
    print(f"train rows={len(train_rows)} test rows={len(test_rows)} buys={buys}")
    print(f"h_k={h_k_vals}")
    print(f"TP counts: {pd.Series(tp).value_counts().to_dict()}")
    order = np.argsort(-max_ev, kind="stable")[:10]
    for i in order:
        print(f"  mint={test_rows['mint'].iloc[i]} max_ev={max_ev[i]:.4f} tp={tp[i]}")
    print("FIT_OK")
    print(f"elapsed_s={(pd.Timestamp.utcnow() - t0).total_seconds():.1f}")


if __name__ == "__main__":
    main()
