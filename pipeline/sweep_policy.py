"""pipeline/sweep_policy.py - causal policy sweep + gated submissions."""
import os, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore")
OUT = "pipeline/out"
KS = [3, 4, 5, 7, 10]
CAL_DAYS = 14
GRIDS = [[3], [3, 4], [3, 4, 5], [3, 5, 7], [3, 4, 5, 7, 10]]
MARGINS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, "petro"]
MODELS = ["lgbm", "surv", "cat", "blend_ls", "blend_sc", "blend_all"]
CALIB = ["raw", "platt"]
MISS = ["const", "huber", "huber_iso"]
K34 = np.array([3, 4])
K345 = np.array([3, 4, 5])


def _monotone(P):
    return np.minimum.accumulate(P, axis=1)


def _pnl(row, tp, k):
    if tp == 0:
        return 0.0
    if row["max_x"] >= tp:
        return float(tp - 1.3)
    return max(float(row["final_x"]) - 1.3, -1.0)


def _blend(src, name):
    if name in ("lgbm", "surv", "cat"):
        return {k: src[f"p_{name}_{k}"].values for k in KS}
    a, b = name.split("_", 1)
    if a == "ls":
        m = ["lgbm", "surv"]
    elif a == "sc":
        m = ["surv", "cat"]
    else:
        m = ["lgbm", "surv", "cat"]
    w = 1.0 / len(m)
    return {k: sum(w * src[f"p_{p}_{k}"].values for p in m) for k in KS}


def _platt_fit(idx, src, ks):
    fit = {}
    for k in ks:
        p = np.clip(src[f"p_lgbm_{k}"].values[idx], 1e-5, 1 - 1e-5)
        X = np.log(p / (1 - p)).reshape(-1, 1)
        y = (src["max_x"].values[idx] >= k).astype(int)
        if len(np.unique(y)) < 2:
            fit[k] = None
            continue
        fit[k] = LogisticRegression(C=1.0).fit(X, y)
    return fit


def _platt_apply(fit, src, idx, ks):
    P = np.zeros((len(idx), len(ks)))
    for j, k in enumerate(ks):
        p = np.clip(src[f"p_lgbm_{k}"].values[idx], 1e-5, 1 - 1e-5)
        if fit[k] is None:
            P[:, j] = p
        else:
            P[:, j] = fit[k].predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]
    return _monotone(P)


def _iso_fit(idx, src, ks):
    fit = {}
    for k in ks:
        m = src["max_x"].values[idx] < k
        if m.sum() < 20:
            fit[k] = None
            continue
        y = np.clip(src["final_x"].values[idx][m] - 1.3, -1.0, k - 1.3)
        fit[k] = IsotonicRegression(y_min=-1.0, y_max=float(k) - 1.3,
                                    out_of_bounds="clip").fit(src[f"h_huber_{k}"].values[idx][m], y)
    return fit


def _iso_apply(fit, src, idx, k):
    if fit[k] is None:
        return src[f"h_huber_{k}"].values[idx]
    return fit[k].transform(src[f"h_huber_{k}"].values[idx])


def _daily_pnl(src, idx, probs, hp, grid, margin):
    d = src["day"].values[idx]
    mx = src["max_x"].values[idx]
    fx = src["final_x"].values[idx]
    out = []
    for dd in np.unique(d):
        m = d == dd
        g = np.array(grid)
        cols = [list(KS).index(k) for k in g]
        Pg = probs[m][:, cols]
        Hg = np.stack([hp[k][m] for k in g], axis=1)
        if margin == "petro":
            mg = np.where(g <= 5, 0.275, 0.025)
        else:
            mg = np.full(len(g), margin)
        EV = Pg * (g[None, :] - 1.3) + (1.0 - Pg) * Hg
        excess = EV - mg[None, :]
        n_rows = len(Pg)
        tp = np.zeros(n_rows, dtype=int)
        if excess.size > 0 and np.max(excess) > 0:
            masked = np.where(excess > 0, EV, -1e9)
            best_j = np.argmax(masked, axis=1)
            has_any = (excess > 0).any(axis=1)
            tp = np.where(has_any, g[best_j], 0)
        pnl = np.where(tp == 0, 0.0,
                       np.where(mx[m] >= tp, tp - 1.3, np.maximum(fx[m] - 1.3, -1.0)))
        out.append((float(pnl.sum()), int((tp > 0).sum()), pnl))
    return out


def _rstats(daily):
    arr = np.array([x[0] for x in daily])
    n = len(arr)
    if n >= 14:
        sums = arr[-14:].sum()
        rs = [arr[i - 14:i].sum() for i in range(14, n + 1)]
        r14_mean, r14_med, r14_min, r14_pp = float(np.mean(rs)), float(np.median(rs)), float(np.min(rs)), float(np.mean(np.array(rs) > 0))
        last14 = float(arr[-14:].sum())
    else:
        r14_mean = r14_med = r14_min = r14_pp = last14 = float(arr.sum())
    buys = sum(x[1] for x in daily)
    allp = np.concatenate([x[2] for x in daily]) if daily else np.array([0.0])
    no_tok = float(allp.sum() - (allp.max() if len(allp) else 0.0))
    no_day = float(arr.sum() - (arr.max() if len(arr) else 0.0))
    hit_rate = float(np.mean([x[1] for x in daily])) if daily else 0.0
    return dict(buys=buys, buys_day=buys / n, hit_rate=hit_rate,
                no_top1_tok=no_tok, no_top1_day=no_day, r14_mean=r14_mean, r14_med=r14_med,
                r14_min=r14_min, r14_pct_pos=r14_pp, last14_pnl=last14)


def main():
    oof = pd.read_parquet(f"{OUT}/oof_preds.parquet")
    test = pd.read_parquet(f"{OUT}/test_preds.parquet")
    ref = pd.read_csv("test.csv")
    days = np.sort(oof["day"].unique())
    ev = days[CAL_DAYS:]
    ev_idx = oof["day"].isin(ev).values
    src_o = oof
    src_t = test

    # pre-compute model sources (raw, monotone per day)
    raw_src = {}
    for name in MODELS:
        raw_src[name] = _blend(src_o, name)
    # per-day monotone raw
    day_mon = {}
    for name in MODELS:
        P = np.column_stack([np.clip(raw_src[name][k], 1e-5, 1 - 1e-5) for k in KS])
        day_mon[name] = _monotone(P)

    # causal Platt + Isotonic per eval day
    platt_cache, iso_cache = {}, {}
    for di, d in enumerate(ev):
        prior = np.where(days < d)[0]
        prior_rows = oof["day"].isin(set(days[prior])).values
        platt_cache[d] = _platt_fit(prior_rows, src_o, KS)
        iso_cache[d] = _iso_fit(prior_rows, src_o, KS)

    # per-day calibrated prob matrices (eval rows only)
    ev_rows = np.where(ev_idx)[0]
    dvals = oof["day"].values[ev_rows]
    platt_mat, raw_mat = {}, {}
    for name in MODELS:
        raw_mat[name] = day_mon[name][ev_rows]
        cal = np.zeros_like(raw_mat[name])
        for i, d in enumerate(dvals):
            cal[i] = _platt_apply(platt_cache[d], src_o, ev_rows[i:i + 1], KS)[0]
        platt_mat[name] = cal

    # miss payoff per eval day
    hp_cache = {}
    for name in ["const", "huber", "huber_iso"]:
        mat = {}
        for k in KS:
            arr = np.empty(len(ev_rows))
            for i, d in enumerate(dvals):
                if name == "const":
                    arr[i] = src_o[f"h_const_{k}"].values[ev_rows[i]]
                elif name == "huber":
                    arr[i] = src_o[f"h_huber_{k}"].values[ev_rows[i]]
                else:
                    arr[i] = _iso_apply(iso_cache[d], src_o, ev_rows[i:i + 1], k)[0]
            mat[k] = arr
        hp_cache[name] = mat

    # ---- Diagnostics 1: calibration table ----
    print("\n=== CALIBRATION / DISCRIMINATION (eval days) ===")
    mx = src_o["max_x"].values[ev_rows]
    rows = []
    for name in ["lgbm", "surv", "cat", "blend_sc", "blend_all"]:
        for cal in ["raw", "platt"]:
            P = raw_mat[name] if cal == "raw" else platt_mat[name]
            rec = {"model": name, "cal": cal}
            for k in [3, 4, 5, 7]:
                j = KS.index(k)
                p = P[:, j]
                y = (mx >= k).astype(float)
                rec[f"logloss_{k}"] = float(np.mean(-y * np.log(np.clip(p, 1e-9, 1)) - (1 - y) * np.log(np.clip(1 - p, 1e-9, 1))))
                rec[f"brier_{k}"] = float(np.mean((p - y) ** 2))
            for k in [3, 4]:
                j = KS.index(k)
                p = P[:, j]
                top = p >= np.quantile(p, 0.99)
                rec[f"top1_mean_{k}"] = float(p[top].mean())
                rec[f"top1_hit_{k}"] = float((mx[top] >= k).mean())
            rows.append(rec)
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- Diagnostics 2: miss payoff RMSE/MAE ----
    print("\n=== MISS PAYOFF (max_x < k) ===")
    fx = src_o["final_x"].values[ev_rows]
    mrows = []
    for k in [3, 4, 5]:
        m = mx < k
        y = np.clip(fx[m] - 1.3, -1.0, k - 1.3)
        for name in ["const", "huber", "huber_iso"]:
            pred = hp_cache[name][k][m]
            mrows.append({"k": k, "payoff": name,
                         "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
                         "mae": float(np.mean(np.abs(pred - y)))})
    print(pd.DataFrame(mrows).to_string(index=False))

    # ---- Diagnostics 3: policy sweep ----
    print("\n=== POLICY SWEEP ===")
    results = []
    for name in MODELS:
        for cal in CALIB:
            probs = raw_mat[name] if cal == "raw" else platt_mat[name]
            for miss in MISS:
                for grid in GRIDS:
                    for margin in MARGINS:
                        daily = _daily_pnl(src_o, ev_rows, probs, hp_cache[miss], grid, margin)
                        st = _rstats(daily)
                        results.append({"model": name, "cal": cal, "miss": miss,
                                        "grid": str(grid), "margin": str(margin),
                                        "total_pnl": float(sum(x[0] for x in daily)), **st})
    sdf = pd.DataFrame(results)
    sdf.to_csv(f"{OUT}/policy_sweep.csv", index=False)

    cand = sdf[(sdf["buys"] >= 15) & (sdf["no_top1_tok"] > 0)].sort_values("r14_mean", ascending=False)
    if len(cand) < 20:
        cand = sdf[sdf["buys"] >= 10].sort_values("r14_mean", ascending=False).head(20)
    print("\n--- TOP 20 (r14_mean, buys>=15, no_top1_tok>0; fallback buys>=10) ---")
    show = cand.copy()
    show["flag_no_top1_tok"] = show["no_top1_tok"] > 0
    print(show.head(20).to_string(index=False))

    # ablation: grid=[3,4,5], margin=0.20
    ab = sdf[(sdf["grid"] == str([3, 4, 5])) & (sdf["margin"] == "0.2")].sort_values("r14_mean", ascending=False)
    print("\n--- ABLATION grid=[3,4,5], margin=0.20 ---")
    print(ab[["model", "cal", "miss", "r14_mean", "buys", "hit_rate", "no_top1_tok"]].to_string(index=False))

    # ---- Diagnostics 4: gated submissions ----
    last14 = days[-CAL_DAYS:]
    prior_rows = oof["day"].isin(set(days[days < days[-1]])).values
    fitP = _platt_fit(prior_rows, src_o, KS)
    fitI = _iso_fit(prior_rows, src_o, KS)

    def _test_probs(name):
        P = np.column_stack([np.clip(_blend(src_t, name)[k], 1e-5, 1 - 1e-5) for k in KS])
        P = _monotone(P)
        return P

    def _submit(name, cal, miss, grid, margin, path):
        P = _test_probs(name)
        if cal == "platt":
            Pc = np.zeros_like(P)
            for j, k in enumerate(KS):
                p = np.clip(_blend(src_t, name)[k], 1e-5, 1 - 1e-5)
                if fitP[k] is None:
                    Pc[:, j] = p
                else:
                    Pc[:, j] = fitP[k].predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]
            P = _monotone(Pc)
        g = np.array(grid)
        cols = [list(KS).index(k) for k in g]
        Pg = P[:, cols]
        if miss == "const":
            H = np.stack([src_t[f"h_const_{k}"].values for k in g], axis=1)
        else:
            H = np.stack([(_iso_apply(fitI, src_t, np.arange(len(src_t)), k) if miss == "huber_iso"
                          else src_t[f"h_huber_{k}"].values) for k in g], axis=1)
        if margin == "petro":
            mg = np.where(g <= 5, 0.275, 0.025)
        else:
            mg = np.full(len(g), margin)
        EV = Pg * (g[None, :] - 1.3) + (1.0 - Pg) * H
        excess = EV - mg[None, :]
        n_rows = len(Pg)
        tp = np.zeros(n_rows, dtype=int)
        if excess.size > 0 and np.max(excess) > 0:
            masked = np.where(excess > 0, EV, -1e9)
            best_j = np.argmax(masked, axis=1)
            has_any = (excess > 0).any(axis=1)
            tp = np.where(has_any, g[best_j], 0)
        out = pd.DataFrame({"mint": src_t["mint"].values, "tp": tp})
        assert list(out.columns) == ["mint", "tp"], "cols"
        assert len(out) == len(ref), f"len {len(out)} vs {len(ref)}"
        assert (out["mint"].values == ref["mint"].values).all(), "mint order"
        assert not out["tp"].isna().any(), "NaN"
        assert ((out["tp"] == 0) | ((out["tp"] >= 3) & (out["tp"] <= 100))).all(), "tp range"
        out.to_csv(path, index=False)
        buys = int((out["tp"] > 0).sum())
        print(f"[GATE PASS] {os.path.basename(path)} buys={buys} sample={out[out['tp']>0].head(5).values.tolist()}")
        return out

    def _best(sub_df, pred):
        d = sdf[pred].sort_values("r14_mean", ascending=False)
        if len(d) == 0:
            d = sdf.sort_values("r14_mean", ascending=False)
        r = d.iloc[0]
        return r["model"], r["cal"], r["miss"], eval(r["grid"]), (0.275 if r["margin"] == "petro" else float(r["margin"]))

    s1 = _best(sdf, sdf["grid"].isin([str([3]), str([3, 4])]))
    s2 = _best(sdf, sdf["grid"].isin([str([3, 4, 5]), str([3, 5, 7])]))
    s3 = _best(sdf, sdf["model"].isin(["cat", "blend_sc"]))
    s4 = _best(sdf, (sdf["model"] == "blend_all") & (sdf["cal"] == "platt"))
    print("\n=== GATED SUBMISSIONS ===")
    _submit(*s1, f"{OUT}/sub_slot1_best_l34.csv")
    _submit(*s2, f"{OUT}/sub_slot2_best_grid.csv")
    _submit(*s3, f"{OUT}/sub_slot3_cat_surv.csv")
    _submit(*s4, f"{OUT}/sub_slot4_blend_all.csv")


if __name__ == "__main__":
    main()
