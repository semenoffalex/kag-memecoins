"""pipeline/generate_4_slots.py — generate 4 orthogonal Kaggle submission CSVs."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression

from pipeline.kaggle_freeze import (
    ALL_FEATS, add_features, _lgbm_clf_params, _huber_params,
    _detect_base_dir, build_all_features, predict_day,
)

TEST_DAY = "2026-11-24"
SLOTS = [
    ("slot2-const-m15", dict(levels=[3, 4, 5], miss_mode="const", margin=0.15, half_life=25.0)),
    ("slot3-ens-huberiso-m08", dict(levels=[3, 4, 5, 7], miss_mode="huber_iso", margin=0.08, half_life=25.0)),
    ("slot4-huberiso-m08", dict(levels=[3, 4, 5], miss_mode="huber_iso", margin=0.08, half_life=25.0)),
    ("slot5-const-m08", dict(levels=[3, 4, 5], miss_mode="const", margin=0.08, half_life=25.0)),
]


def _single(test_df, hist, test_start, cfg):
    P, H = predict_day(test_df, hist, test_start, cfg["half_life"], cfg["levels"], cfg["miss_mode"])
    ks = np.array(cfg["levels"], dtype=np.float64)
    EV = P * (ks[None, :] - 1.3) + (1.0 - P) * H
    best = np.argmax(EV, axis=1)
    max_ev = EV[np.arange(len(EV)), best]
    tp = np.where(max_ev > cfg["margin"], ks[best], 0.0)
    return tp, max_ev


def _ensemble(test_df, hist, test_start, cfg):
    seeds = [42, 102, 202]
    half_lives = [15.0, 30.0]
    n_models = len(seeds) * len(half_lives)

    # Compute huber_iso ONCE (use first seed/half_life to get H)
    P_ref, H = predict_day(test_df, hist, test_start, half_lives[0], cfg["levels"], cfg["miss_mode"])

    # Accumulate P across all seed/half_life combinations
    P_sum = P_ref.copy()
    for i, seed in enumerate(seeds):
        for j, hl in enumerate(half_lives):
            if i == 0 and j == 0:
                continue  # already added P_ref
            _lgbm_clf_params()["random_state"] = seed
            _huber_params()["random_state"] = seed
            P, _ = predict_day(test_df, hist, test_start, hl, cfg["levels"], cfg["miss_mode"])
            P_sum += P

    P = P_sum / n_models
    P = np.minimum.accumulate(P, axis=1)

    ks = np.array(cfg["levels"], dtype=np.float64)
    EV = P * (ks[None, :] - 1.3) + (1.0 - P) * H
    best = np.argmax(EV, axis=1)
    max_ev = EV[np.arange(len(EV)), best]
    tp = np.where(max_ev > cfg["margin"], ks[best], 0.0)
    return tp, max_ev


def main():
    t0 = time.time()
    base_dir = _detect_base_dir()
    df = build_all_features(base_dir, cache_path="pipeline/features_cache.parquet")
    df = add_features(df)
    labeled = df[df["split"] != "test"].copy()
    test_df = df[df["split"] == "test"].copy()
    test_start = test_df["mt"].min()
    hist = labeled[labeled["mt"] <= test_start - 7200]
    test_csv = pd.read_csv(base_dir / "test.csv")
    submit_dir = Path("submit")
    submit_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, cfg in SLOTS:
        if name == "slot3-ens-huberiso-m08":
            tp, max_ev = _ensemble(test_df, hist, test_start, cfg)
        else:
            tp, max_ev = _single(test_df, hist, test_start, cfg)
        sub = pd.DataFrame({"mint": test_csv["mint"].values, "tp": tp})
        assert list(sub.columns) == ["mint", "tp"]
        assert len(sub) == len(test_csv)
        assert (sub["mint"].values == test_csv["mint"].values).all()
        assert not sub["tp"].isna().any()
        assert ((sub["tp"] == 0) | ((sub["tp"] >= 3) & (sub["tp"] <= 100))).all()
        out_path = submit_dir / f"{name}-{TEST_DAY}.csv"
        sub.to_csv(out_path, index=False)
        buys = int((tp > 0).sum())
        tp_counts = pd.Series(tp).value_counts().to_dict()
        top5 = np.argsort(-max_ev)[:5]
        print(f"\n=== {name} ===")
        print(f"path={out_path}")
        print(f"buys={buys} tp_counts={tp_counts}")
        print("Top 5 by max EV:")
        for i in top5:
            print(f"  mint={test_df['mint'].iloc[i]} max_ev={max_ev[i]:.4f} tp={tp[i]}")
        bought = np.where(tp > 0)[0]
        print("Bought (mint, tp, ev):")
        for i in bought:
            print(f"  ({test_df['mint'].iloc[i]}, {tp[i]}, {max_ev[i]:.4f})")
        results[name] = sub

    # Pairwise uniqueness check against slot1 and slot2
    all_files = [
        submit_dir / f"slot1-huber-m20-{TEST_DAY}.csv",
        submit_dir / f"slot2-const-m15-{TEST_DAY}.csv",
    ] + [submit_dir / f"{n}-{TEST_DAY}.csv" for n, _ in SLOTS]
    all_files = [f for f in all_files if f.exists()]
    print("\n=== Pairwise uniqueness ===")
    seen = {}
    for f in all_files:
        key = f.read_bytes()
        if key in seen:
            print(f"{f.name}: DUPLICATE OF {seen[key].name}")
        else:
            seen[key] = f
            print(f"{f.name}: UNIQUE")
    print(f"\nTotal elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
