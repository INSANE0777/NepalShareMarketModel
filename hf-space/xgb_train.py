"""XGBoost training — direction (classification) + price (regression) per horizon."""
import os
import time
import numpy as np
import xgboost as xgb
from pathlib import Path
from sklearn.metrics import accuracy_score
import json

from dataset import load_cache
from features import ALL_FEATURE_COLS, HORIZONS, SEQ_LEN

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models" / "xgb"


def train(epochs=50, horizons=HORIZONS, rebuild=False):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cached dataset...")
    X, y_price, y_dir, symbols, fmean, fstd = load_cache(horizons=horizons)

    min_n = min(len(y_dir[h]) for h in horizons)
    X_flat = X[:min_n, -1, :]  # last day's features only
    print(f"Data: {X_flat.shape[0]} samples, {X_flat.shape[1]} features")

    n = len(X_flat)
    indices = np.random.RandomState(42).permutation(n)
    train_idx = indices[:int(n * 0.8)]
    val_idx = indices[int(n * 0.8):int(n * 0.9)]
    test_idx = indices[int(n * 0.9):]

    results = {}

    for h in horizons:
        print(f"\n{'='*60}")
        print(f"Training {h}-day XGBoost (direction + price)")
        print(f"{'='*60}")

        y = y_dir[h]
        yr = y_price[h][:min_n]
        X_tr, y_tr = X_flat[train_idx], y[train_idx]
        X_va, y_va = X_flat[val_idx], y[val_idx]
        X_te, y_te = X_flat[test_idx], y[test_idx]
        yr_tr, yr_va, yr_te = yr[train_idx], yr[val_idx], yr[test_idx]

        # Direction model
        t0 = time.time()
        clf = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="logloss",
            early_stopping_rounds=20, random_state=42, n_jobs=-1,
        )
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        clf_time = time.time() - t0
        test_acc = accuracy_score(y_te, clf.predict(X_te))
        clf.save_model(str(MODEL_DIR / f"model_{h}d.json"))

        # Price model (regression on returns)
        t0 = time.time()
        reg = xgb.XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
            objective="reg:squarederror", eval_metric="rmse",
            early_stopping_rounds=20, random_state=42, n_jobs=-1,
        )
        reg.fit(X_tr, yr_tr, eval_set=[(X_va, yr_va)], verbose=False)
        reg_time = time.time() - t0
        yr_pred = reg.predict(X_te)
        rmse = float(np.sqrt(np.mean((yr_te - yr_pred) ** 2)))
        mae = float(np.mean(np.abs(yr_te - yr_pred)))
        reg.save_model(str(MODEL_DIR / f"model_{h}d_price.json"))

        imp = dict(zip(ALL_FEATURE_COLS, clf.feature_importances_))
        imp_sorted = sorted(imp.items(), key=lambda x: x[1], reverse=True)

        print(f"  Direction: {test_acc:.1%} ({clf_time:.0f}s) | Price: RMSE={rmse:.6f} MAE={mae:.6f} ({reg_time:.0f}s)")
        print(f"  Top 3: {', '.join(n for n,_ in imp_sorted[:3])}")

        results[h] = {"test_acc": test_acc, "rmse": rmse, "mae": mae,
                       "train_time": clf_time + reg_time, "top_features": imp_sorted[:10]}

    with open(MODEL_DIR / "results.json", "w") as f:
        json.dump({str(h): {"test_acc": r["test_acc"], "rmse": r["rmse"], "mae": r["mae"],
                            "top_features": [(n, float(s)) for n, s in r["top_features"]]}
                   for h, r in results.items()}, f, indent=2)

    print(f"\n{'='*60}")
    print("FINAL XGBOOST RESULTS")
    print(f"{'='*60}")
    print(f"{'Days':>5} {'Dir Acc':>8} {'Price RMSE':>11} {'Price MAE':>10}")
    print("-" * 38)
    for h, r in results.items():
        print(f"{h:>5} {r['test_acc']:>7.1%} {r['rmse']:>11.6f} {r['mae']:>10.6f}")
    print(f"\nModels saved to {MODEL_DIR}/")
    return results
