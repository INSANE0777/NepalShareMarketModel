"""Ensemble training: XGBoost + LightGBM + CatBoost."""
import json, time
from pathlib import Path
import numpy as np
from dataset import load_cache
from features import HORIZONS

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models" / "xgb"
LGB_DIR = BASE / "models" / "lgb"
CAT_DIR = BASE / "models" / "cat"

def train(epochs=50, horizons=HORIZONS, rebuild=False):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LGB_DIR.mkdir(parents=True, exist_ok=True)
    CAT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cached dataset...")
    X, y_price, y_dir, symbols, fmean, fstd = load_cache(horizons=horizons)

    min_n = min(len(y_dir[h]) for h in horizons)
    X_flat = X[:min_n, -1, :]
    print(f"Data: {X_flat.shape[0]} samples, {X_flat.shape[1]} features")

    n = len(X_flat)
    indices = np.random.RandomState(42).permutation(n)
    train_idx = indices[:int(n * 0.8)]
    val_idx = indices[int(n * 0.8):int(n * 0.9)]

    X_tr, X_va = X_flat[train_idx], X_flat[val_idx]
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_va = np.nan_to_num(X_va, nan=0.0, posinf=0.0, neginf=0.0)

    import xgboost as xgb
    import lightgbm as lgb
    from catboost import CatBoostClassifier, CatBoostRegressor

    results = {}

    for h in horizons:
        tag = f"{h}d"
        y_tr_dir = y_dir[h][:min_n][train_idx].astype(int)
        y_va_dir = y_dir[h][:min_n][val_idx].astype(int)
        y_tr_price = y_price[h][:min_n][train_idx]
        y_va_price = y_price[h][:min_n][val_idx]

        print(f"\n{'='*60}")
        print(f"Training {h}-day ensemble (direction + price)")
        print(f"{'='*60}")

        # --- Direction Classifier ---
        t0 = time.time()

        # XGBoost
        xgb_clf = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="logloss",
            early_stopping_rounds=20, random_state=42, n_jobs=-1,
        )
        xgb_clf.fit(X_tr, y_tr_dir, eval_set=[(X_va, y_va_dir)], verbose=False)
        xgb_clf.save_model(str(MODEL_DIR / f"model_{tag}.json"))
        xgb_acc = (xgb_clf.predict(X_va) == y_va_dir).mean()

        # LightGBM
        lgb_clf = lgb.LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=5,
            reg_alpha=0.1, reg_lambda=1.0, objective="binary",
            random_state=42, n_jobs=-1, verbose=-1,
        )
        lgb_clf.fit(X_tr, y_tr_dir, eval_set=[(X_va, y_va_dir)],
                     callbacks=[lgb.early_stopping(20, verbose=False)])
        lgb_clf.booster_.save_model(str(LGB_DIR / f"model_{tag}.txt"))
        lgb_acc = (lgb_clf.predict(X_va) == y_va_dir).mean()

        # CatBoost
        cat_clf = CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.05,
            l2_leaf_reg=1.0, random_seed=42, verbose=0,
            early_stopping_rounds=20,
        )
        cat_clf.fit(X_tr, y_tr_dir, eval_set=(X_va, y_va_dir))
        cat_clf.save_model(str(CAT_DIR / f"model_{tag}_clf.cbm"))
        cat_acc = (cat_clf.predict(X_va) == y_va_dir).mean()

        # Ensemble (soft voting)
        xgb_prob = xgb_clf.predict_proba(X_va)[:, 1]
        lgb_prob = lgb_clf.predict_proba(X_va)[:, 1]
        cat_prob = cat_clf.predict_proba(X_va)[:, 1]
        ens_prob = (xgb_prob + lgb_prob + cat_prob) / 3
        ens_pred = (ens_prob > 0.5).astype(int)
        ens_acc = (ens_pred == y_va_dir).mean()

        t_dir = time.time() - t0

        # --- Price Regressor ---
        t0 = time.time()

        xgb_reg = xgb.XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
            objective="reg:squarederror", eval_metric="rmse",
            early_stopping_rounds=20, random_state=42, n_jobs=-1,
        )
        xgb_reg.fit(X_tr, y_tr_price, eval_set=[(X_va, y_va_price)], verbose=False)
        xgb_reg.save_model(str(MODEL_DIR / f"model_{tag}_price.json"))

        lgb_reg = lgb.LGBMRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=5,
            reg_alpha=0.1, reg_lambda=1.0, objective="regression",
            random_state=42, n_jobs=-1, verbose=-1,
        )
        lgb_reg.fit(X_tr, y_tr_price, eval_set=[(X_va, y_va_price)],
                     callbacks=[lgb.early_stopping(20, verbose=False)])
        lgb_reg.booster_.save_model(str(LGB_DIR / f"model_{tag}_price.txt"))

        cat_reg = CatBoostRegressor(
            iterations=300, depth=6, learning_rate=0.05,
            l2_leaf_reg=1.0, random_seed=42, verbose=0,
            early_stopping_rounds=20,
        )
        cat_reg.fit(X_tr, y_tr_price, eval_set=(X_va, y_va_price))
        cat_reg.save_model(str(CAT_DIR / f"model_{tag}_price.cbm"))

        # Ensemble price
        xgb_pred_p = xgb_reg.predict(X_va)
        lgb_pred_p = lgb_reg.predict(X_va)
        cat_pred_p = cat_reg.predict(X_va)
        ens_price = (xgb_pred_p + lgb_pred_p + cat_pred_p) / 3
        ens_rmse = float(np.sqrt(np.mean((ens_price - y_va_price) ** 2)))
        ens_mae = float(np.mean(np.abs(ens_price - y_va_price)))

        t_price = time.time() - t0

        imp = sorted(zip(xgb_clf.feature_names_in_ if hasattr(xgb_clf, 'feature_names_in_')
                         else [f"f{i}" for i in range(X_tr.shape[1])],
                        xgb_clf.feature_importances_), key=lambda x: -x[1])
        top3 = [n for n, _ in imp[:3]]

        print(f"  Direction: {xgb_acc:.1%} (XGB) | {lgb_acc:.1%} (LGB) | {cat_acc:.1%} (CAT) | {ens_acc:.1%} (ENS) ({t_dir:.0f}s)")
        print(f"  Price:     RMSE={ens_rmse:.6f} MAE={ens_mae:.6f} ({t_price:.0f}s)")
        print(f"  Top 3: {', '.join(top3)}")

        results[tag] = {
            "dir_acc_xgb": round(xgb_acc, 4),
            "dir_acc_lgb": round(lgb_acc, 4),
            "dir_acc_cat": round(cat_acc, 4),
            "dir_acc_ens": round(ens_acc, 4),
            "price_rmse_ens": round(ens_rmse, 6),
            "price_mae_ens": round(ens_mae, 6),
            "top_features": top3,
        }

    with open(MODEL_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("FINAL ENSEMBLE RESULTS")
    print(f"{'='*60}")
    print(f"{'Days':>5} {'XGB':>7} {'LGB':>7} {'CAT':>7} {'ENS':>7} {'Price RMSE':>12}")
    print("-" * 55)
    for tag, r in results.items():
        print(f"{tag:>5} {r['dir_acc_xgb']:>6.1%} {r['dir_acc_lgb']:>6.1%} {r['dir_acc_cat']:>6.1%} {r['dir_acc_ens']:>6.1%} {r['price_rmse_ens']:>12.6f}")

    print(f"\nModels saved to {MODEL_DIR} + {LGB_DIR} + {CAT_DIR}")


if __name__ == "__main__":
    train()
