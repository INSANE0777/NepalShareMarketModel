"""XGBoost prediction — single model per horizon."""
import os
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timedelta

from features import build_features, ExternalData, SEQ_LEN

BASE = Path(__file__).parent
DATA_DIR = BASE / "data" / "prices"
XGB_DIR = BASE / "models" / "xgb"


def _get_available_horizons():
    horizons = []
    if not XGB_DIR.exists():
        return horizons
    for f in sorted(os.listdir(XGB_DIR)):
        if f.startswith("model_") and f.endswith("d.json"):
            horizons.append(int(f.replace("model_", "").replace("d.json", "")))
    return sorted(horizons)


def _is_trading_day(date):
    return date.weekday() not in [5, 6]


def _next_trading_days(start, n):
    days = []
    d = start + timedelta(days=1)
    while len(days) < n:
        if _is_trading_day(d):
            days.append(d)
        d += timedelta(days=1)
    return days


def _load_models(h):
    """Load XGBoost direction + price models for horizon h."""
    import xgboost as xgb

    tag = f"{h}d"
    clf_path = XGB_DIR / f"model_{tag}.json"
    reg_path = XGB_DIR / f"model_{tag}_price.json"

    clf = xgb.XGBClassifier()
    if clf_path.exists():
        clf.load_model(str(clf_path))
    else:
        return None, None

    reg = xgb.XGBRegressor()
    if reg_path.exists():
        reg.load_model(str(reg_path))
    return clf, reg


def predict(symbol, days=None):
    safe = symbol.replace("/", "-")
    filepath = DATA_DIR / f"{safe}.csv"
    if not filepath.exists():
        return f"No data found for {symbol}"

    available = _get_available_horizons()
    if not available:
        return "No models found. Run: python nepse_predictor.py xgboost"

    # Load scaler
    import torch
    mlp_path = BASE / "models" / f"model_{available[0]}d.pt"
    if mlp_path.exists():
        ckpt = torch.load(mlp_path, weights_only=False, map_location="cpu")
        fmean, fstd = ckpt["fmean"], ckpt["fstd"]
    else:
        from dataset import load_cache
        _, _, _, _, fmean, fstd = load_cache(horizons=[available[0]])

    ext = ExternalData()
    df = pd.read_csv(filepath)
    features, closes, dates = build_features(df, symbol, ext)

    if len(features) < SEQ_LEN:
        return f"Not enough data for {symbol} ({len(features)} rows, need {SEQ_LEN})"

    recent = np.clip((features[-SEQ_LEN:] - fmean) / fstd, -5, 5)
    x_input = recent[-1:].astype(np.float32)

    current_price = float(closes[-1])
    last_date = pd.Timestamp(dates[-1])
    date_str = last_date.strftime("%Y-%m-%d")
    future_days = _next_trading_days(last_date, max(available))

    if days is not None:
        h = days if days in available else min(available, key=lambda x: abs(x - days))
        if days not in available:
            print(f"\nNote: No model for {days} days. Using {h}-day model.")
        clf, reg = _load_models(h)
        if clf is None:
            return f"No model for {h}d horizon"
        prob = clf.predict_proba(x_input)[0, 1]
        pred_ret = float(reg.predict(x_input)[0]) if reg is not None else 0.0
        pred_price = current_price * (1 + pred_ret)
        direction = "UP" if prob > 0.5 else "DOWN"
        confidence = prob if direction == "UP" else 1 - prob
        future_date = future_days[h - 1] if h <= len(future_days) else None
        date_label = future_date.strftime("%Y-%m-%d (%a)") if future_date else f"+{h}d"

        print(f"\n{symbol} - Current: Rs. {current_price:.2f} ({date_str})")
        print(f"Target: {date_label} ({h} trading days ahead)")
        print(f"Direction: {direction} ({confidence:.1%} confidence)")
        print(f"Predicted Price: Rs. {pred_price:.2f} ({pred_ret*100:+.2f}%)")
        return {"symbol": symbol, "days": h, "direction": direction,
                "confidence": confidence, "price": pred_price, "return": pred_ret,
                "model_type": "xgboost"}

    else:
        print(f"\n{symbol} - Current: Rs. {current_price:.2f} ({date_str})")
        print(f"{'Days':>5} {'Date':>14} {'Direction':>9} {'Conf':>7} {'Pred Price':>12} {'Change':>8}")
        print("-" * 60)

        for h in available:
            clf, reg = _load_models(h)
            if clf is None:
                continue
            prob = clf.predict_proba(x_input)[0, 1]
            pred_ret = float(reg.predict(x_input)[0]) if reg is not None else 0.0
            pred_price = current_price * (1 + pred_ret)
            direction = "UP" if prob > 0.5 else "DOWN"
            confidence = prob if direction == "UP" else 1 - prob
            future_date = future_days[h - 1] if h <= len(future_days) else None
            date_label = future_date.strftime("%b %d (%a)") if future_date else f"+{h}d"
            print(f"{h:>5} {date_label:>14} {direction:>9} {confidence:>6.1%} Rs.{pred_price:>9.2f} {pred_ret*100:>+7.2f}%")

        return {"symbol": symbol, "current_price": current_price}
