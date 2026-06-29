"""Prediction for individual stocks using per-horizon models."""
import os
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from datetime import timedelta

from model import NEPSEMLP
from features import build_features, ExternalData, SEQ_LEN

BASE = Path(__file__).parent
DATA_DIR = BASE / "data" / "prices"
MODEL_DIR = BASE / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_available_horizons():
    """Scan model directory for available trained models."""
    horizons = []
    if not MODEL_DIR.exists():
        return horizons
    for f in sorted(os.listdir(MODEL_DIR)):
        if f.startswith("model_") and f.endswith("d.pt"):
            h = int(f.replace("model_", "").replace("d.pt", ""))
            horizons.append(h)
    return sorted(horizons)


def _is_trading_day(date):
    """NEPSE is closed Fridays and Saturdays (Nepal weekend)."""
    # date is a pandas Timestamp
    # Friday=4, Saturday=5 in Python's weekday()
    return date.weekday() not in [4, 5]


def _next_trading_days(start_date, n):
    """Get the next n trading days after start_date."""
    days = []
    d = start_date + timedelta(days=1)
    while len(days) < n:
        if _is_trading_day(d):
            days.append(d)
        d += timedelta(days=1)
    return days


def predict(symbol, days=None):
    """Predict direction for a stock.
    If days=N is given, predict for the Nth trading day from now.
    Otherwise, show all available model predictions.
    """
    safe = symbol.replace("/", "-")
    filepath = DATA_DIR / f"{safe}.csv"
    if not filepath.exists():
        return f"No data found for {symbol}"

    ext = ExternalData()
    df = pd.read_csv(filepath)
    features, closes, dates = build_features(df, symbol, ext)

    if len(features) < SEQ_LEN:
        return f"Not enough data for {symbol} ({len(features)} rows, need {SEQ_LEN})"

    # Load scaler from any available model
    available = _get_available_horizons()
    if not available:
        return "No trained models found. Run: python nepse_predictor.py train"

    scaler_ckpt = torch.load(MODEL_DIR / f"model_{available[0]}d.pt", weights_only=False, map_location=DEVICE)
    fmean = scaler_ckpt["fmean"]
    fstd = scaler_ckpt["fstd"]
    recent = np.clip((features[-SEQ_LEN:] - fmean) / fstd, -5, 5)
    x = torch.from_numpy(recent.astype(np.float32)).unsqueeze(0).to(DEVICE)

    current_price = float(closes[-1])
    last_date = pd.Timestamp(dates[-1])
    date_str = last_date.strftime("%Y-%m-%d")

    # Compute future trading days
    future_days = _next_trading_days(last_date, max(available) if available else 10)

    if days is not None:
        # Specific day prediction
        if days not in available:
            # Find closest available model
            closest = min(available, key=lambda h: abs(h - days))
            print(f"\nNote: No model for exactly {days} days. Using {closest}-day model (closest).")
            h = closest
        else:
            h = days

        future_date = future_days[h - 1] if h <= len(future_days) else None
        date_label = future_date.strftime("%Y-%m-%d (%a)") if future_date else f"+{h} trading days"

        ckpt = torch.load(MODEL_DIR / f"model_{h}d.pt", weights_only=False, map_location=DEVICE)
        model = NEPSEMLP(ckpt["input_size"], seq_len=SEQ_LEN, horizons=[h]).to(DEVICE)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        with torch.no_grad():
            _, dirs = model(x)

        prob = dirs[0].cpu().item()
        direction = "UP" if prob > 0.5 else "DOWN"
        confidence = prob if direction == "UP" else 1 - prob

        print(f"\n{symbol} - Current: Rs. {current_price:.2f} ({date_str})")
        print(f"Target: {date_label} ({h} trading days ahead)")
        print(f"Direction: {direction}")
        print(f"Confidence: {confidence:.1%}")
        return {"symbol": symbol, "days": h, "direction": direction, "confidence": confidence}

    else:
        # Show all available models
        print(f"\n{symbol} - Current: Rs. {current_price:.2f} ({date_str})")
        print(f"{'Days':>5} {'Date':>12} {'Direction':>10} {'Confidence':>12}")
        print("-" * 45)

        for h in available:
            future_date = future_days[h - 1] if h <= len(future_days) else None
            date_label = future_date.strftime("%b %d (%a)") if future_date else f"+{h}d"

            ckpt = torch.load(MODEL_DIR / f"model_{h}d.pt", weights_only=False, map_location=DEVICE)
            model = NEPSEMLP(ckpt["input_size"], seq_len=SEQ_LEN, horizons=[h]).to(DEVICE)
            model.load_state_dict(ckpt["model_state"])
            model.eval()

            with torch.no_grad():
                _, dirs = model(x)

            prob = dirs[0].cpu().item()
            direction = "UP" if prob > 0.5 else "DOWN"
            confidence = prob if direction == "UP" else 1 - prob
            print(f"{h:>5} {date_label:>12} {direction:>10} {confidence:>11.1%}")

        return {"symbol": symbol, "current_price": current_price}
