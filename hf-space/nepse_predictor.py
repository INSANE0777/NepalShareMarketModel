"""
NEPSE Equity Price Prediction Model — Entry Point
==================================================
Usage:
  python nepse_predictor.py train --epochs 50 --batch-size 512       # MLP
  python nepse_predictor.py xgboost                                   # XGBoost
  python nepse_predictor.py predict --symbol NABIL                    # MLP predict
  python nepse_predictor.py predict --symbol NABIL --xgb              # XGBoost predict
  python nepse_predictor.py predict --symbol NABIL --days 2 --xgb     # specific day
  python nepse_predictor.py rebuild --epochs 50 --batch-size 512
  python nepse_predictor.py list
  python nepse_predictor.py features
  python nepse_predictor.py api                                       # Start API server
  python nepse_predictor.py validate                                  # Data validation
  python nepse_predictor.py monitor                                   # Model monitoring
  python nepse_predictor.py ground-truth report                       # Ground truth report
  python nepse_predictor.py retrain                                   # Auto-retrain
  python nepse_predictor.py daily                                     # Daily pipeline
  python nepse_predictor.py experiments list                          # Experiment tracking
"""
import os, sys
import argparse
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data" / "prices"


def main():
    parser = argparse.ArgumentParser(description="NEPSE Stock Price Predictor")
    parser.add_argument("command", choices=["train", "xgboost", "rebuild", "predict", "list", "features",
                                            "api", "validate", "monitor", "ground-truth",
                                            "retrain", "daily", "experiments"])
    parser.add_argument("--symbol", type=str, help="Stock symbol (e.g. NABIL)")
    parser.add_argument("--days", type=int, default=None, help="Predict for N trading days ahead")
    parser.add_argument("--xgb", action="store_true", help="Use XGBoost instead of MLP")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    if args.command == "train":
        from train import train
        train(epochs=args.epochs, batch_size=args.batch_size)

    elif args.command == "xgboost":
        from xgb_train import train as xgb_train
        xgb_train()

    elif args.command == "rebuild":
        from train import train
        train(epochs=args.epochs, batch_size=args.batch_size, rebuild=True)

    elif args.command == "predict":
        if not args.symbol:
            print("Please provide --symbol (e.g. --symbol NABIL)")
            return
        if args.xgb:
            from xgb_predict import predict as xgb_predict
            xgb_predict(args.symbol, days=args.days)
        else:
            from predict import predict as mlp_predict
            mlp_predict(args.symbol, days=args.days)

    elif args.command == "list":
        files = sorted(f.replace(".csv", "") for f in os.listdir(DATA_DIR) if f.endswith(".csv"))
        print(f"Available stocks ({len(files)}):")
        for i in range(0, len(files), 8):
            print("  " + "  ".join(files[i:i + 8]))

    elif args.command == "features":
        from features import ALL_FEATURE_COLS
        from features import (
            TECHNICAL_COLS, FUNDAMENTAL_COLS, SECTOR_CMP_COLS,
            HOLDING_COLS, TREND_COLS, META_COLS, MARKET_COLS,
            FLOORSHEET_COLS, SECTOR_IDX_COLS,
        )
        print(f"Total features: {len(ALL_FEATURE_COLS)}")
        for name, cols in [
            ("Technical", TECHNICAL_COLS),
            ("Fundamental", FUNDAMENTAL_COLS),
            ("Sector Comparison", SECTOR_CMP_COLS),
            ("Holdings", HOLDING_COLS),
            ("Quarterly Trends", TREND_COLS),
            ("Company Meta", META_COLS),
            ("Market (NEPSE Index)", MARKET_COLS),
            ("Floorsheet", FLOORSHEET_COLS),
            ("Sector Index", SECTOR_IDX_COLS),
        ]:
            print(f"\n  {name} ({len(cols)}):")
            for c in cols:
                print(f"    - {c}")

    elif args.command == "api":
        import uvicorn
        uvicorn.run("api:app", host="0.0.0.0", port=8766, reload=False, log_level="info")

    elif args.command == "validate":
        from validate_data import full_report
        full_report()

    elif args.command == "monitor":
        from monitor import dashboard
        dashboard()

    elif args.command == "ground-truth":
        import subprocess
        action = args.symbol or "report"  # reuse symbol arg for sub-action
        subprocess.run([sys.executable, "ground_truth.py", action])

    elif args.command == "retrain":
        import subprocess
        subprocess.run([sys.executable, "retrain.py"])

    elif args.command == "daily":
        import subprocess
        subprocess.run([sys.executable, "schedule.py", "daily"])

    elif args.command == "experiments":
        import subprocess
        action = args.symbol or "list"  # reuse symbol arg for sub-action
        subprocess.run([sys.executable, "experiments.py", action])


if __name__ == "__main__":
    main()
