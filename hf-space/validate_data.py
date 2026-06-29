"""Data validation — check data quality before training.

Usage:
  python validate_data.py              # Validate all price data
  python validate_data.py --fix        # Validate and fix issues
  python validate_data.py --report     # Full data quality report
"""
import sys, os, argparse
from pathlib import Path
from datetime import datetime, date

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).parent
PRICE_DIR = BASE / "data" / "prices"
FUND_DIR = BASE / "data" / "fundamentals"
FLOOR_DIR = BASE / "data" / "floorsheets"


def validate_prices(fix=False):
    """Validate all price CSV files."""
    issues = []
    files = sorted(PRICE_DIR.glob("*.csv"))
    
    for f in files:
        try:
            df = pd.read_csv(f)
            sym = f.stem
            
            # Required columns (lowercase, flexible)
            cols_lower = {c.lower() for c in df.columns}
            has_ohlc = all(c in cols_lower for c in ["date", "open", "high", "low"])
            has_price = any(c in cols_lower for c in ["close", "ltp"])
            if not has_ohlc or not has_price:
                issues.append({"file": sym, "issue": f"Missing columns. Have: {list(df.columns)}", "severity": "error"})
                continue
            
            # Normalize column names
            rename = {}
            for c in df.columns:
                if c.lower() == "ltp":
                    rename[c] = "Close"
                elif c.lower() == "qty":
                    rename[c] = "Volume"
                else:
                    rename[c] = c[0].upper() + c[1:] if c[0].islower() else c
            if rename != {c: c for c in df.columns}:
                df = df.rename(columns=rename)
            
            # Date range
            df["Date"] = pd.to_datetime(df["Date"])
            if df["Date"].isna().any():
                issues.append({"file": sym, "issue": "Invalid dates found", "severity": "error"})
            
            # Price validity
            if (df["Close"] <= 0).any():
                issues.append({"file": sym, "issue": "Non-positive Close prices", "severity": "error"})
            
            if (df["High"] < df["Low"]).any():
                issues.append({"file": sym, "issue": "High < Low on some days", "severity": "warning"})
            
            # Volume
            if (df["Volume"] < 0).any():
                issues.append({"file": sym, "issue": "Negative volume", "severity": "warning"})
            
            # Data length
            if len(df) < 200:
                issues.append({"file": sym, "issue": f"Only {len(df)} rows (< 200)", "severity": "warning"})
            
            # Duplicate dates
            if df["Date"].duplicated().any():
                issues.append({"file": sym, "issue": "Duplicate dates", "severity": "warning"})
                if fix:
                    df = df.drop_duplicates(subset=["Date"], keep="last")
                    df.to_csv(f, index=False)
            
            # Sorted by date
            if not df["Date"].is_monotonic_increasing:
                issues.append({"file": sym, "issue": "Dates not sorted", "severity": "warning"})
                if fix:
                    df = df.sort_values("Date").reset_index(drop=True)
                    df.to_csv(f, index=False)
            
            # Outlier prices (>50% single-day move)
            if len(df) > 1:
                returns = df["Close"].pct_change().abs()
                outliers = returns > 0.5
                if outliers.any():
                    count = outliers.sum()
                    issues.append({"file": sym, "issue": f"{count} days with >50% price move", "severity": "info"})
        
        except Exception as e:
            issues.append({"file": f.stem, "issue": f"Parse error: {e}", "severity": "error"})
    
    return issues


def validate_dataset():
    """Validate the cached dataset."""
    cache_path = BASE / "data" / "cached_dataset.npz"
    issues = []
    
    if not cache_path.exists():
        issues.append({"file": "cached_dataset", "issue": "Cache file not found", "severity": "error"})
        return issues
    
    try:
        data = np.load(cache_path, allow_pickle=True)
        X = data["X"]
        y_dir = data["y_dir"]
        fmean = data["fmean"]
        fstd = data["fstd"]
        
        # NaN check
        if np.isnan(X).any():
            nan_count = np.isnan(X).sum()
            issues.append({"file": "cached_dataset", "issue": f"{nan_count} NaN values in features", "severity": "error"})
        
        # Inf check
        if np.isinf(X).any():
            inf_count = np.isinf(X).sum()
            issues.append({"file": "cached_dataset", "issue": f"{inf_count} Inf values in features", "severity": "warning"})
        
        # Shape
        issues.append({"file": "cached_dataset", "issue": f"Shape: X={X.shape}, mean_acc={fmean.shape}, std_acc={fstd.shape}", "severity": "info"})
        
        # Class balance
        for h in y_dir.dtype.names:
            y = y_dir[h]
            up_ratio = y.mean()
            issues.append({"file": "cached_dataset", "issue": f"Horizon {h}: {len(y)} samples, UP={up_ratio:.1%}", "severity": "info"})
    
    except Exception as e:
        issues.append({"file": "cached_dataset", "issue": f"Load error: {e}", "severity": "error"})
    
    return issues


def full_report():
    """Full data quality report."""
    print("=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)
    
    # Price data
    price_files = list(PRICE_DIR.glob("*.csv"))
    print(f"\nPrice files: {len(price_files)}")
    
    issues = validate_prices()
    errors = [i for i in issues if i["severity"] == "error"]
    warnings = [i for i in issues if i["severity"] == "warning"]
    infos = [i for i in issues if i["severity"] == "info"]
    
    print(f"  Errors: {len(errors)}")
    print(f"  Warnings: {len(warnings)}")
    print(f"  Info: {len(infos)}")
    
    if errors:
        print(f"\nERRORS:")
        for i in errors[:10]:
            print(f"  {i['file']}: {i['issue']}")
    
    if warnings:
        print(f"\nWARNINGS:")
        for i in warnings[:10]:
            print(f"  {i['file']}: {i['issue']}")
    
    # Dataset
    print(f"\nDataset:")
    ds_issues = validate_dataset()
    for i in ds_issues:
        print(f"  {i['file']}: {i['issue']}")
    
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Data validation")
    parser.add_argument("--fix", action="store_true", help="Fix issues automatically")
    parser.add_argument("--report", action="store_true", help="Full data quality report")
    args = parser.parse_args()
    
    if args.report:
        full_report()
    else:
        issues = validate_prices(fix=args.fix)
        if issues:
            for i in issues:
                print(f"[{i['severity'].upper()}] {i['file']}: {i['issue']}")
        else:
            print("All data valid.")


if __name__ == "__main__":
    main()
