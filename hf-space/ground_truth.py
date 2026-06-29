"""Ground truth tracker — compare predictions vs actual outcomes.

Usage:
  python ground_truth.py record              # Record today's predictions as pending
  python ground_truth.py evaluate            # Evaluate pending predictions against actuals
  python ground_truth.py report              # Show rolling accuracy report
  python ground_truth.py evaluate --date 2025-07-01  # Evaluate specific date
"""
import sys, os, json, argparse
from pathlib import Path
from datetime import datetime, date, timedelta

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).parent
LOG_DIR = BASE / "logs"
DATA_DIR = BASE / "data" / "prices"
GT_FILE = LOG_DIR / "ground_truth.jsonl"
os.makedirs(LOG_DIR, exist_ok=True)


def _is_trading_day(d):
    return d.weekday() not in [5, 6]


def _trading_days_between(start, end):
    days = []
    d = start
    while d <= end:
        if _is_trading_day(d):
            days.append(d)
        d += timedelta(days=1)
    return days


def record_pending():
    """Record today's predictions as pending evaluation."""
    log_file = LOG_DIR / "predictions.jsonl"
    if not log_file.exists():
        print("No prediction logs found.")
        return

    today = date.today().isoformat()
    lines = log_file.read_text().strip().split("\n")
    pending = []
    for line in lines:
        try:
            rec = json.loads(line)
            if rec.get("date") == today and "predicted_direction" in rec:
                pending.append(rec)
        except:
            continue

    if not pending:
        print(f"No predictions found for {today}.")
        return

    # Write pending evaluations
    with open(GT_FILE, "a", encoding="utf-8") as f:
        for rec in pending:
            entry = {
                "prediction_date": today,
                "symbol": rec["symbol"],
                "horizon_days": rec.get("horizon_days", 1),
                "predicted_direction": rec["predicted_direction"],
                "probability_up": rec.get("probability_up"),
                "predicted_return": rec.get("predicted_return"),
                "last_price": rec.get("last_price"),
                "actual_direction": None,
                "actual_price": None,
                "actual_return": None,
                "evaluated": False,
                "recorded_at": datetime.now().isoformat(),
            }
            f.write(json.dumps(entry) + "\n")

    print(f"Recorded {len(pending)} predictions for evaluation on {today}.")


def evaluate_pending(target_date=None):
    """Evaluate pending predictions against actual price data."""
    if not GT_FILE.exists():
        print("No ground truth file found. Run 'record' first.")
        return

    lines = GT_FILE.read_text().strip().split("\n")
    entries = []
    for line in lines:
        try:
            entries.append(json.loads(line))
        except:
            continue

    pending = [e for e in entries if not e.get("evaluated")]
    if target_date:
        pending = [e for e in pending if e["prediction_date"] == target_date]

    if not pending:
        print("No pending evaluations.")
        return

    evaluated = 0
    for entry in pending:
        sym = entry["symbol"]
        pred_date = datetime.strptime(entry["prediction_date"], "%Y-%m-%d").date()
        horizon = entry["horizon_days"]
        last_price = entry.get("last_price")

        if last_price is None:
            continue

        # Find the actual price after horizon trading days
        csv_path = DATA_DIR / f"{sym}.csv"
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        if "Date" not in df.columns or "Close" not in df.columns:
            continue

        df["Date"] = pd.to_datetime(df["Date"])
        future_days = _trading_days_between(pred_date + timedelta(days=1), pred_date + timedelta(days=horizon * 3))
        future_dates = [d for d in future_days if d.strftime("%Y-%m-%d") in df["Date"].dt.strftime("%Y-%m-%d").values]

        if not future_dates:
            continue

        # Use the target date or the closest available
        target_idx = min(horizon - 1, len(future_dates) - 1)
        target_date_actual = future_dates[target_idx]
        actual_row = df[df["Date"] == target_date_actual]
        if actual_row.empty:
            continue

        actual_price = float(actual_row["Close"].iloc[0])
        actual_return = (actual_price - last_price) / last_price
        actual_direction = "UP" if actual_price > last_price else "DOWN"

        entry["actual_direction"] = actual_direction
        entry["actual_price"] = round(actual_price, 2)
        entry["actual_return"] = round(actual_return, 4)
        entry["evaluated"] = True
        entry["correct"] = entry["predicted_direction"] == actual_direction
        entry["evaluated_at"] = datetime.now().isoformat()
        evaluated += 1

    # Rewrite file with updated entries
    with open(GT_FILE, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")

    print(f"Evaluated {evaluated} predictions.")


def report():
    """Show rolling accuracy report from ground truth data."""
    if not GT_FILE.exists():
        print("No ground truth data found.")
        return

    lines = GT_FILE.read_text().strip().split("\n")
    entries = []
    for line in lines:
        try:
            entries.append(json.loads(line))
        except:
            continue

    evaluated = [e for e in entries if e.get("evaluated")]
    if not evaluated:
        print("No evaluated predictions yet.")
        return

    # Overall accuracy
    correct = sum(1 for e in evaluated if e.get("correct"))
    total = len(evaluated)
    print(f"\n{'='*60}")
    print(f"GROUND TRUTH REPORT")
    print(f"{'='*60}")
    print(f"Total evaluated: {total}")
    print(f"Correct: {correct} ({correct/total:.1%})")
    print(f"Incorrect: {total - correct} ({(total-correct)/total:.1%})")

    # By horizon
    print(f"\nBy horizon:")
    by_horizon = {}
    for e in evaluated:
        h = e["horizon_days"]
        by_horizon.setdefault(h, {"c": 0, "t": 0})
        by_horizon[h]["t"] += 1
        if e.get("correct"):
            by_horizon[h]["c"] += 1
    for h in sorted(by_horizon):
        d = by_horizon[h]
        print(f"  {h:>2}d: {d['c']}/{d['t']} = {d['c']/d['t']:.1%}")

    # By prediction date (rolling)
    print(f"\nBy prediction date:")
    by_date = {}
    for e in evaluated:
        d = e["prediction_date"]
        by_date.setdefault(d, {"c": 0, "t": 0})
        by_date[d]["t"] += 1
        if e.get("correct"):
            by_date[d]["c"] += 1
    for d in sorted(by_date):
        dd = by_date[d]
        print(f"  {d}: {dd['c']}/{dd['t']} = {dd['c']/dd['t']:.1%}")

    # By direction
    up_entries = [e for e in evaluated if e["predicted_direction"] == "UP"]
    down_entries = [e for e in evaluated if e["predicted_direction"] == "DOWN"]
    if up_entries:
        up_correct = sum(1 for e in up_entries if e.get("correct"))
        print(f"\nUP predictions:   {up_correct}/{len(up_entries)} = {up_correct/len(up_entries):.1%}")
    if down_entries:
        down_correct = sum(1 for e in down_entries if e.get("correct"))
        print(f"DOWN predictions: {down_correct}/{len(down_entries)} = {down_correct/len(down_entries):.1%}")

    # Confidence calibration
    print(f"\nConfidence calibration:")
    for lo, hi in [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.0)]:
        conf_entries = [e for e in evaluated if lo <= e.get("probability_up", 0.5) <= hi or lo <= (1 - e.get("probability_up", 0.5)) <= hi]
        if conf_entries:
            conf_correct = sum(1 for e in conf_entries if e.get("correct"))
            print(f"  conf {lo:.1f}-{hi:.1f}: {conf_correct}/{len(conf_entries)} = {conf_correct/len(conf_entries):.1%}")

    # Recent accuracy (last 5 dates)
    recent_dates = sorted(by_date.keys())[-5:]
    if len(recent_dates) > 1:
        recent_correct = sum(by_date[d]["c"] for d in recent_dates)
        recent_total = sum(by_date[d]["t"] for d in recent_dates)
        print(f"\nLast {len(recent_dates)} trading days: {recent_correct}/{recent_total} = {recent_correct/recent_total:.1%}")

    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Ground truth tracker")
    parser.add_argument("action", choices=["record", "evaluate", "report"])
    parser.add_argument("--date", help="Target date (YYYY-MM-DD)")
    args = parser.parse_args()

    if args.action == "record":
        record_pending()
    elif args.action == "evaluate":
        evaluate_pending(args.date)
    elif args.action == "report":
        report()


if __name__ == "__main__":
    main()
