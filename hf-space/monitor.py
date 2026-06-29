"""Model monitoring — detect accuracy drift and data quality issues.

Usage:
  python monitor.py status       # Current model health
  python monitor.py drift        # Check for prediction drift
  python monitor.py alert        # Check if alert thresholds are breached
  python monitor.py dashboard    # Full monitoring dashboard
"""
import sys, os, json, argparse
from pathlib import Path
from datetime import datetime, date, timedelta
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).parent
LOG_DIR = BASE / "logs"
MODEL_DIR = BASE / "models" / "xgb"
GT_FILE = LOG_DIR / "ground_truth.jsonl"

# Alert thresholds
ALERTS = {
    "min_accuracy": 0.55,         # Below this → model is broken
    "max_prediction_skew": 0.85,  # If >85% predictions are same direction → data issue
    "min_predictions_per_day": 50, # Below this → model isn't being used
    "max_error_rate": 0.10,       # Above 10% errors → system issue
}


def load_ground_truth():
    if not GT_FILE.exists():
        return []
    entries = []
    for line in GT_FILE.read_text().strip().split("\n"):
        try:
            entries.append(json.loads(line))
        except:
            continue
    return entries


def status():
    """Current model health."""
    print("=" * 60)
    print("MODEL HEALTH STATUS")
    print("=" * 60)

    # Model files
    models = list(MODEL_DIR.glob("model_*d.json"))
    print(f"\nModels: {len(models)} direction models")
    for m in sorted(models):
        size = m.stat().st_size / 1024
        mtime = datetime.fromtimestamp(m.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        print(f"  {m.name}: {size:.1f}KB, modified {mtime}")

    # Prediction logs
    log_file = LOG_DIR / "predictions.jsonl"
    if log_file.exists():
        lines = log_file.read_text().strip().split("\n")
        print(f"\nPrediction logs: {len(lines)} total entries")
        if lines:
            try:
                last = json.loads(lines[-1])
                print(f"  Last prediction: {last.get('symbol', 'unknown')} at {last.get('timestamp', 'unknown')}")
            except:
                pass

    # Ground truth
    entries = load_ground_truth()
    evaluated = [e for e in entries if e.get("evaluated")]
    pending = [e for e in entries if not e.get("evaluated")]
    print(f"\nGround truth: {len(evaluated)} evaluated, {len(pending)} pending")

    if evaluated:
        correct = sum(1 for e in evaluated if e.get("correct"))
        print(f"  Real accuracy: {correct}/{len(evaluated)} = {correct/len(evaluated):.1%}")

    print("=" * 60)


def drift_check():
    """Check for prediction drift."""
    print("=" * 60)
    print("PREDICTION DRIFT CHECK")
    print("=" * 60)

    log_file = LOG_DIR / "predictions.jsonl"
    if not log_file.exists():
        print("No prediction logs found.")
        return

    lines = log_file.read_text().strip().split("\n")
    entries = []
    for line in lines:
        try:
            entries.append(json.loads(line))
        except:
            continue

    if not entries:
        print("No entries to analyze.")
        return

    # Group by date
    by_date = {}
    for e in entries:
        d = e.get("date", "unknown")
        by_date.setdefault(d, []).append(e)

    print(f"\nPredictions by date:")
    for d in sorted(by_date):
        recs = by_date[d]
        directions = Counter(r.get("predicted_direction") for r in recs)
        up_pct = directions.get("UP", 0) / len(recs) if recs else 0
        avg_conf = np.mean([r.get("confidence", 0.5) for r in recs])
        print(f"  {d}: {len(recs):>4} predictions, UP={up_pct:.1%}, avg_conf={avg_conf:.3f}")

        # Check skew
        if up_pct > ALERTS["max_prediction_skew"] or up_pct < (1 - ALERTS["max_prediction_skew"]):
            print(f"    ⚠️  PREDICTION SKEW: {up_pct:.1%} in one direction")

    # Feature drift (check if nepse_return distribution changed)
    print(f"\nPrediction confidence distribution:")
    all_probs = [e.get("probability_up", 0.5) for e in entries if "probability_up" in e]
    if all_probs:
        probs = np.array(all_probs)
        print(f"  Mean: {probs.mean():.3f}")
        print(f"  Std:  {probs.std():.3f}")
        print(f"  Min:  {probs.min():.3f}")
        print(f"  Max:  {probs.max():.3f}")
        print(f"  Near 0.5 (0.45-0.55): {((probs > 0.45) & (probs < 0.55)).mean():.1%}")

    print("=" * 60)


def check_alerts():
    """Check if any alert thresholds are breached."""
    alerts = []

    # Check model files
    models = list(MODEL_DIR.glob("model_*d.json"))
    if not models:
        alerts.append("CRITICAL: No model files found")

    # Check prediction logs
    log_file = LOG_DIR / "predictions.jsonl"
    if log_file.exists():
        lines = log_file.read_text().strip().split("\n")
        today = date.today().isoformat()
        today_preds = [l for l in lines if today in l]
        if len(today_preds) < ALERTS["min_predictions_per_day"]:
            alerts.append(f"WARNING: Only {len(today_preds)} predictions today (min: {ALERTS['min_predictions_per_day']})")

    # Check ground truth accuracy
    entries = load_ground_truth()
    evaluated = [e for e in entries if e.get("evaluated")]
    if evaluated:
        # Last 100 predictions
        recent = evaluated[-100:]
        correct = sum(1 for e in recent if e.get("correct"))
        acc = correct / len(recent)
        if acc < ALERTS["min_accuracy"]:
            alerts.append(f"CRITICAL: Accuracy {acc:.1%} below threshold {ALERTS['min_accuracy']:.1%}")

    # Check prediction skew
    if log_file.exists():
        lines = log_file.read_text().strip().split("\n")
        today_preds = []
        for line in lines:
            try:
                rec = json.loads(line)
                if rec.get("date") == date.today().isoformat():
                    today_preds.append(rec)
            except:
                continue
        if today_preds:
            up_count = sum(1 for r in today_preds if r.get("predicted_direction") == "UP")
            up_pct = up_count / len(today_preds)
            if up_pct > ALERTS["max_prediction_skew"] or up_pct < (1 - ALERTS["max_prediction_skew"]):
                alerts.append(f"WARNING: Prediction skew {up_pct:.1%} (threshold: {ALERTS['max_prediction_skew']:.1%})")

    if alerts:
        print("🚨 ALERTS:")
        for a in alerts:
            print(f"  {a}")
    else:
        print("✅ No alerts — all systems nominal.")


def dashboard():
    """Full monitoring dashboard."""
    status()
    print()
    drift_check()
    print()
    check_alerts()


def main():
    parser = argparse.ArgumentParser(description="Model monitoring")
    parser.add_argument("action", choices=["status", "drift", "alert", "dashboard"])
    args = parser.parse_args()

    if args.action == "status":
        status()
    elif args.action == "drift":
        drift_check()
    elif args.action == "alert":
        check_alerts()
    elif args.action == "dashboard":
        dashboard()


if __name__ == "__main__":
    main()
