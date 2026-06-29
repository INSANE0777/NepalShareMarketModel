"""Auto-retrain pipeline — download fresh data, retrain, validate, swap models.

Usage:
  python retrain.py                # Full pipeline
  python retrain.py --skip-download  # Skip data download, just retrain
  python retrain.py --validate-only  # Validate current models against latest data
  python retrain.py --dry-run        # Show what would happen without doing it
"""
import sys, os, json, shutil, argparse, subprocess
from pathlib import Path
from datetime import datetime, date

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models" / "xgb"
BACKUP_DIR = BASE / "models" / "backup"
LOG_DIR = BASE / "logs" / "retrain"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(BACKUP_DIR, exist_ok=True)


def log_event(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_DIR / f"retrain_{date.today()}.log", "a") as f:
        f.write(line + "\n")


def backup_models():
    """Backup current models before retraining."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = BACKUP_DIR / ts
    backup.mkdir(exist_ok=True)
    for f in MODEL_DIR.glob("model_*"):
        shutil.copy2(f, backup / f.name)
    log_event(f"Backed up {len(list(MODEL_DIR.glob('model_*')))} models to {backup}")


def download_fresh_data():
    """Download latest price data."""
    log_event("Downloading fresh price data...")
    result = subprocess.run(
        [sys.executable, "download_data.py"],
        capture_output=True, text=True, cwd=str(BASE)
    )
    if result.returncode != 0:
        log_event(f"Download failed: {result.stderr[:500]}")
        return False
    log_event("Price data download complete.")
    return True


def download_fundamentals():
    """Download latest fundamentals."""
    log_event("Downloading fundamentals...")
    result = subprocess.run(
        [sys.executable, "download_fundamentals.py"],
        capture_output=True, text=True, cwd=str(BASE)
    )
    if result.returncode != 0:
        log_event(f"Fundamentals download failed: {result.stderr[:500]}")
        return False
    log_event("Fundamentals download complete.")
    return True


def rebuild_dataset():
    """Rebuild the cached dataset from fresh data."""
    log_event("Rebuilding dataset cache...")
    result = subprocess.run(
        [sys.executable, "-c", "from dataset import rebuild_cache; rebuild_cache()"],
        capture_output=True, text=True, cwd=str(BASE)
    )
    if result.returncode != 0:
        log_event(f"Dataset rebuild failed: {result.stderr[:500]}")
        return False
    log_event("Dataset cache rebuilt.")
    return True


def retrain_models():
    """Retrain all XGBoost models."""
    log_event("Retraining XGBoost models...")
    result = subprocess.run(
        [sys.executable, "xgb_train.py"],
        capture_output=True, text=True, cwd=str(BASE), timeout=600
    )
    if result.returncode != 0:
        log_event(f"Retrain failed: {result.stderr[:500]}")
        return False
    log_event("XGBoost retrain complete.")
    return True


def validate_current():
    """Quick validation against latest data."""
    log_event("Running validation...")
    result = subprocess.run(
        [sys.executable, "scan.py"],
        capture_output=True, text=True, cwd=str(BASE), timeout=300
    )
    if result.returncode != 0:
        log_event(f"Validation failed: {result.stderr[:500]}")
        return False
    log_event("Validation complete.")
    return True


def record_retrain_result(success, details=""):
    """Record retrain result for experiment tracking."""
    record = {
        "timestamp": datetime.now().isoformat(),
        "success": success,
        "details": details,
        "models": {},
    }
    for f in MODEL_DIR.glob("model_*d.json"):
        tag = f.stem.replace("model_", "")
        record["models"][tag] = {
            "size_kb": round(f.stat().st_size / 1024, 1),
            "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
        }

    with open(LOG_DIR / "retrain_history.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Auto-retrain pipeline")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    log_event("=" * 60)
    log_event("AUTO-RETRAIN PIPELINE STARTED")
    log_event("=" * 60)

    if args.validate_only:
        validate_current()
        return

    if args.dry_run:
        log_event("DRY RUN — no changes will be made")
        log_event("Steps: backup → download → rebuild → retrain → validate")
        return

    steps = [
        ("backup", backup_models),
        ("download_prices", download_fresh_data),
        ("download_fundamentals", download_fundamentals),
        ("rebuild_dataset", rebuild_dataset),
        ("retrain_models", retrain_models),
        ("validate", validate_current),
    ]

    if args.skip_download:
        steps = [(n, f) for n, f in steps if n not in ("download_prices", "download_fundamentals")]

    success = True
    for name, fn in steps:
        log_event(f"Step: {name}")
        try:
            result = fn()
            if result is False:
                success = False
                log_event(f"Step {name} failed — aborting pipeline")
                break
        except Exception as e:
            success = False
            log_event(f"Step {name} error: {e}")
            break

    record_retrain_result(success)
    if success:
        log_event("✅ Pipeline completed successfully")
    else:
        log_event("❌ Pipeline failed")


if __name__ == "__main__":
    main()
