"""Experiment tracking — log training runs with metrics and parameters.

Usage:
  python experiments.py list              # List all logged experiments
  python experiments.py log               # Log current model state as experiment
  python experiments.py compare           # Compare experiments side-by-side
  python experiments.py best              # Show best experiment by accuracy
"""
import sys, os, json, argparse
from pathlib import Path
from datetime import datetime

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models" / "xgb"
EXPERIMENTS_FILE = BASE / "logs" / "experiments.jsonl"


def log_current():
    """Log current model state as an experiment."""
    results_file = MODEL_DIR / "results.json"
    if not results_file.exists():
        print("No results.json found. Train models first.")
        return

    results = json.loads(results_file.read_text())

    # Get best params if available
    params_file = BASE / "models" / "best_params.json"
    params = {}
    if params_file.exists():
        params = json.loads(params_file.read_text())

    experiment = {
        "timestamp": datetime.now().isoformat(),
        "name": f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "params": params if params else {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
        },
        "metrics": {},
        "model_files": {},
    }

    for horizon, data in results.items():
        experiment["metrics"][f"{horizon}d"] = {
            "test_acc": data.get("test_acc"),
            "rmse": data.get("rmse"),
            "mae": data.get("mae"),
        }
        model_file = MODEL_DIR / f"model_{horizon}d.json"
        if model_file.exists():
            experiment["model_files"][f"{horizon}d"] = {
                "size_kb": round(model_file.stat().st_size / 1024, 1),
            }

    # Primary metric: 1d accuracy
    experiment["primary_metric"] = experiment["metrics"].get("1d", {}).get("test_acc")

    EXPERIMENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(EXPERIMENTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(experiment, default=str) + "\n")

    print(f"Logged experiment: {experiment['name']}")
    print(f"  Primary metric (1d acc): {experiment['primary_metric']:.1%}")


def list_experiments():
    """List all logged experiments."""
    if not EXPERIMENTS_FILE.exists():
        print("No experiments logged yet. Run: python experiments.py log")
        return

    lines = EXPERIMENTS_FILE.read_text().strip().split("\n")
    experiments = []
    for line in lines:
        try:
            experiments.append(json.loads(line))
        except:
            continue

    if not experiments:
        print("No experiments found.")
        return

    print(f"\n{'Name':<25} {'Timestamp':<22} {'1d Acc':>8} {'5d Acc':>8} {'10d Acc':>8}")
    print("-" * 75)
    for exp in experiments:
        name = exp.get("name", "unknown")
        ts = exp.get("timestamp", "unknown")[:19]
        m1 = exp.get("metrics", {}).get("1d", {}).get("test_acc", 0)
        m5 = exp.get("metrics", {}).get("5d", {}).get("test_acc", 0)
        m10 = exp.get("metrics", {}).get("10d", {}).get("test_acc", 0)
        print(f"{name:<25} {ts:<22} {m1:>7.1%} {m5:>7.1%} {m10:>7.1%}")

    print(f"\nTotal: {len(experiments)} experiments")


def show_best():
    """Show best experiment by primary metric."""
    if not EXPERIMENTS_FILE.exists():
        print("No experiments logged.")
        return

    lines = EXPERIMENTS_FILE.read_text().strip().split("\n")
    experiments = []
    for line in lines:
        try:
            experiments.append(json.loads(line))
        except:
            continue

    if not experiments:
        return

    best = max(experiments, key=lambda e: e.get("primary_metric", 0) or 0)
    print(f"\nBest experiment: {best.get('name')}")
    print(f"  Timestamp: {best.get('timestamp')}")
    print(f"  Primary metric: {best.get('primary_metric', 0):.1%}")
    print(f"  Params: {json.dumps(best.get('params', {}), indent=4)}")
    print(f"  All metrics:")
    for k, v in best.get("metrics", {}).items():
        print(f"    {k}: acc={v.get('test_acc', 0):.1%}, rmse={v.get('rmse', 0):.4f}, mae={v.get('mae', 0):.4f}")


def compare():
    """Compare last 5 experiments."""
    if not EXPERIMENTS_FILE.exists():
        print("No experiments logged.")
        return

    lines = EXPERIMENTS_FILE.read_text().strip().split("\n")
    experiments = []
    for line in lines:
        try:
            experiments.append(json.loads(line))
        except:
            continue

    recent = experiments[-5:]
    if len(recent) < 2:
        print("Need at least 2 experiments to compare.")
        return

    print(f"\nComparing last {len(recent)} experiments:")
    for exp in recent:
        name = exp.get("name", "unknown")
        acc1 = exp.get("metrics", {}).get("1d", {}).get("test_acc", 0)
        params = exp.get("params", {})
        lr = params.get("learning_rate", "?")
        depth = params.get("max_depth", "?")
        print(f"\n  {name} (lr={lr}, depth={depth}):")
        for k, v in exp.get("metrics", {}).items():
            print(f"    {k}: acc={v.get('test_acc', 0):.1%}")


def main():
    parser = argparse.ArgumentParser(description="Experiment tracking")
    parser.add_argument("action", choices=["list", "log", "compare", "best"])
    args = parser.parse_args()

    if args.action == "list":
        list_experiments()
    elif args.action == "log":
        log_current()
    elif args.action == "compare":
        compare()
    elif args.action == "best":
        show_best()


if __name__ == "__main__":
    main()
