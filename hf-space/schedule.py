"""Scheduled predictions — run daily scan and record results.

Usage:
  python schedule.py scan            # Run full scan, log results
  python schedule.py daily           # Full daily pipeline: scan + ground truth + report
  python schedule.py crontab         # Print crontab line for daily 6pm run
"""
import sys, os, json, argparse, subprocess
from pathlib import Path
from datetime import datetime, date

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).parent
LOG_DIR = BASE / "logs"
SCHEDULE_LOG = LOG_DIR / "schedule.jsonl"
os.makedirs(LOG_DIR, exist_ok=True)


def run_scan():
    """Run full scan via API and save results."""
    import requests
    try:
        resp = requests.get("http://localhost:8766/scan?days=1", timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            results = data.get("results", [])
            # Save scan results
            scan_file = LOG_DIR / f"scan_{date.today()}.json"
            with open(scan_file, "w") as f:
                json.dump(data, f, indent=2)
            print(f"Scan complete: {len(results)} stocks, saved to {scan_file}")
            return True
        else:
            print(f"Scan failed: HTTP {resp.status_code}")
            return False
    except requests.ConnectionError:
        print("API not running. Start with: python run_api.py")
        return False


def run_daily():
    """Full daily pipeline."""
    today = date.today().isoformat()
    log_event(f"Daily pipeline started for {today}")

    # Step 1: Run scan
    print("\n--- Step 1: Running scan ---")
    scan_ok = run_scan()

    # Step 2: Record predictions as pending
    print("\n--- Step 2: Recording predictions ---")
    result = subprocess.run(
        [sys.executable, "ground_truth.py", "record"],
        capture_output=True, text=True, cwd=str(BASE)
    )
    print(result.stdout)
    if result.stderr:
        print(result.stderr)

    # Step 3: Evaluate previous predictions (if any)
    print("\n--- Step 3: Evaluating past predictions ---")
    result = subprocess.run(
        [sys.executable, "ground_truth.py", "evaluate"],
        capture_output=True, text=True, cwd=str(BASE)
    )
    print(result.stdout)

    # Step 4: Monitor check
    print("\n--- Step 4: Monitoring check ---")
    result = subprocess.run(
        [sys.executable, "monitor.py", "alert"],
        capture_output=True, text=True, cwd=str(BASE)
    )
    print(result.stdout)

    # Step 5: Report
    print("\n--- Step 5: Ground truth report ---")
    result = subprocess.run(
        [sys.executable, "ground_truth.py", "report"],
        capture_output=True, text=True, cwd=str(BASE)
    )
    print(result.stdout)

    # Log completion
    with open(SCHEDULE_LOG, "a") as f:
        f.write(json.dumps({
            "date": today,
            "scan_ok": scan_ok,
            "timestamp": datetime.now().isoformat(),
        }) + "\n")

    log_event("Daily pipeline complete")


def log_event(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")


def crontab_line():
    """Print crontab line for daily execution."""
    python = sys.executable
    print("""
# ─── NEPSE Daily Pipeline ───
# Run at 6:00 PM (after NEPSE market close at 3:00 PM + buffer)
0 18 * * 0-4 cd {cwd} && {python} schedule.py daily >> logs/cron.log 2>&1

# Run retrain every Sunday at 10 PM
0 22 * * 0 cd {cwd} && {python} retrain.py >> logs/cron.log 2>&1
""".format(cwd=str(BASE), python=python))
    print("Copy the above lines into your crontab: crontab -e")


def main():
    parser = argparse.ArgumentParser(description="Scheduled predictions")
    parser.add_argument("action", choices=["scan", "daily", "crontab"])
    args = parser.parse_args()

    if args.action == "scan":
        run_scan()
    elif args.action == "daily":
        run_daily()
    elif args.action == "crontab":
        crontab_line()


if __name__ == "__main__":
    main()
