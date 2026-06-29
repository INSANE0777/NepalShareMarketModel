"""SQLite database — replaces JSONL files with proper storage.

Tables:
  predictions: every prediction made
  ground_truth: actual outcomes + accuracy tracking
  experiments: training run history
  daily_scans: scan summaries

Usage:
  python database.py init          # Create tables
  python database.py migrate       # Migrate existing JSONL data
  python database.py stats         # Show database stats
"""
import sys, os, json, sqlite3
from pathlib import Path
from datetime import datetime, date

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).parent
DB_PATH = BASE / "data" / "nepse.db"
LOG_DIR = BASE / "logs"


def get_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init():
    """Create all tables."""
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            horizon_days INTEGER NOT NULL,
            predicted_direction TEXT NOT NULL,
            probability_up REAL,
            predicted_return REAL,
            last_price REAL,
            predicted_price REAL,
            confidence REAL,
            model_version TEXT,
            trace_id TEXT
        );

        CREATE TABLE IF NOT EXISTS ground_truth (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER REFERENCES predictions(id),
            symbol TEXT NOT NULL,
            prediction_date TEXT NOT NULL,
            horizon_days INTEGER NOT NULL,
            predicted_direction TEXT,
            predicted_return REAL,
            last_price REAL,
            actual_direction TEXT,
            actual_price REAL,
            actual_return REAL,
            correct INTEGER,
            evaluated INTEGER DEFAULT 0,
            recorded_at TEXT,
            evaluated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            params TEXT,
            metrics TEXT,
            primary_metric REAL,
            model_files TEXT
        );

        CREATE TABLE IF NOT EXISTS daily_scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_date TEXT NOT NULL,
            horizon_days INTEGER NOT NULL,
            total_scanned INTEGER,
            successful INTEGER,
            errors INTEGER,
            latency_seconds REAL,
            up_count INTEGER,
            down_count INTEGER,
            avg_confidence REAL,
            top_stocks TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_pred_symbol ON predictions(symbol);
        CREATE INDEX IF NOT EXISTS idx_pred_timestamp ON predictions(timestamp);
        CREATE INDEX IF NOT EXISTS idx_gt_date ON ground_truth(prediction_date);
        CREATE INDEX IF NOT EXISTS idx_gt_symbol ON ground_truth(symbol);
        CREATE INDEX IF NOT EXISTS idx_gt_evaluated ON ground_truth(evaluated);
        CREATE INDEX IF NOT EXISTS idx_scan_date ON daily_scans(scan_date);
    """)
    conn.commit()
    conn.close()
    print(f"Database initialized at {DB_PATH}")


def record_prediction(sym, horizon, direction, prob, pred_ret, last_price, pred_price, confidence, model_version="", trace_id=""):
    """Insert one prediction."""
    conn = get_db()
    conn.execute("""
        INSERT INTO predictions (timestamp, symbol, horizon_days, predicted_direction,
            probability_up, predicted_return, last_price, predicted_price, confidence,
            model_version, trace_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (datetime.now().isoformat(), sym, horizon, direction, prob, pred_ret,
          last_price, pred_price, confidence, model_version, trace_id))
    conn.commit()
    pred_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return pred_id


def record_scan(results, horizon, latency_s):
    """Record a full scan result."""
    conn = get_db()
    up_count = sum(1 for r in results if r.get("predicted_direction") == "UP")
    down_count = len(results) - up_count
    avg_conf = sum(r.get("confidence", 0) for r in results) / len(results) if results else 0

    conn.execute("""
        INSERT INTO daily_scans (scan_date, horizon_days, total_scanned, successful,
            latency_seconds, up_count, down_count, avg_confidence, top_stocks)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (date.today().isoformat(), horizon, len(results), len(results),
          latency_s, up_count, down_count, avg_conf,
          json.dumps(results[:10])))  # top 10

    # Also insert individual predictions
    for r in results:
        conn.execute("""
            INSERT INTO predictions (timestamp, symbol, horizon_days, predicted_direction,
                probability_up, predicted_return, last_price, predicted_price, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (datetime.now().isoformat(), r["symbol"], horizon, r["predicted_direction"],
              r.get("probability_up"), r.get("predicted_return"), r.get("last_price"),
              r.get("predicted_price"), r.get("confidence")))

    conn.commit()
    conn.close()


def record_ground_truth(symbol, pred_date, horizon, pred_dir, pred_ret, last_price):
    """Record a prediction for future evaluation."""
    conn = get_db()
    conn.execute("""
        INSERT INTO ground_truth (symbol, prediction_date, horizon_days,
            predicted_direction, predicted_return, last_price, recorded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (symbol, pred_date, horizon, pred_dir, pred_ret, last_price, datetime.now().isoformat()))
    conn.commit()
    conn.close()


def evaluate_ground_truth(symbol, actual_dir, actual_price, pred_date=None, horizon=None):
    """Evaluate pending ground truth entries."""
    conn = get_db()
    where = "symbol = ? AND evaluated = 0"
    params = [symbol]
    if pred_date:
        where += " AND prediction_date = ?"
        params.append(pred_date)
    if horizon:
        where += " AND horizon_days = ?"
        params.append(horizon)

    rows = conn.execute(f"SELECT * FROM ground_truth WHERE {where}", params).fetchall()
    for row in rows:
        actual_ret = (actual_price - row["last_price"]) / row["last_price"] if row["last_price"] else 0
        correct = 1 if actual_dir == row["predicted_direction"] else 0
        conn.execute("""
            UPDATE ground_truth SET actual_direction = ?, actual_price = ?,
                actual_return = ?, correct = ?, evaluated = 1, evaluated_at = ?
            WHERE id = ?
        """, (actual_dir, actual_price, round(actual_ret, 4), correct,
              datetime.now().isoformat(), row["id"]))
    conn.commit()
    affected = len(rows)
    conn.close()
    return affected


def record_experiment(name, params, metrics, model_files=None):
    """Log a training experiment."""
    conn = get_db()
    primary = metrics.get("1d", {}).get("test_acc") if isinstance(metrics.get("1d"), dict) else None
    conn.execute("""
        INSERT INTO experiments (name, timestamp, params, metrics, primary_metric, model_files)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (name, datetime.now().isoformat(), json.dumps(params), json.dumps(metrics),
          primary, json.dumps(model_files or {})))
    conn.commit()
    conn.close()


def get_accuracy_report():
    """Get accuracy stats from ground truth table."""
    conn = get_db()
    rows = conn.execute("""
        SELECT * FROM ground_truth WHERE evaluated = 1
    """).fetchall()
    conn.close()

    if not rows:
        return {"total": 0, "correct": 0, "accuracy": None}

    total = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else None,
        "by_horizon": _group_accuracy(rows, "horizon_days"),
        "by_date": _group_accuracy(rows, "prediction_date"),
    }


def _group_accuracy(rows, field):
    groups = {}
    for r in rows:
        key = r[field]
        groups.setdefault(key, {"c": 0, "t": 0})
        groups[key]["t"] += 1
        if r["correct"]:
            groups[key]["c"] += 1
    return {k: {"accuracy": round(v["c"] / v["t"], 4), "total": v["t"]} for k, v in groups.items()}


def get_recent_scans(n=7):
    """Get last N daily scans."""
    conn = get_db()
    rows = conn.execute("""
        SELECT * FROM daily_scans ORDER BY scan_date DESC LIMIT ?
    """, (n,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_prediction_stats(symbol=None, days=30):
    """Get prediction statistics."""
    conn = get_db()
    if symbol:
        rows = conn.execute("""
            SELECT * FROM predictions WHERE symbol = ? AND timestamp >= date('now', ?)
            ORDER BY timestamp DESC
        """, (symbol, f"-{days} days")).fetchall()
    else:
        rows = conn.execute("""
            SELECT * FROM predictions WHERE timestamp >= date('now', ?)
            ORDER BY timestamp DESC
        """, (f"-{days} days",)).fetchall()
    conn.close()

    if not rows:
        return {"total": 0}

    up_count = sum(1 for r in rows if r["predicted_direction"] == "UP")
    return {
        "total": len(rows),
        "up_count": up_count,
        "down_count": len(rows) - up_count,
        "avg_confidence": round(sum(r["confidence"] for r in rows) / len(rows), 4) if rows else 0,
    }


def get_stock_history(symbol, limit=50):
    """Get prediction history for a stock."""
    conn = get_db()
    rows = conn.execute("""
        SELECT p.*, g.actual_direction, g.actual_price, g.correct
        FROM predictions p
        LEFT JOIN ground_truth g ON p.symbol = g.symbol AND p.timestamp LIKE g.prediction_date || '%'
        WHERE p.symbol = ?
        ORDER BY p.timestamp DESC
        LIMIT ?
    """, (symbol, limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_experiments(limit=20):
    """Get experiment history."""
    conn = get_db()
    rows = conn.execute("""
        SELECT * FROM experiments ORDER BY timestamp DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_db_stats():
    """Database statistics."""
    conn = get_db()
    stats = {}
    for table in ["predictions", "ground_truth", "experiments", "daily_scans"]:
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        stats[table] = count
    stats["db_size_kb"] = round(DB_PATH.stat().st_size / 1024, 1) if DB_PATH.exists() else 0
    conn.close()
    return stats


def migrate_jsonl():
    """Migrate existing JSONL data into SQLite."""
    conn = get_db()

    # Migrate predictions
    log_file = LOG_DIR / "predictions.jsonl"
    if log_file.exists():
        count = 0
        for line in log_file.read_text().strip().split("\n"):
            try:
                r = json.loads(line)
                conn.execute("""
                    INSERT INTO predictions (timestamp, symbol, horizon_days, predicted_direction,
                        probability_up, predicted_return, last_price, predicted_price, confidence,
                        model_version, trace_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (r.get("timestamp", ""), r.get("symbol", ""), r.get("horizon_days", 1),
                      r.get("predicted_direction", ""), r.get("probability_up", 0.5),
                      r.get("predicted_return", 0), r.get("last_price", 0),
                      r.get("predicted_price", 0), r.get("confidence", 0.5),
                      r.get("model_version", ""), r.get("trace_id", "")))
                count += 1
            except:
                continue
        print(f"Migrated {count} predictions from JSONL")

    # Migrate ground truth
    gt_file = LOG_DIR / "ground_truth.jsonl"
    if gt_file.exists():
        count = 0
        for line in gt_file.read_text().strip().split("\n"):
            try:
                r = json.loads(line)
                conn.execute("""
                    INSERT INTO ground_truth (symbol, prediction_date, horizon_days,
                        predicted_direction, predicted_return, last_price,
                        actual_direction, actual_price, actual_return, correct, evaluated,
                        recorded_at, evaluated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (r.get("symbol", ""), r.get("prediction_date", ""), r.get("horizon_days", 1),
                      r.get("predicted_direction"), r.get("predicted_return"), r.get("last_price"),
                      r.get("actual_direction"), r.get("actual_price"), r.get("actual_return"),
                      1 if r.get("correct") else 0, 1 if r.get("evaluated") else 0,
                      r.get("recorded_at", ""), r.get("evaluated_at", "")))
                count += 1
            except:
                continue
        print(f"Migrated {count} ground truth entries from JSONL")

    # Migrate experiments
    exp_file = LOG_DIR / "experiments.jsonl"
    if exp_file.exists():
        count = 0
        for line in exp_file.read_text().strip().split("\n"):
            try:
                r = json.loads(line)
                conn.execute("""
                    INSERT INTO experiments (name, timestamp, params, metrics, primary_metric, model_files)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (r.get("name", ""), r.get("timestamp", ""), json.dumps(r.get("params", {})),
                      json.dumps(r.get("metrics", {})), r.get("primary_metric"),
                      json.dumps(r.get("model_files", {}))))
                count += 1
            except:
                continue
        print(f"Migrated {count} experiments from JSONL")

    conn.commit()
    conn.close()
    print("Migration complete.")


def stats():
    """Show database stats."""
    s = get_db_stats()
    print(f"\nDatabase: {DB_PATH}")
    print(f"  Size: {s['db_size_kb']:.1f} KB")
    for table, count in s.items():
        if table != "db_size_kb":
            print(f"  {table}: {count} rows")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Database management")
    parser.add_argument("action", choices=["init", "migrate", "stats"])
    args = parser.parse_args()

    if args.action == "init":
        init()
    elif args.action == "migrate":
        migrate_jsonl()
    elif args.action == "stats":
        stats()


if __name__ == "__main__":
    main()
