"""FastAPI backend — NEPSE stock prediction with MLOps."""
import os, sys, json, time, uuid, logging, io
from datetime import datetime, date, timedelta
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))
from features import build_features, ExternalData, ALL_FEATURE_COLS, HORIZONS, SEQ_LEN

BASE = Path(__file__).parent
PRICE_DIR = BASE / "data" / "prices"
MODEL_DIR = BASE / "models" / "xgb"
MLP_DIR = BASE / "models"
LOG_DIR = BASE / "logs"
os.makedirs(LOG_DIR, exist_ok=True)

# ─── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("nepse")

# ─── Request/Response Models ──────────────────────────────────────────
class PredictRequest(BaseModel):
    symbol: str
    days: int = 1

class ScanResponse(BaseModel):
    symbol: str
    predicted_direction: str
    confidence: float
    predicted_return: float

# ─── MLOps: In-Memory Metrics + JSONL Logging ─────────────────────────
class Metrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.request_count = 0
        self.error_count = 0
        self.total_latency_ms = 0.0
        self.predictions = {"UP": 0, "DOWN": 0}
        self.by_symbol = {}

    def record(self, symbol, latency_ms, prediction, confidence, pred_return, error=False):
        self.request_count += 1
        if error:
            self.error_count += 1
            return
        self.total_latency_ms += latency_ms
        self.predictions[prediction] = self.predictions.get(prediction, 0) + 1
        self.by_symbol.setdefault(symbol, {"count": 0, "latency": 0.0})
        self.by_symbol[symbol]["count"] += 1
        self.by_symbol[symbol]["latency"] += latency_ms

    def avg_latency(self):
        ok = self.request_count - self.error_count
        return self.total_latency_ms / ok if ok > 0 else 0.0

    def dump(self):
        return {
            "total_requests": self.request_count,
            "errors": self.error_count,
            "avg_latency_ms": round(self.avg_latency(), 2),
            "prediction_counts": self.predictions,
            "symbols_seen": len(self.by_symbol),
        }

metrics = Metrics()

def log_prediction(rec):
    """Append one prediction record to JSONL."""
    f = LOG_DIR / "predictions.jsonl"
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


# ─── Model Registry ───────────────────────────────────────────────────
def get_model_registry():
    """Return model metadata: version, training date, metrics."""
    reg_file = MODEL_DIR / "results.json"
    registry = {"models": {}}
    if reg_file.exists():
        try:
            r = json.loads(reg_file.read_text())
            registry["models"] = r
        except:
            pass
    # Add file timestamps as versions
    for h in HORIZONS:
        f = MODEL_DIR / f"model_{h}d.json"
        if f.exists():
            mtime = datetime.fromtimestamp(f.stat().st_mtime).isoformat()
            registry["models"].setdefault(f"{h}d", {})["trained_at"] = mtime
            registry["models"][f"{h}d"]["model_file"] = str(f)
            pf = MODEL_DIR / f"model_{h}d_price.json"
            if pf.exists():
                registry["models"][f"{h}d"]["price_model_file"] = str(pf)
    return registry


# ─── Model Loading ─────────────────────────────────────────────────────
state = {"clf": {}, "reg": {}, "fmean": None, "fstd": None, "ext": None, "loaded": False}

def load_models():
    log.info("Loading XGBoost models...")
    for h in HORIZONS:
        tag = f"{h}d"
        f = MODEL_DIR / f"model_{tag}.json"
        if f.exists():
            clf = xgb.XGBClassifier()
            clf.load_model(str(f))
            state["clf"][tag] = clf
        pf = MODEL_DIR / f"model_{tag}_price.json"
        if pf.exists():
            reg = xgb.XGBRegressor()
            reg.load_model(str(pf))
            state["reg"][tag] = reg

    # Load scaler from MLP checkpoint
    mlp_file = MLP_DIR / "model_1d.pt"
    if mlp_file.exists():
        import torch
        ckpt = torch.load(mlp_file, map_location="cpu", weights_only=False)
        state["fmean"] = ckpt["fmean"]
        state["fstd"] = ckpt["fstd"]

    # Load external data
    state["ext"] = ExternalData()
    state["loaded"] = True
    log.info(f"Loaded {len(state['clf'])} direction + {len(state['reg'])} price models")


# ─── Prediction Logic ─────────────────────────────────────────────────
def predict_symbol(symbol, days=1):
    """Predict direction + price return for one symbol at given horizon."""
    ext = state["ext"]
    fmean, fstd = state["fmean"], state["fstd"]
    days_tag = f"{days}d"

    csv_path = PRICE_DIR / f"{symbol}.csv"
    if not csv_path.exists():
        raise HTTPException(404, f"Symbol '{symbol}' not found")
    df = pd.read_csv(csv_path)
    if len(df) < SEQ_LEN:
        raise HTTPException(400, f"Not enough data for {symbol}: {len(df)} rows, need {SEQ_LEN}")

    features, closes, dates = build_features(df, symbol, ext)
    if len(features) < SEQ_LEN:
        raise HTTPException(400, f"Not enough features for {symbol}: {len(features)} rows after compute")

    # Scale
    recent = np.clip((features[-SEQ_LEN:] - fmean) / fstd, -5, 5)
    x = recent[-1:].astype(np.float32)

    # Direction prediction
    if days_tag in state["clf"]:
        clf = state["clf"][days_tag]
        prob = float(clf.predict_proba(x)[0, 1])
    else:
        # Fallback: use closest available
        available = sorted((abs(int(k.replace("d","")) - days), k) for k in state["clf"])
        _, closest_tag = available[0]
        clf = state["clf"][closest_tag]
        prob = float(clf.predict_proba(x)[0, 1])

    direction = "UP" if prob > 0.5 else "DOWN"
    confidence = round(max(prob, 1 - prob), 4)

    # Price prediction
    pred_return = 0.0
    if days_tag in state["reg"]:
        pred_return = float(state["reg"][days_tag].predict(x)[0])

    last_price = float(closes[-1])
    pred_price = last_price * (1 + pred_return)

    return {
        "symbol": symbol,
        "date": str(date.today()),
        "horizon_days": days,
        "last_price": round(last_price, 2),
        "predicted_direction": direction,
        "confidence": confidence,
        "probability_up": round(prob, 4),
        "predicted_return": round(pred_return, 4),
        "predicted_price": round(pred_price, 2),
        "model_type": "xgb",
        "model_version": get_model_registry().get("models", {}).get(days_tag, {}).get("trained_at", "unknown"),
    }


# ─── Application Lifecycle ─────────────────────────────────────────────
START_TIME = time.time()

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield


app = FastAPI(title="NEPSE Equity Predictor", version="1.0.0", lifespan=lifespan)

# Mount static files
STATIC_DIR = BASE / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ─── Endpoints ─────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Health check with model and data status."""
    available = sorted(state["clf"].keys())
    return {
        "status": "ok" if state["loaded"] else "loading",
        "models_loaded": len(state["clf"]),
        "models_available": available,
        "stocks_available": len([f for f in os.listdir(PRICE_DIR) if f.endswith(".csv")]),
        "uptime": round(time.time() - START_TIME, 1),
    }




@app.get("/models")
def list_models():
    """List all trained models with metadata."""
    return get_model_registry()


@app.get("/features")
def list_features():
    """Return all feature names by category."""
    from features import (TECHNICAL_COLS, FUNDAMENTAL_COLS, SECTOR_CMP_COLS,
                          HOLDING_COLS, TREND_COLS, META_COLS, MARKET_COLS,
                          FLOORSHEET_COLS, SECTOR_IDX_COLS)
    return {
        "total_features": len(ALL_FEATURE_COLS),
        "categories": {
            "technical": TECHNICAL_COLS,
            "fundamental": FUNDAMENTAL_COLS,
            "sector_comparison": SECTOR_CMP_COLS,
            "holdings": HOLDING_COLS,
            "quarterly_trends": TREND_COLS,
            "company_meta": META_COLS,
            "market_index": MARKET_COLS,
            "floorsheet": FLOORSHEET_COLS,
            "sector_index": SECTOR_IDX_COLS,
        }
    }


@app.get("/predict/{symbol}")
def predict_get(
    symbol: str,
    days: int = Query(1, ge=1, le=21, description="Forecast horizon in trading days"),
):
    """Predict direction and price for a single stock."""
    t0 = time.time()
    trace_id = uuid.uuid4().hex[:12]
    try:
        result = predict_symbol(symbol.upper(), days)
        latency_ms = (time.time() - t0) * 1000
        metrics.record(symbol, latency_ms, result["predicted_direction"],
                       result["confidence"], result["predicted_return"])
        result["trace_id"] = trace_id
        result["latency_ms"] = round(latency_ms, 1)
        log_prediction({**result, "timestamp": datetime.now().isoformat()})
        return result
    except HTTPException:
        raise
    except Exception as e:
        latency_ms = (time.time() - t0) * 1000
        metrics.record(symbol, latency_ms, "ERROR", 0, 0, error=True)
        log.error(f"Prediction failed for {symbol}: {e}")
        raise HTTPException(500, f"Prediction failed: {e}")


@app.post("/predict")
def predict_post(req: PredictRequest):
    """Predict for a single stock (POST version)."""
    return predict_get(req.symbol.upper(), req.days)


@app.get("/scan")
def scan(
    days: int = Query(1, ge=1, le=21),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0, description="Minimum confidence filter"),
    top: int = Query(0, ge=0, description="Return top N stocks by confidence"),
):
    """Predict for ALL stocks, optionally filtered by confidence / top N."""
    t0 = time.time()
    ext = state["ext"]
    fmean, fstd = state["fmean"], state["fstd"]
    days_tag = f"{days}d"

    if days_tag not in state["clf"]:
        raise HTTPException(400, f"No model for {days}-day horizon. Available: {sorted(state['clf'].keys())}")
    clf = state["clf"][days_tag]
    reg = state["reg"].get(days_tag)

    files = sorted(f for f in os.listdir(PRICE_DIR) if f.endswith(".csv"))
    results = []
    errors = 0

    for fname in files:
        sym = fname.replace(".csv", "")
        csv_path = PRICE_DIR / fname
        df = pd.read_csv(csv_path)
        if len(df) < SEQ_LEN:
            errors += 1
            continue
        try:
            features, closes, dates = build_features(df, sym, ext)
            if len(features) < SEQ_LEN:
                errors += 1
                continue
            recent = np.clip((features[-SEQ_LEN:] - fmean) / fstd, -5, 5)
            x = recent[-1:].astype(np.float32)

            prob = float(clf.predict_proba(x)[0, 1])
            direction = "UP" if prob > 0.5 else "DOWN"
            confidence = round(max(prob, 1 - prob), 4)
            pred_return = float(reg.predict(x)[0]) if reg else 0.0
            last_price = float(closes[-1])

            if confidence < min_confidence:
                continue
            results.append({
                "symbol": sym,
                "last_price": round(last_price, 2),
                "predicted_direction": direction,
                "confidence": confidence,
                "probability_up": round(prob, 4),
                "predicted_return": round(pred_return, 4),
                "predicted_price": round(last_price * (1 + pred_return), 2),
            })
        except Exception as e:
            errors += 1
            continue

    # Sort by confidence descending
    results.sort(key=lambda r: -r["confidence"])
    if top > 0:
        results = results[:top]

    latency_s = round(time.time() - t0, 2)
    return {
        "horizon_days": days,
        "total_scanned": len(files),
        "successful": len(results),
        "errors": errors,
        "latency_seconds": latency_s,
        "results": results,
    }


@app.get("/metrics")
def get_metrics():
    """Return runtime metrics (requests, latency, prediction counts)."""
    return {
        "server": metrics.dump(),
        "models": {k: {"version": v.get("trained_at", "unknown")}
                   for k, v in get_model_registry().get("models", {}).items()},
    }


@app.get("/logs")
def get_logs(n: int = Query(50, ge=1, le=1000)):
    """Return last N prediction log entries."""
    log_file = LOG_DIR / "predictions.jsonl"
    if not log_file.exists():
        return {"entries": []}
    lines = log_file.read_text().strip().split("\n")
    entries = [json.loads(l) for l in lines[-n:]]
    return {"entries": entries}


@app.get("/monitor")
def monitor_status():
    """Model monitoring — health, drift, alerts."""
    # Load ground truth
    gt_file = LOG_DIR / "ground_truth.jsonl"
    evaluated = []
    if gt_file.exists():
        for line in gt_file.read_text().strip().split("\n"):
            try:
                e = json.loads(line)
                if e.get("evaluated"):
                    evaluated.append(e)
            except:
                continue

    # Accuracy
    accuracy = None
    if evaluated:
        correct = sum(1 for e in evaluated if e.get("correct"))
        accuracy = round(correct / len(evaluated), 4)

    # Prediction distribution
    log_file = LOG_DIR / "predictions.jsonl"
    today_preds = []
    if log_file.exists():
        for line in log_file.read_text().strip().split("\n"):
            try:
                r = json.loads(line)
                if r.get("date") == str(date.today()):
                    today_preds.append(r)
            except:
                continue

    up_pct = None
    if today_preds:
        up_count = sum(1 for r in today_preds if r.get("predicted_direction") == "UP")
        up_pct = round(up_count / len(today_preds), 4)

    return {
        "real_accuracy": accuracy,
        "evaluated_count": len(evaluated),
        "today_predictions": len(today_preds),
        "today_up_ratio": up_pct,
        "alerts": [
            "Low accuracy" if accuracy and accuracy < 0.55 else None,
            "Prediction skew" if up_pct and (up_pct > 0.85 or up_pct < 0.15) else None,
            "Low predictions" if len(today_preds) < 50 else None,
        ],
    }


@app.get("/ground-truth")
def ground_truth_report():
    """Ground truth accuracy report."""
    gt_file = LOG_DIR / "ground_truth.jsonl"
    if not gt_file.exists():
        return {"entries": 0, "evaluated": 0}
    entries = []
    for line in gt_file.read_text().strip().split("\n"):
        try:
            entries.append(json.loads(line))
        except:
            continue
    evaluated = [e for e in entries if e.get("evaluated")]
    correct = sum(1 for e in evaluated if e.get("correct"))
    return {
        "total": len(entries),
        "evaluated": len(evaluated),
        "pending": len(entries) - len(evaluated),
        "accuracy": round(correct / len(evaluated), 4) if evaluated else None,
        "correct": correct,
    }


@app.get("/", response_class=HTMLResponse)
def root():
    """Serve the dashboard UI."""
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"name": "NEPSE Predictor", "docs": "/docs"}


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8765, reload=False, log_level="info")
