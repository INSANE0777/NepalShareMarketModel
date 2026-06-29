"""Dataset building, caching, and loading."""
import os
import time
import numpy as np
import pandas as pd
from pathlib import Path

from features import (
    ALL_FEATURE_COLS, N_FEATURES, HORIZONS, SEQ_LEN,
    build_features, ExternalData, FUNDAMENTAL_COLS,
)

BASE = Path(__file__).parent
DATA_DIR = BASE / "data" / "prices"
CACHE_FILE = BASE / "data" / "cached_dataset.npz"


def build_dataset(seq_len=SEQ_LEN, horizons=HORIZONS, min_rows=200, verbose=True):
    """Build full dataset from price CSVs. Returns X, y_price, y_dir, symbols, fmean, fstd."""
    ext = ExternalData()
    all_X, all_yp, all_yd = [], {h: [] for h in horizons}, {h: [] for h in horizons}
    symbols = []

    files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".csv"))
    t0 = time.time()

    for fi, f in enumerate(files):
        sym = f.replace(".csv", "")
        df = pd.read_csv(DATA_DIR / f)
        if len(df) < min_rows:
            continue

        features, closes, _ = build_features(df, sym, ext)
        n_seqs = len(features) - seq_len - max(horizons)
        if n_seqs <= 0:
            continue

        # Vectorized sequence creation
        X_stock = np.array([features[i:i + seq_len] for i in range(n_seqs)], dtype=np.float32)

        for i in range(n_seqs):
            cc = closes[i + seq_len - 1]
            for h in horizons:
                fc = closes[i + seq_len - 1 + h]
                ret = (fc - cc) / cc if cc > 0 else 0.0
                ret = np.clip(ret, -0.5, 0.5)  # clip outliers
                all_yp[h].append(ret)
                all_yd[h].append(1.0 if fc > cc else 0.0)

        all_X.append(X_stock)
        symbols.append(sym)

        if verbose and (len(symbols) % 25 == 0):
            elapsed = time.time() - t0
            print(f"  {len(symbols)} stocks, {elapsed:.0f}s elapsed")

    X = np.concatenate(all_X, axis=0)
    y_price = {h: np.array(all_yp[h], dtype=np.float32) for h in horizons}
    y_dir = {h: np.array(all_yd[h], dtype=np.float32) for h in horizons}

    # Global scaling: sample stats, then apply IN-PLACE to avoid doubling memory
    n_samples, _, n_feat = X.shape
    flat = X.reshape(-1, n_feat)
    rng = np.random.RandomState(42)
    sample = flat[rng.choice(len(flat), min(200000, len(flat)), replace=False)]
    fmean = sample.mean(axis=0)
    fstd = sample.std(axis=0)
    fstd[fstd < 1e-8] = 1.0
    del flat, sample

    # In-place: subtract mean then divide, per timestep
    fmean32 = fmean.astype(np.float32)
    fstd32 = fstd.astype(np.float32)
    for t in range(X.shape[1]):
        X[:, t, :] -= fmean32
        X[:, t, :] /= fstd32
    np.clip(X, -5, 5, out=X)

    if verbose:
        print(f"Built {len(X)} sequences, {n_feat} features, {len(symbols)} stocks in {time.time()-t0:.0f}s")

    return X, y_price, y_dir, symbols, fmean, fstd


def save_cache(X, y_price, y_dir, symbols, fmean, fstd, horizons=HORIZONS):
    """Save dataset to .npz for fast reloading."""
    save_dict = {"X": X, "symbols": np.array(symbols), "fmean": fmean, "fstd": fstd}
    for h in horizons:
        save_dict[f"y_price_{h}"] = y_price[h]
        save_dict[f"y_dir_{h}"] = y_dir[h]
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_FILE, **save_dict)
    print(f"Cached to {CACHE_FILE} ({CACHE_FILE.stat().st_size / 1e6:.0f} MB)")


def load_cache(horizons=HORIZONS):
    """Load cached dataset. Returns X, y_price, y_dir, symbols, fmean, fstd."""
    data = np.load(CACHE_FILE, allow_pickle=True)
    X = data["X"]
    fmean = data["fmean"]
    fstd = data["fstd"]
    symbols = list(data["symbols"])
    y_price = {h: data[f"y_price_{h}"] for h in horizons}
    y_dir = {h: data[f"y_dir_{h}"] for h in horizons}
    return X, y_price, y_dir, symbols, fmean, fstd


def get_dataset(rebuild=False, horizons=HORIZONS, seq_len=SEQ_LEN):
    """Get dataset — from cache or build fresh."""
    if CACHE_FILE.exists() and not rebuild:
        print("Loading cached dataset...")
        X, y_price, y_dir, symbols, fmean, fstd = load_cache(horizons)
        print(f"Loaded {len(X)} sequences, {X.shape[2]} features, {len(symbols)} stocks")
    else:
        print("Building dataset from scratch...")
        X, y_price, y_dir, symbols, fmean, fstd = build_dataset(seq_len, horizons)
        save_cache(X, y_price, y_dir, symbols, fmean, fstd, horizons)
    return X, y_price, y_dir, symbols, fmean, fstd
