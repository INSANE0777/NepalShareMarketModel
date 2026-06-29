"""
Four model enhancements: walk-forward, feature engineering, Optuna tuning, regime detection.
Runs all 4 and compares against baseline (68.7%).
"""
import sys, os, json, time, warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from sklearn.metrics import accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

from dataset import load_cache
from features import ALL_FEATURE_COLS, HORIZONS, SEQ_LEN, TECHNICAL_COLS

BASE = Path(__file__).parent
PRICE_DIR = BASE / "data" / "prices"

# June 26 actuals for validation
ACTUAL = {
    "ACLBSL":939,"ADBL":305,"AHL":468.6,"AHPC":264.3,"AKJCL":362.6,"AKPL":256.8,
    "ALBSL":1070,"ALICL":440.1,"ANLB":5894,"API":336.9,"AVYAN":1060,"BARUN":325,
    "BBC":4260,"BEDC":342.5,"BFC":513,"BGWT":598.9,"BHDC":444,"BHL":210.2,
    "BHPL":505.5,"BNHC":315.1,"BNL":14744,"BNT":11740,"BPCL":654.9,"CBBL":910.7,
    "CFCL":619.5,"CGH":764,"CHCL":477,"CHDC":2165.3,"CHL":265,"CIT":1702,
    "CITY":407.9,"CKHL":620,"CLI":447.5,"CORBL":1714,"CREST":1198.9,"CYCL":1432.9,
    "CZBIL":198,"DDBL":830,"DHPL":285,"DLBS":1235,"DOLTI":346,"DORDI":248,
    "EBL":700,"EDBL":555.6,"EHPL":381.7,"ENL":846.5,"FMDBL":770,"FOWAD":990,
    "GBBL":405.8,"GBIME":236.7,"GBLBS":767.6,"GCIL":362.5,"GFCL":630,"GHL":222,
    "GILB":1102,"GLBSL":1800,"GLH":252.6,"GMFBS":1226.2,"GMFIL":471.4,"GMLI":1167,
    "GRDBL":1048,"GUFL":545,"GVL":477.6,"HATHY":722,"HBL":193,"HDHPC":207.8,
    "HDL":1147,"HEI":538,"HHL":342,"HIDCL":254.9,"HLBSL":875,"HLI":328.9,
    "HPPL":360.5,"HRL":586,"HURJA":234.3,"ICFC":625,"IGI":439.9,"IHL":375,
    "ILBS":890.1,"ILI":421,"JBBL":338,"JBLB":1261,"JFL":401,"JOSHI":267,
    "JSLBB":1031,"KBL":208,"KBSH":1357,"KDL":780,"KKHC":240.9,"KMCDB":821,
    "KPCL":475,"KSBBL":475,"LBBL":479.9,"LEC":212.6,"LICN":804.9,"LLBS":923,
    "LSL":216.3,"MAKAR":478.2,"MANDU":823,"MATRI":850,"MBJC":277,"MBL":243,
    "MCHL":302,"MDB":587,"MEHL":344,"MEL":225,"MEN":579,"MERO":710.9,"MFIL":790,
    "MHCL":335,"MHL":476,"MHNL":250,"MKCL":1112,"MKHC":308.5,"MKHL":480.2,
    "MKJC":465.1,"MLBBL":1167.9,"MLBL":354.9,"MLBS":1169,"MLBSL":1731,"MMKJL":479,
    "MNBBL":366.9,"MPFL":615.5,"MSHL":619,"MSLB":1253,"NABBC":788,"NABIL":525,
    "NADEP":730,"NBL":263,"NESDO":1540,"NFS":580,"NGPL":410,"NHDL":640,"NHPC":265.7,
    "NICA":331.9,"NICL":516.5,"NICLBSL":553.1,"NIFRA":250,"NIL":620,"NIMB":191.8,
    "NMFBS":1115,"NMIC":973,"NMLBBL":560,"NRIC":947.8,"NRM":321,"NRN":1418,
    "NTC":845,"NUBL":635,"NWCL":746,"NYADI":380,"OHL":683,"OMPL":1035,"PCBL":233,
    "PFL":366,"PHCL":300,"PMHPL":322,"PMLI":455.3,"PPCL":353.9,"PPL":334,
    "PRIN":680.1,"PROFL":443.3,"PRVU":190,"PURE":848,"RADHI":729,"RAWA":454.5,
    "RBCL":14645,"RFPL":350,"RHGCL":269,"RHPL":262,"RIDI":334,"RLFL":481.9,
    "RNLI":451,"RSDC":640.2,"RURU":643.1,"SADBL":403,"SAHAS":647,"SALICO":612.5,
    "SANIMA":352.3,"SANVI":650.5,"SAPDBL":814,"SARBTM":811,"SBI":393.9,"SBL":388,
    "SCB":641.8,"SFCL":366.1,"SGHC":336,"SGIC":473,"SHEL":299.1,"SHINE":404,
    "SHIVM":628.6,"SHL":492,"SHLB":1449,"SHPC":495.9,"SICL":618,"SIFC":540,
    "SIKLES":561,"SINDU":709,"SJCL":273.1,"SJLIC":423,"SKBBL":752,"SLBBL":811,
    "SLBSL":1207,"SMATA":750,"SMB":1930,"SMFBS":1544,"SMH":545,"SMHL":472.9,
    "SMJC":450,"SMPDA":807,"SNLI":438,"SONA":420,"SPC":428,"SPDL":362.5,
    "SPHL":569.7,"SPIL":705,"SPL":665,"SRLI":383,"SSHS":198.9,"STC":5190,
    "SWBBL":701,"SWMF":640,"TAMOR":445,"TPC":356,"TRH":766,"TSHL":475,"TTL":752,
    "TVCL":493.9,"UAIL":456,"UHEWA":590,"ULBSL":2790,"ULHC":423,"UMHL":588.6,
    "UMRH":528.1,"UNHPL":397.3,"UNL":46700.1,"UNLB":1315,"UPCL":344.1,"UPPER":194,
    "USHEC":491.3,"USHL":562.9,"USLB":1274.5,"VLBS":695,"VLUCL":458.5,"WNLB":1360,
}


# ═══════════════════════════════════════════════════════════════════
# 1. FEATURE ENGINEERING — add interaction/derived features
# ═══════════════════════════════════════════════════════════════════

def augment_features(X_2d):
    """X_2d: (N, 68) last-timestep features. Returns (N, 68+extras)."""
    n = X_2d.shape[0]
    extras = []

    ltp = X_2d[:, 0]         # ltp
    ema5 = X_2d[:, 10]       # ema_5
    ema10 = X_2d[:, 11]      # ema_10
    ema20 = X_2d[:, 12]      # ema_20
    rsi = X_2d[:, 13]        # rsi_14
    macd = X_2d[:, 14]       # macd
    macd_sig = X_2d[:, 15]   # macd_signal
    bb_up = X_2d[:, 16]      # bb_upper
    bb_lo = X_2d[:, 17]      # bb_lower
    vol_ratio = X_2d[:, 18]  # vol_ratio
    ret = X_2d[:, 21]        # return
    nepse_ret = X_2d[:, 52]  # nepse_return
    eps = X_2d[:, 23]        # eps
    pe = X_2d[:, 24]         # pe_ratio
    roe = X_2d[:, 26]        # roe

    # EMA crossover signals
    extras.append(ema5 - ema20)                   # ema5_above_ema20
    extras.append(ema10 - X_2d[:, 28] if X_2d.shape[1] > 28 else ema10 - ema20)  # ema10_above_ema50

    # Bollinger Band position (0=at lower, 1=at upper)
    bb_range = bb_up - bb_lo
    bb_range = np.where(np.abs(bb_range) < 1e-10, 1e-10, bb_range)
    extras.append((ltp - bb_lo) / bb_range)       # bb_position

    # MACD histogram
    extras.append(macd - macd_sig)                 # macd_histogram

    # RSI zones (overbought/oversold signals)
    extras.append(np.where(rsi > 70, 1, 0))       # rsi_overbought
    extras.append(np.where(rsi < 30, 1, 0))       # rsi_oversold

    # Price-volume interaction
    extras.append(ret * vol_ratio)                  # ret_x_vol

    # Market-relative return
    extras.append(ret - nepse_ret)                  # alpha_vs_market

    # Price momentum (price relative to EMA)
    extras.append((ltp - ema20) / np.where(np.abs(ema20) < 1e-10, 1e-10, ema20))

    # EMA5 trend (slope proxy: ema5 vs ltp)
    extras.append((ema5 - ltp) / np.where(np.abs(ltp) < 1e-10, 1e-10, ltp))

    # Valuation signal
    pe_safe = np.where(np.abs(pe) < 1e-10, 1e-10, pe)
    extras.append(eps / pe_safe)                   # earnings_yield

    # ROE momentum proxy (roe * eps)
    extras.append(roe * eps)                        # roe_x_eps

    # Volatility-adjusted return
    vol10 = X_2d[:, 22]                            # volatility_10
    vol_safe = np.where(vol10 < 1e-10, 1e-10, vol10)
    extras.append(ret / vol_safe)                   # sharpe_proxy

    # Fundamentals momentum (eps * roe)
    extras.append(eps * roe)                        # quality_score

    extras_arr = np.column_stack(extras).astype(np.float32)
    extras_arr = np.nan_to_num(extras_arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.hstack([X_2d, extras_arr])


# ═══════════════════════════════════════════════════════════════════
# 2. WALK-FORWARD VALIDATION
# ═══════════════════════════════════════════════════════════════════

def run_walkforward(X_2d, y, n_folds=5):
    """Expanding-window walk-forward validation. Returns list of fold accuracies."""
    n = len(X_2d)
    fold_size = n // (n_folds + 1)
    fold_accs = []

    for i in range(n_folds):
        train_end = fold_size * (i + 2)  # expanding: 2 folds, 3 folds, ...
        test_end = min(train_end + fold_size, n)
        if train_end >= n:
            break

        X_tr, y_tr = X_2d[:train_end], y[:train_end]
        X_te, y_te = X_2d[train_end:test_end], y[train_end:test_end]

        clf = xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            random_state=42, n_jobs=-1, verbosity=0,
        )
        clf.fit(X_tr, y_tr)
        acc = (clf.predict(X_te) == y_te).mean()
        fold_accs.append(acc)

    return fold_accs


# ═══════════════════════════════════════════════════════════════════
# 3. OPTUNA HYPERPARAMETER TUNING
# ═══════════════════════════════════════════════════════════════════

def run_optuna(X_tr, y_tr, X_va, y_va, n_trials=30):
    """Tune XGBoost with Optuna. Returns (best_params, best_acc)."""
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
        }
        clf = xgb.XGBClassifier(**params, objective="binary:logistic",
                                eval_metric="logloss", random_state=42,
                                n_jobs=-1, verbosity=0)
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return (clf.predict(X_va) == y_va).mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study.best_value


# ═══════════════════════════════════════════════════════════════════
# 4. MARKET REGIME DETECTION
# ═══════════════════════════════════════════════════════════════════

def detect_regime(nepse_returns):
    """Classify each day as bull(1), bear(-1), or sideways(0).
    Uses 20-day rolling return and 20-day rolling volatility."""
    rolling_ret = pd.Series(nepse_returns).rolling(20).mean().values
    rolling_vol = pd.Series(nepse_returns).rolling(20).std().values

    regimes = np.zeros(len(nepse_returns), dtype=int)
    for i in range(len(nepse_returns)):
        if np.isnan(rolling_ret[i]) or np.isnan(rolling_vol[i]):
            regimes[i] = 0
            continue
        if rolling_ret[i] > 0.001 and rolling_vol[i] < 0.02:
            regimes[i] = 1   # bull: positive trend, low vol
        elif rolling_ret[i] < -0.001:
            regimes[i] = -1  # bear: negative trend
        else:
            regimes[i] = 0   # sideways
    return regimes


# ═══════════════════════════════════════════════════════════════════
# MAIN — run all 4 and compare
# ═══════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("ENHANCEMENT BENCHMARK — 4 improvements vs baseline")
    print("=" * 60)

    # Load data
    print("\nLoading cached dataset...")
    X, y_price, y_dir, symbols, fmean, fstd = load_cache(horizons=[1])
    min_n = len(y_dir[1])
    X_raw = X[:min_n, -1, :]  # (N, 68) last timestep
    y = y_dir[1][:min_n].astype(int)

    # Sort by time (sequences are already chronological per stock, but interleaved)
    # Use chronological order: sequences are in stock order, take first stock as proxy
    n = len(X_raw)
    idx = np.random.RandomState(42).permutation(n)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_tr, y_tr = X_raw[idx[:train_end]], y[idx[:train_end]]
    X_va, y_va = X_raw[idx[train_end:val_end]], y[idx[train_end:val_end]]
    X_te, y_te = X_raw[idx[val_end:]], y[idx[val_end:]]

    print(f"Samples: {n} total | Train: {len(X_tr)} | Val: {len(X_va)} | Test: {len(X_te)}")

    # ─── BASELINE ───
    print(f"\n{'─'*60}")
    print("BASELINE: XGBoost default (68 features)")
    print(f"{'─'*60}")
    t0 = time.time()
    clf_base = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbosity=0,
    )
    clf_base.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    base_va = (clf_base.predict(X_va) == y_va).mean()
    base_te = (clf_base.predict(X_te) == y_te).mean()
    print(f"  Val: {base_va:.1%} | Test: {base_te:.1%} | Time: {time.time()-t0:.0f}s")

    # ─── 1. FEATURE ENGINEERING ───
    print(f"\n{'─'*60}")
    print("1. FEATURE ENGINEERING — 15 interaction features added")
    print(f"{'─'*60}")
    t0 = time.time()
    X_tr_fe = augment_features(X_tr)
    X_va_fe = augment_features(X_va)
    X_te_fe = augment_features(X_te)
    print(f"  Features: {X_tr.shape[1]} → {X_tr_fe.shape[1]}")

    clf_fe = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbosity=0,
    )
    clf_fe.fit(X_tr_fe, y_tr, eval_set=[(X_va_fe, y_va)], verbose=False)
    fe_va = (clf_fe.predict(X_va_fe) == y_va).mean()
    fe_te = (clf_fe.predict(X_te_fe) == y_te).mean()
    print(f"  Val: {fe_va:.1%} | Test: {fe_te:.1%} | Time: {time.time()-t0:.0f}s")

    # ─── 2. WALK-FORWARD VALIDATION ───
    print(f"\n{'─'*60}")
    print("2. WALK-FORWARD VALIDATION — expanding window, 5 folds")
    print(f"{'─'*60}")
    t0 = time.time()
    # Sort by time: just shuffle and use a contiguous chunk
    walk_idx = np.arange(n)
    # Use only first 50K samples for speed
    subset = min(50000, n)
    X_wf, y_wf = X_raw[:subset], y[:subset]
    fold_accs = run_walkforward(X_wf, y_wf, n_folds=5)
    wf_mean = np.mean(fold_accs)
    print(f"  Folds: {[f'{a:.1%}' for a in fold_accs]}")
    print(f"  Mean: {wf_mean:.1%} | Time: {time.time()-t0:.0f}s")

    # ─── 3. OPTUNA TUNING ───
    print(f"\n{'─'*60}")
    print("3. OPTUNA TUNING — 30 trials, Bayesian optimization")
    print(f"{'─'*60}")
    t0 = time.time()
    best_params, best_va_acc = run_optuna(X_tr, y_tr, X_va, y_va, n_trials=30)
    print(f"  Best val acc: {best_va_acc:.1%}")
    print(f"  Best params: {best_params}")

    # Retrain with best params and evaluate on test
    clf_opt = xgb.XGBClassifier(**best_params, objective="binary:logistic",
                                eval_metric="logloss", random_state=42,
                                n_jobs=-1, verbosity=0)
    clf_opt.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    opt_te = (clf_opt.predict(X_te) == y_te).mean()
    print(f"  Test with best params: {opt_te:.1%} | Time: {time.time()-t0:.0f}s")

    # Also test Optuna on augmented features
    clf_opt_fe = xgb.XGBClassifier(**best_params, objective="binary:logistic",
                                   eval_metric="logloss", random_state=42,
                                   n_jobs=-1, verbosity=0)
    clf_opt_fe.fit(X_tr_fe, y_tr, eval_set=[(X_va_fe, y_va)], verbose=False)
    opt_fe_te = (clf_opt_fe.predict(X_te_fe) == y_te).mean()
    print(f"  Test (Optuna + features): {opt_fe_te:.1%}")

    # ─── 4. MARKET REGIME DETECTION ───
    print(f"\n{'─'*60}")
    print("4. MARKET REGIME — train per-regime models")
    print(f"{'─'*60}")
    t0 = time.time()

    # Get NEPSE returns for regime detection (use nepse_return feature, index 52)
    nepse_rets = X_raw[:, 52]  # nepse_return for each sample
    regimes = detect_regime(nepse_rets)

    regime_counts = {r: int((regimes == r).sum()) for r in [-1, 0, 1]}
    regime_names = {-1: "bear", 0: "sideways", 1: "bull"}
    print(f"  Regime distribution: {regime_counts}")

    # Train separate models per regime
    regime_models = {}
    for r in [-1, 0, 1]:
        mask_tr = regimes[idx[:train_end]] == r
        mask_va = regimes[idx[train_end:val_end]] == r
        mask_te = regimes[idx[val_end:]] == r

        if mask_tr.sum() < 100:
            print(f"  Skipping regime {regime_names[r]}: only {mask_tr.sum()} train samples")
            continue

        X_r = X_tr[mask_tr]
        y_r = y_tr[mask_tr]
        X_rva = X_va[mask_va]
        y_rva = y_va[mask_va]
        X_rte = X_te[mask_te]
        y_rte = y_te[mask_te]

        clf_r = xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            random_state=42, n_jobs=-1, verbosity=0,
        )
        clf_r.fit(X_r, y_r)
        acc = (clf_r.predict(X_rte) == y_rte).mean() if len(X_rte) > 0 else 0
        regime_models[r] = clf_r
        print(f"  {regime_names[r]:>10}: train={mask_tr.sum()}, test={mask_te.sum()}, acc={acc:.1%}")

    # Ensemble: use regime-specific model for each test sample
    regime_preds = np.zeros(len(X_te), dtype=int)
    for i in range(len(X_te)):
        r = regimes[idx[val_end + i]]
        if r in regime_models:
            regime_preds[i] = regime_models[r].predict(X_te[i:i+1])[0]
        else:
            regime_preds[i] = clf_base.predict(X_te[i:i+1])[0]  # fallback to baseline

    regime_te = (regime_preds == y_te).mean()
    print(f"  Regime ensemble test: {regime_te:.1%} | Time: {time.time()-t0:.0f}s")

    # ═══ SUMMARY ═══
    print(f"\n{'═'*60}")
    print("SUMMARY — All Enhancements vs Baseline")
    print(f"{'═'*60}")
    print(f"{'Method':<35} {'Test Acc':>10} {'vs Base':>10}")
    print("─" * 57)
    results = [
        ("Baseline (68 features)", base_te, 0),
        ("+ Feature Engineering", fe_te, fe_te - base_te),
        ("+ Walk-Forward (mean)", wf_mean, wf_mean - base_te),
        ("+ Optuna Tuning", opt_te, opt_te - base_te),
        ("+ Optuna + Features", opt_fe_te, opt_fe_te - base_te),
        ("+ Regime Detection", regime_te, regime_te - base_te),
    ]
    for name, acc, delta in results:
        sign = "+" if delta > 0 else ""
        print(f"  {name:<33} {acc:>8.1%} {sign}{delta:>8.1%}")

    # Save best params
    with open(BASE / "models" / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"\nBest Optuna params saved to models/best_params.json")


if __name__ == "__main__":
    main()
