"""Scan all stocks: predict June 26 direction from June 25 data, validate against actuals."""
import os, sys, json, time
import numpy as np
import pandas as pd
import xgboost as xgb
import torch
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, str(Path(__file__).parent))

from features import build_features, ExternalData, ALL_FEATURE_COLS, SEQ_LEN

BASE = Path(__file__).parent
DATA_DIR = BASE / "data" / "prices"
MODEL_DIR = BASE / "models" / "xgb"
MLP_DIR = BASE / "models"

# Actual June 26 prices from merolagani (fetched earlier)
ACTUAL = {
    "ACLBSL": 939.00, "ADBL": 305.00, "AHL": 468.60, "AHPC": 264.30, "AKJCL": 362.60,
    "AKPL": 256.80, "ALBSL": 1070.00, "ALICL": 440.10, "ANLB": 5894.00, "API": 336.90,
    "AVYAN": 1060.00, "BARUN": 325.00, "BBC": 4260.00, "BEDC": 342.50, "BFC": 513.00,
    "BGWT": 598.90, "BHDC": 444.00, "BHL": 210.20, "BHPL": 505.50, "BNHC": 315.10,
    "BNL": 14744.00, "BNT": 11740.00, "BPCL": 654.90, "CBBL": 910.70, "CFCL": 619.50,
    "CGH": 764.00, "CHCL": 477.00, "CHDC": 2165.30, "CHL": 265.00, "CIT": 1702.00,
    "CITY": 407.90, "CKHL": 620.00, "CLI": 447.50, "CORBL": 1714.00, "CREST": 1198.90,
    "CYCL": 1432.90, "CZBIL": 198.00, "DDBL": 830.00, "DHPL": 285.00, "DLBS": 1235.00,
    "DOLTI": 346.00, "DORDI": 248.00, "EBL": 700.00, "EDBL": 555.60, "EHPL": 381.70,
    "ENL": 846.50, "FMDBL": 770.00, "FOWAD": 990.00, "GBBL": 405.80, "GBIME": 236.70,
    "GBLBS": 767.60, "GCIL": 362.50, "GFCL": 630.00, "GHL": 222.00, "GILB": 1102.00,
    "GLBSL": 1800.00, "GLH": 252.60, "GMFBS": 1226.20, "GMFIL": 471.40, "GMLI": 1167.00,
    "GRDBL": 1048.00, "GUFL": 545.00, "GVL": 477.60, "HATHY": 722.00, "HBL": 193.00,
    "HDHPC": 207.80, "HDL": 1147.00, "HEI": 538.00, "HHL": 342.00, "HIDCL": 254.90,
    "HLBSL": 875.00, "HLI": 328.90, "HPPL": 360.50, "HRL": 586.00, "HURJA": 234.30,
    "ICFC": 625.00, "IGI": 439.90, "IHL": 375.00, "ILBS": 890.10, "ILI": 421.00,
    "JBBL": 338.00, "JBLB": 1261.00, "JFL": 401.00, "JOSHI": 267.00, "JSLBB": 1031.00,
    "KBL": 208.00, "KBSH": 1357.00, "KDL": 780.00, "KKHC": 240.90, "KMCDB": 821.00,
    "KPCL": 475.00, "KSBBL": 475.00, "LBBL": 479.90, "LEC": 212.60, "LICN": 804.90,
    "LLBS": 923.00, "LSL": 216.30, "MAKAR": 478.20, "MANDU": 823.00, "MATRI": 850.00,
    "MBJC": 277.00, "MBL": 243.00, "MCHL": 302.00, "MDB": 587.00, "MEHL": 344.00,
    "MEL": 225.00, "MEN": 579.00, "MERO": 710.90, "MFIL": 790.00, "MHCL": 335.00,
    "MHL": 476.00, "MHNL": 250.00, "MKCL": 1112.00, "MKHC": 308.50, "MKHL": 480.20,
    "MKJC": 465.10, "MLBBL": 1167.90, "MLBL": 354.90, "MLBS": 1169.00, "MLBSL": 1731.00,
    "MMKJL": 479.00, "MNBBL": 366.90, "MPFL": 615.50, "MSHL": 619.00, "MSLB": 1253.00,
    "NABBC": 788.00, "NABIL": 525.00, "NADEP": 730.00, "NBL": 263.00, "NESDO": 1540.00,
    "NFS": 580.00, "NGPL": 410.00, "NHDL": 640.00, "NHPC": 265.70, "NICA": 331.90,
    "NICL": 516.50, "NICLBSL": 553.10, "NIFRA": 250.00, "NIL": 620.00, "NIMB": 191.80,
    "NMFBS": 1115.00, "NMIC": 973.00, "NMLBBL": 560.00, "NRIC": 947.80, "NRM": 321.00,
    "NRN": 1418.00, "NTC": 845.00, "NUBL": 635.00, "NWCL": 746.00, "NYADI": 380.00,
    "OHL": 683.00, "OMPL": 1035.00, "PCBL": 233.00, "PFL": 366.00, "PHCL": 300.00,
    "PMHPL": 322.00, "PMLI": 455.30, "PPCL": 353.90, "PPL": 334.00, "PRIN": 680.10,
    "PROFL": 443.30, "PRVU": 190.00, "PURE": 848.00, "RADHI": 729.00, "RAWA": 454.50,
    "RBCL": 14645.00, "RFPL": 350.00, "RHGCL": 269.00, "RHPL": 262.00, "RIDI": 334.00,
    "RLFL": 481.90, "RNLI": 451.00, "RSDC": 640.20, "RURU": 643.10, "SADBL": 403.00,
    "SAHAS": 647.00, "SALICO": 612.50, "SANIMA": 352.30, "SANVI": 650.50, "SAPDBL": 814.00,
    "SARBTM": 811.00, "SBI": 393.90, "SBL": 388.00, "SCB": 641.80, "SFCL": 366.10,
    "SGHC": 336.00, "SGIC": 473.00, "SHEL": 299.10, "SHINE": 404.00, "SHIVM": 628.60,
    "SHL": 492.00, "SHLB": 1449.00, "SHPC": 495.90, "SICL": 618.00, "SIFC": 540.00,
    "SIKLES": 561.00, "SINDU": 709.00, "SJCL": 273.10, "SJLIC": 423.00, "SKBBL": 752.00,
    "SLBBL": 811.00, "SLBSL": 1207.00, "SMATA": 750.00, "SMB": 1930.00, "SMFBS": 1544.00,
    "SMH": 545.00, "SMHL": 472.90, "SMJC": 450.00, "SMPDA": 807.00, "SNLI": 438.00,
    "SONA": 420.00, "SPC": 428.00, "SPDL": 362.50, "SPHL": 569.70, "SPIL": 705.00,
    "SPL": 665.00, "SRLI": 383.00, "SSHS": 198.90, "STC": 5190.00, "SWBBL": 701.00,
    "SWMF": 640.00, "TAMOR": 445.00, "TPC": 356.00, "TRH": 766.00, "TSHL": 475.00,
    "TTL": 752.00, "TVCL": 493.90, "UAIL": 456.00, "UHEWA": 590.00, "ULBSL": 2790.00,
    "ULHC": 423.00, "UMHL": 588.60, "UMRH": 528.10, "UNHPL": 397.30, "UNL": 46700.10,
    "UNLB": 1315.00, "UPCL": 344.10, "UPPER": 194.00, "USHEC": 491.30, "USHL": 562.90,
    "USLB": 1274.50, "VLBS": 695.00, "VLUCL": 458.50, "WNLB": 1360.00,
}


def main():
    # Load scaler
    ckpt = torch.load(MLP_DIR / "model_1d.pt", weights_only=False, map_location="cpu")
    fmean, fstd = ckpt["fmean"], ckpt["fstd"]

    # Load 1-day XGBoost models
    clf = xgb.XGBClassifier()
    clf.load_model(str(MODEL_DIR / "model_1d.json"))
    reg = xgb.XGBRegressor()
    reg.load_model(str(MODEL_DIR / "model_1d_price.json"))

    # Load external data once
    ext = ExternalData()

    files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".csv"))
    print(f"Scanning {len(files)} stocks — predicting June 26 from June 25 data\n")

    results = []
    correct = 0
    total = 0
    up_correct = 0
    down_correct = 0
    up_total = 0
    down_total = 0

    print(f"{'Symbol':<10} {'Jun25':>10} {'Jun26':>10} {'Chg%':>7} {'Pred':>5} {'Conf':>6} {'Result':>7}")
    print("-" * 62)

    for f in files:
        sym = f.replace(".csv", "")
        df = pd.read_csv(f"{DATA_DIR}/{f}")
        if len(df) < 200:
            continue

        features, closes, dates = build_features(df, sym, ext)
        if len(features) < SEQ_LEN:
            continue

        # Use last day only
        recent = np.clip((features[-SEQ_LEN:] - fmean) / fstd, -5, 5)
        x = recent[-1:].astype(np.float32)  # (1, 68)

        # Predict
        prob = clf.predict_proba(x)[0][1]
        pred_return = reg.predict(x)[0]
        direction = "UP" if prob > 0.5 else "DOWN"
        confidence = max(prob, 1 - prob)

        # Actual
        june25_price = float(closes[-1])
        actual_price = ACTUAL.get(sym)
        if actual_price is None:
            continue

        actual_change = ((actual_price - june25_price) / june25_price) * 100
        actual_dir = "UP" if actual_price > june25_price else "DOWN"
        hit = "✅" if direction == actual_dir else "❌"

        if direction == actual_dir:
            correct += 1
        total += 1

        if direction == "UP":
            up_total += 1
            if direction == actual_dir:
                up_correct += 1
        else:
            down_total += 1
            if direction == actual_dir:
                down_correct += 1

        results.append({
            "symbol": sym, "june25": june25_price, "june26": actual_price,
            "change_pct": actual_change, "pred_dir": direction,
            "confidence": confidence, "pred_return": pred_return,
            "actual_dir": actual_dir, "correct": direction == actual_dir
        })

        print(f"{sym:<10} {june25_price:>10.2f} {actual_price:>10.2f} {actual_change:>+6.2f}% {direction:>5} {confidence:>5.1%} {hit:>7}")

    print(f"\n{'='*62}")
    print(f"OVERALL: {correct}/{total} = {correct/total:.1%}")
    print(f"UP predictions:   {up_correct}/{up_total} = {up_correct/max(up_total,1):.1%}")
    print(f"DOWN predictions: {down_correct}/{down_total} = {down_correct/max(down_total,1):.1%}")

    # Save results (convert numpy to python types)
    def convert_types(r):
        return {k: float(v) if isinstance(v, (np.floating, np.float32, np.float64)) else int(v) if isinstance(v, (np.integer, np.int32, np.int64)) else v for k, v in r.items()}
    with open("validation_june26.json", "w") as f:
        json.dump([convert_types(r) for r in results], f, indent=2)
    print(f"\nSaved to validation_june26.json")


if __name__ == "__main__":
    main()
