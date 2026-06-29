"""Feature engineering — compute all 68 features per stock per day."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).parent
FUND_DIR = BASE / "data" / "fundamentals"

SEQ_LEN = 60
# Train a model for every trading day 1-10, plus 14 and 21 for longer forecasts
HORIZONS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 21]
INDEX_FILE = BASE / "data" / "nepse_index.csv"
SECTOR_FILE = BASE / "data" / "sector_daily_features.csv"
FLOORSHEET_FILE = BASE / "data" / "floorsheet_features.csv"
SECTOR_MAP_FILE = BASE / "data" / "sector_mapping.json"

# ─── Column Definitions ────────────────────────────────────────────────

TECHNICAL_COLS = [
    "ltp", "open", "high", "low", "qty", "turnover",
    "sma_5", "sma_10", "sma_20", "sma_50",
    "ema_5", "ema_10", "ema_20",
    "rsi_14", "macd", "macd_signal",
    "bb_upper", "bb_lower",
    "vol_ratio", "momentum_5", "momentum_10",
    "return", "volatility_10",
]
FUNDAMENTAL_COLS = [
    "eps", "pe_ratio", "pb_ratio", "roe", "roa",
    "book_value", "net_profit_ttm", "revenue_ttm", "net_margin_ttm",
    "eps_yoy_growth", "bvps_yoy_growth",
    "sector_pe_avg", "sector_pb_avg",
    "dividend_yield_calc", "dividend_payout_ratio", "discount_from_graham",
]
SECTOR_CMP_COLS = [
    "pe_vs_sector", "pb_vs_sector", "roe_vs_sector",
    "roa_vs_sector", "yoy_vs_sector", "qoq_vs_sector",
]
HOLDING_COLS = [
    "promoter_holding", "mutual_fund_holdings", "top_broker_concentration",
]
TREND_COLS = ["pe_trend", "pb_trend", "ps_trend"]
META_COLS = ["company_age_days", "company_class_a", "listed_years"]
MARKET_COLS = ["nepse_return", "nepse_momentum_5", "nepse_volatility_10"]
FLOORSHEET_COLS = [
    "fs_total_trades", "fs_avg_trade_size", "fs_large_trade_ratio",
    "fs_unique_buyers", "fs_unique_sellers",
    "fs_top5_buy_ratio", "fs_top5_sell_ratio", "fs_net_broker_pressure",
]
SECTOR_IDX_COLS = [
    "sector_return", "sector_momentum_5", "sector_volatility_10",
]

STATIC_COLS = FUNDAMENTAL_COLS + SECTOR_CMP_COLS + HOLDING_COLS + TREND_COLS + META_COLS
TIMEVARYING_EXT_COLS = MARKET_COLS + FLOORSHEET_COLS + SECTOR_IDX_COLS
ALL_FEATURE_COLS = TECHNICAL_COLS + STATIC_COLS + TIMEVARYING_EXT_COLS
N_FEATURES = len(ALL_FEATURE_COLS)  # 68

# ─── Helpers ───────────────────────────────────────────────────────────

def _sf(val, default=0.0):
    if val is None or val == "":
        return default
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default

# ─── Technical Indicators (pure numpy) ─────────────────────────────────

def compute_technical(arr):
    """arr: (N, 6) = [ltp, open, high, low, qty, turnover]. Returns (N, 23)."""
    c = arr[:, 0].astype(np.float64)
    v = arr[:, 4].astype(np.float64)
    n = len(arr)
    f = np.zeros((n, 23), dtype=np.float32)

    f[:, 0:6] = arr[:, 0:6]

    cs = pd.Series(c)
    for i, w in enumerate([5, 10, 20, 50]):
        f[:, 6 + i] = cs.rolling(w).mean().values
    for i, w in enumerate([5, 10, 20]):
        f[:, 10 + i] = cs.ewm(span=w, adjust=False).mean().values

    delta = np.diff(c, prepend=c[0])
    gain = pd.Series(np.where(delta > 0, delta, 0.0)).rolling(14).mean().values
    loss = pd.Series(np.where(delta < 0, -delta, 0.0)).rolling(14).mean().values
    loss = np.where(loss < 1e-10, 1e-10, loss)
    f[:, 13] = 100 - (100 / (1 + gain / loss))

    ema12 = cs.ewm(span=12, adjust=False).mean().values
    ema26 = cs.ewm(span=26, adjust=False).mean().values
    macd = ema12 - ema26
    f[:, 14] = macd
    f[:, 15] = pd.Series(macd).ewm(span=9, adjust=False).mean().values

    sma20 = cs.rolling(20).mean().values
    std20 = cs.rolling(20).std().values
    f[:, 16] = sma20 + 2 * std20
    f[:, 17] = sma20 - 2 * std20

    vol_sma = pd.Series(v).rolling(10).mean().values
    vol_sma = np.where(vol_sma < 1e-10, 1e-10, vol_sma)
    f[:, 18] = v / vol_sma

    f[:, 19] = cs.pct_change(5).values
    f[:, 20] = cs.pct_change(10).values
    ret = cs.pct_change().values
    f[:, 21] = ret
    f[:, 22] = pd.Series(ret).rolling(10).std().values

    return f

# ─── Static Features (constant per stock) ──────────────────────────────

def compute_static(symbol, fund_cache):
    """Returns (31,) array for STATIC_COLS."""
    safe = symbol.replace("/", "-")
    path = FUND_DIR / f"{safe}.json"
    fund = None
    if path.exists():
        try:
            fund = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass

    vals = np.zeros(len(STATIC_COLS), dtype=np.float32)

    if fund is None:
        return vals

    # Fundamental snapshot (16)
    for i, col in enumerate(FUNDAMENTAL_COLS):
        vals[i] = _sf(fund.get(col))

    # Dividend yield
    divs = fund.get("dividends", [])
    vals[FUNDAMENTAL_COLS.index("dividend_yield_calc")] = _sf(divs[0].get("total_dividend", 0)) if divs else 0.0

    # funda_table
    ft = fund.get("funda_table", {})
    if not isinstance(ft, dict):
        ft = {}
    vals[FUNDAMENTAL_COLS.index("dividend_payout_ratio")] = _sf(ft.get("total_dividend_payout_ratio"))
    vals[FUNDAMENTAL_COLS.index("discount_from_graham")] = _sf(ft.get("discount_from_graham_num"))

    # Sector comparison (6)
    base = len(FUNDAMENTAL_COLS)
    for i, col in enumerate(SECTOR_CMP_COLS):
        vals[base + i] = _sf(ft.get(col))

    # Holdings (3)
    oh = fund.get("otherHoldings", {})
    if isinstance(oh, dict):
        vals[base + 6] = _sf(oh.get("mutual_fund_hold", 0))  # mutual_fund_holdings
        brk = oh.get("brk_holding", [])
        if isinstance(brk, list) and brk:
            total = sum(_sf(b.get("quantity", 0)) for b in brk)
            top = _sf(brk[0].get("quantity", 0))
            vals[base + 7] = (top / total) if total > 0 else 0.0  # top_broker_concentration
        else:
            vals[base + 7] = 0.0
    else:
        vals[base + 6] = 0.0
        vals[base + 7] = 0.0
    vals[base + 5] = _sf(fund.get("promoter_holding"))  # promoter_holding

    # Quarterly trends (3)
    trend_base = base + len(SECTOR_CMP_COLS) + len(HOLDING_COLS)
    oqg = fund.get("otherQuartGrowths", [])
    if oqg and len(oqg) >= 2:
        s = sorted(oqg, key=lambda x: x.get("date", ""))
        vals[trend_base + 0] = _sf(s[-1].get("pe_ratio")) - _sf(s[0].get("pe_ratio"))
        vals[trend_base + 1] = _sf(s[-1].get("pb_ratio")) - _sf(s[0].get("pb_ratio"))
        vals[trend_base + 2] = _sf(s[-1].get("ps")) - _sf(s[0].get("ps"))

    # Company meta (3)
    meta_base = trend_base + len(TREND_COLS)
    sg = fund.get("stocksGenralInfo", {})
    if not isinstance(sg, dict):
        sg = {}
    listed = sg.get("listed_date")
    if listed:
        try:
            ld = datetime.strptime(str(listed)[:10], "%Y-%m-%d")
            vals[meta_base + 0] = float((datetime.now() - ld).days)
            vals[meta_base + 2] = float((datetime.now() - ld).days / 365.25)
        except (ValueError, TypeError):
            pass
    cc = sg.get("company_class") or fund.get("company_class", "")
    vals[meta_base + 1] = 1.0 if str(cc).strip().upper() == "A" else 0.0

    return vals

# ─── External Time-Varying Data (loaded once) ──────────────────────────

class ExternalData:
    """Pre-loads market index, sector, and floorsheet data as date-keyed dicts."""

    def __init__(self):
        # Market index
        self.market = {}
        if INDEX_FILE.exists():
            idx = pd.read_csv(INDEX_FILE)
            idx["date"] = pd.to_datetime(idx["date"])
            idx = idx.sort_values("date")
            idx["nepse_return"] = idx["close"].pct_change()
            idx["nepse_momentum_5"] = idx["close"].pct_change(5)
            idx["nepse_volatility_10"] = idx["nepse_return"].rolling(10).std()
            for _, row in idx.iterrows():
                self.market[row["date"]] = np.array(
                    [row["nepse_return"], row["nepse_momentum_5"], row["nepse_volatility_10"]],
                    dtype=np.float32)

        # Sector mapping
        self.sector_map = {}
        if SECTOR_MAP_FILE.exists():
            self.sector_map = json.loads(SECTOR_MAP_FILE.read_text(encoding="utf-8"))

        # Sector daily features
        self.sector = {}
        if SECTOR_FILE.exists():
            sdf = pd.read_csv(SECTOR_FILE)
            sdf["date"] = pd.to_datetime(sdf["date"])
            for _, row in sdf.iterrows():
                self.sector[row["date"]] = row

        # Floorsheet
        self.floorsheet = {}
        if FLOORSHEET_FILE.exists():
            fs = pd.read_csv(FLOORSHEET_FILE)
            fs["date"] = pd.to_datetime(fs["date"])
            for _, row in fs.iterrows():
                key = (row["symbol"], row["date"])
                self.floorsheet[key] = np.array(
                    [row.get(c, 0.0) for c in FLOORSHEET_COLS], dtype=np.float32)

    def get_market(self, date):
        return self.market.get(date, self.market.get(self._prev_date(date), np.zeros(3, dtype=np.float32)))

    def get_floorsheet(self, symbol, date):
        return self.floorsheet.get((symbol, date), np.zeros(8, dtype=np.float32))

    def get_sector(self, symbol, date):
        info = self.sector_map.get(symbol)
        if not info:
            return np.zeros(3, dtype=np.float32)
        sector = info.get("sector", "")
        row = self.sector.get(date)
        if row is None:
            row = self.sector.get(self._prev_date(date))
        if row is None:
            return np.zeros(3, dtype=np.float32)
        return np.array([
            _sf(row.get(f"{sector}_return")),
            _sf(row.get(f"{sector}_momentum_5")),
            _sf(row.get(f"{sector}_volatility_10")),
        ], dtype=np.float32)

    @staticmethod
    def _prev_date(date):
        """Return date - 1 day (for forward-fill approximation)."""
        try:
            return date - pd.Timedelta(days=1)
        except Exception:
            return date


# ─── Full Feature Matrix ───────────────────────────────────────────────

def build_features(df, symbol, ext_data):
    """Build (N, 68) feature matrix for one stock.
    df: price CSV as DataFrame (ascending date)
    Returns: features (N, 68), closes (N,), dates (N,)
    """
    n = len(df)

    # Technical (N, 23)
    ohlcv = df[["ltp", "open", "high", "low", "qty", "turnover"]].values.astype(np.float64)
    tech = compute_technical(ohlcv)

    # Static (N, 31) — tile constant values
    static_vec = compute_static(symbol, None)
    static_block = np.tile(static_vec, (n, 1))

    # External time-varying (N, 14)
    dates = pd.to_datetime(df["date"]).values
    ext = np.zeros((n, 14), dtype=np.float32)
    prev_market = np.zeros(3, dtype=np.float32)
    prev_sector = np.zeros(3, dtype=np.float32)
    for i, d in enumerate(dates):
        m = ext_data.get_market(d)
        ext[i, 0:3] = m
        ext[i, 3:11] = ext_data.get_floorsheet(symbol, d)
        s = ext_data.get_sector(symbol, d)
        ext[i, 11:14] = s

    # Combine: (N, 68)
    features = np.hstack([tech, static_block, ext])
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    closes = df["ltp"].values.astype(np.float32)
    return features, closes, dates
