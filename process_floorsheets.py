"""Process floorsheet CSVs into per-stock daily features.

For each trading day and each stock symbol, computes:
  - total_trades: number of transactions
  - total_qty: total shares traded
  - total_amount: total Rs. turnover
  - avg_trade_size: mean shares per trade
  - large_trade_ratio: fraction of trades > 1000 shares
  - unique_buyers: distinct broker IDs buying
  - unique_sellers: distinct broker IDs selling
  - top5_buy_ratio: top-5 buyer broker qty / total buy qty
  - top5_sell_ratio: top-5 seller broker qty / total sell qty
  - net_broker_pressure: (unique_buyers - unique_sellers) / max(buyers, sellers)

Output: data/floorsheet_features.csv
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path
import sys

FLOOR_DIR = Path(__file__).parent / "data" / "floorsheets"
OUT_FILE = Path(__file__).parent / "data" / "floorsheet_features.csv"


def process_one_floorsheet(filepath):
    """Process a single floorsheet CSV into per-stock daily features."""
    df = pd.read_csv(filepath, quotechar='"')
    if df.empty:
        return None

    # Standardize column names
    cols = {c.lower().strip(): c for c in df.columns}
    sym_col = cols.get("stock_symbol", cols.get("symbol", "stock_symbol"))
    buyer_col = cols.get("buyer", "buyer")
    seller_col = cols.get("seller", "seller")
    qty_col = cols.get("quantity", "quantity")
    amount_col = cols.get("amount", "amount")
    date_col = cols.get("date", "date")

    df = df.rename(columns={sym_col: "symbol", buyer_col: "buyer", seller_col: "seller",
                            qty_col: "qty", amount_col: "amount", date_col: "date"})

    # Clean amount and qty columns (remove commas, convert to float)
    for col in ["amount", "qty"]:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")

    features = []
    for sym, grp in df.groupby("symbol"):
        qty = grp["qty"]
        total_qty = qty.sum()
        total_trades = len(grp)
        total_amount = float(df.loc[grp.index, "amount"].sum())

        # Buyers/sellers
        buyers = grp["buyer"].value_counts()
        sellers = grp["seller"].value_counts()
        unique_buyers = len(buyers)
        unique_sellers = len(sellers)

        # Top-5 broker concentration
        buy_qty_by_broker = grp.groupby("buyer")["qty"].sum().sort_values(ascending=False)
        sell_qty_by_broker = grp.groupby("seller")["qty"].sum().sort_values(ascending=False)

        total_buy_qty = buy_qty_by_broker.sum()
        total_sell_qty = sell_qty_by_broker.sum()

        top5_buy_ratio = (buy_qty_by_broker.head(5).sum() / total_buy_qty) if total_buy_qty > 0 else 0
        top5_sell_ratio = (sell_qty_by_broker.head(5).sum() / total_sell_qty) if total_sell_qty > 0 else 0

        # Large trades (> 1000 shares)
        large_trades = (qty > 1000).sum()
        large_trade_ratio = large_trades / total_trades if total_trades > 0 else 0

        # Net broker pressure
        max_brokers = max(unique_buyers, unique_sellers, 1)
        net_broker_pressure = (unique_buyers - unique_sellers) / max_brokers

        features.append({
            "date": grp["date"].iloc[0],
            "symbol": sym,
            "fs_total_trades": total_trades,
            "fs_total_qty": total_qty,
            "fs_total_amount": total_amount,
            "fs_avg_trade_size": total_qty / total_trades if total_trades > 0 else 0,
            "fs_large_trade_ratio": large_trade_ratio,
            "fs_unique_buyers": unique_buyers,
            "fs_unique_sellers": unique_sellers,
            "fs_top5_buy_ratio": top5_buy_ratio,
            "fs_top5_sell_ratio": top5_sell_ratio,
            "fs_net_broker_pressure": net_broker_pressure,
        })

    return pd.DataFrame(features)


def main():
    files = sorted(f for f in os.listdir(FLOOR_DIR) if f.endswith(".csv"))
    print(f"Processing {len(files)} floorsheet files...")

    all_features = []
    for i, f in enumerate(files):
        result = process_one_floorsheet(FLOOR_DIR / f)
        if result is not None:
            all_features.append(result)
        if (i + 1) % 20 == 0:
            print(f"  Progress: {i+1}/{len(files)}")

    if not all_features:
        print("No floorsheet data processed!")
        return

    df = pd.concat(all_features, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    df.to_csv(OUT_FILE, index=False)
    print(f"\nSaved {len(df)} rows for {df['symbol'].nunique()} symbols across {df['date'].nunique()} days")
    print(f"Columns: {list(df.columns)}")
    print(f"File: {OUT_FILE}")

    # Show sample
    sample = df[df["symbol"] == "NABIL"].tail(5)
    if not sample.empty:
        print(f"\nSample (NABIL last 5 days):")
        print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
