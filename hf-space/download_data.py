"""Download OHLCV price data for all NEPSE equity companies from Nepse-All-Scraper CDN."""
import requests
import json
import os
import time
from pathlib import Path

CDN_BASE = "https://cdn.jsdelivr.net/gh/SamirWagle/Nepse-All-Scraper@main"
DATA_DIR = Path(__file__).parent / "data" / "prices"
EQUITY_LIST = Path(__file__).parent / "data" / "equity_symbols.json"


def get_equity_symbols():
    """Get equity-only symbols by cross-referencing NEPSE company list with scraper list."""
    r = requests.get(f"{CDN_BASE}/data/company_list.json", timeout=15)
    scraper_symbols = set(r.json())

    from nepse_data_api import Nepse
    nepse = Nepse()
    companies = nepse.get_company_list()
    equity_symbols = {c["symbol"] for c in companies if c["instrumentType"] == "Equity"}

    available = sorted(scraper_symbols & equity_symbols)
    print(f"Equity companies with price data: {len(available)}")

    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    EQUITY_LIST.write_text(json.dumps(available, indent=2))
    return available


def download_prices(symbol, retries=3):
    safe = symbol.replace("/", "-")
    url = f"{CDN_BASE}/data/company-wise/{safe}/prices.csv"
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200 and len(r.text) > 50:
                out = DATA_DIR / f"{safe}.csv"
                out.write_text(r.text)
                return r.text.strip().count("\n")
            elif r.status_code == 404:
                return 0
        except requests.RequestException:
            if attempt < retries - 1:
                time.sleep(2)
    return 0


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if EQUITY_LIST.exists():
        symbols = json.loads(EQUITY_LIST.read_text())
        print(f"Loaded {len(symbols)} equity symbols from cache")
    else:
        symbols = get_equity_symbols()

    success = 0
    failed = []
    for i, sym in enumerate(symbols):
        rows = download_prices(sym)
        if rows > 0:
            success += 1
        else:
            failed.append(sym)
        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{len(symbols)} ({success} ok)")

    print(f"\nDownloaded: {success}/{len(symbols)} companies")
    if failed:
        print(f"Failed: {failed[:10]}{'...' if len(failed) > 10 else ''}")


if __name__ == "__main__":
    main()
