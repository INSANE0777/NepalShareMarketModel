"""Download fundamental data (EPS, P/E, ROE, dividends, etc.) for all NEPSE equity companies.

Sources:
  - NepseAlpha (scraped via Cloudflare bypass): quarterly financials, ratios, holdings
  - Nepse-All-Scraper CDN (free): dividend history CSVs

Output: data/fundamentals/{SYMBOL}.json
"""
import os
import json
import time
import requests
import cloudscraper
from pathlib import Path

CDN_BASE = "https://cdn.jsdelivr.net/gh/SamirWagle/Nepse-All-Scraper@main"
DATA_DIR = Path(__file__).parent / "data"
FUND_DIR = DATA_DIR / "fundamentals"
EQUITY_LIST = DATA_DIR / "equity_symbols.json"

# Fields to extract from NepseAlpha Inertia page props
FUNDA_FIELDS = [
    "pe_ratio", "pb_ratio", "roe", "roa", "dividend_yield",
    "peg_ratio", "graham_number",
]
MASTER_FIELDS = [
    "eps", "book_value", "shares_outstanding", "mfi_14",
    "52_week_high", "52_week_low",
]
GENERAL_FIELDS = [
    "promoter_holding", "public_holding",
]
QUARTERLY_FIELDS = [
    "roe_ttm", "roa_ttm", "net_margin_ttm", "asset_turnover_ttm",
    "eps_ttm", "eps_yoy_growth", "bvps", "bvps_yoy_growth",
    "net_profit_till_qtr", "netprofitqtrly_yoy_growth",
    "revenue_till_qtr", "revenuetillqtr_yoy_growth",
    "net_profit_ttm", "netprofitttmqtrl_yoy_growth",
    "revenue_ttm", "revenuettm_yoy_growth",
]


def scrape_nepsealpha_fundamentals(symbol, scraper):
    """Scrape fundamental data for a single symbol from NepseAlpha."""
    url = f"https://nepsealpha.com/stocks/{symbol}/info"
    try:
        r = scraper.get(url, timeout=30)
        if r.status_code != 200:
            return None

        import re, html
        match = re.search(r'data-page="([^"]+)"', r.text)
        if not match:
            return None

        data = json.loads(html.unescape(match.group(1)))
        props = data.get("props", {})

        fund = {"symbol": symbol}

        # funda_table — save the whole thing (has sector scores, Graham, payout)
        ft = props.get("funda_table", {})
        fund["funda_table"] = ft
        for f in FUNDA_FIELDS:
            fund[f] = ft.get(f)

        # masterData
        md = props.get("masterData", {})
        fund["eps"] = md.get("eps")
        fund["book_value"] = md.get("book_value")
        fund["shares_outstanding"] = md.get("shares_outstnading")
        fund["mfi_14"] = md.get("mfi_14")
        fund["52_week_high"] = md.get("_52_weeks_hi")
        fund["52_week_low"] = md.get("_52_weeks_lo")

        # stocksGenralInfo — save whole thing (has listed_date, company_class, CEO, etc.)
        sg = props.get("stocksGenralInfo", {})
        fund["stocksGenralInfo"] = sg
        fund["promoter_holding"] = sg.get("promoter_holding")
        fund["public_holding"] = sg.get("public_holding")
        fund["listed_date"] = sg.get("listed_date")
        fund["company_class"] = sg.get("company_class")
        fund["sector_name"] = sg.get("sector") or ft.get("sector_name")

        # pe_pb_avg (sector averages)
        pp = props.get("pe_pb_avg", {})
        fund["sector_pe_avg"] = pp.get("pe_avg")
        fund["sector_pb_avg"] = pp.get("pb_avg")

        # financialsEPS
        fe = props.get("financialsEPS", {})
        fund["latest_eps"] = fe.get("value")
        fund["fiscal_year"] = fe.get("fiscal_year")
        fund["quarter"] = fe.get("quarter")

        # quartesGrowths — save full history (128 records, 16 metrics, quarterly)
        qg = props.get("quartesGrowths", [])
        fund["quartesGrowths"] = qg
        for item in qg:
            p = item.get("particulars")
            if p and p not in fund:
                fund[p] = item.get("value")
        if qg:
            fund["financial_date"] = qg[0].get("financial_date")

        # otherQuartGrowths — quarterly P/E, P/B, P/S history (8 quarters)
        fund["otherQuartGrowths"] = props.get("otherQuartGrowths", [])

        # otherHoldings — broker holdings + mutual fund holdings
        fund["otherHoldings"] = props.get("otherHoldings", {})

        # stock_info — sector, type, full name
        fund["stock_info"] = props.get("stock_info", {})

        return fund

    except Exception as e:
        return {"symbol": symbol, "error": str(e)}


def download_dividends(symbol):
    """Download dividend CSV from CDN."""
    safe = symbol.replace("/", "-")
    url = f"{CDN_BASE}/data/company-wise/{safe}/dividend.csv"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200 and len(r.text) > 20:
            return r.text
    except:
        pass
    return None


def parse_dividends(csv_text):
    """Parse dividend CSV into structured data."""
    if not csv_text:
        return []
    lines = csv_text.strip().split("\n")
    if len(lines) < 2:
        return []
    headers = [h.strip() for h in lines[0].split(",")]
    dividends = []
    for line in lines[1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= len(headers):
            row = {}
            for h, v in zip(headers, parts):
                # Try to convert numeric strings
                try:
                    if "." in v:
                        row[h] = float(v)
                    else:
                        row[h] = int(v)
                except (ValueError, TypeError):
                    row[h] = v
            dividends.append(row)
    return dividends


def main():
    FUND_DIR.mkdir(parents=True, exist_ok=True)

    # Load equity symbols
    if EQUITY_LIST.exists():
        symbols = json.loads(EQUITY_LIST.read_text())
    else:
        print("Run download_data.py first to get equity symbol list")
        return

    print(f"Scraping fundamentals for {len(symbols)} equity companies...")

    scraper = cloudscraper.create_scraper()
    success = 0
    failed = []

    for i, sym in enumerate(symbols):
        # Skip if already downloaded (for resume)
        out = FUND_DIR / f"{sym.replace('/', '-')}.json"
        if out.exists():
            success += 1
            continue

        # Scrape NepseAlpha
        fund = scrape_nepsealpha_fundamentals(sym, scraper)

        # Download dividends from CDN
        div_csv = download_dividends(sym)
        if div_csv:
            fund = fund or {"symbol": sym}
            fund["dividends"] = parse_dividends(div_csv)

        if fund and "error" not in fund:
            out.write_text(json.dumps(fund, indent=2, default=str), encoding="utf-8")
            success += 1
        else:
            failed.append(sym)

        if (i + 1) % 20 == 0:
            print(f"  Progress: {i+1}/{len(symbols)} ({success} ok)")

        # Rate limit - be respectful
        time.sleep(0.5)

    print(f"\nDone: {success}/{len(symbols)} companies")
    if failed:
        print(f"Failed: {failed[:10]}{'...' if len(failed) > 10 else ''}")


if __name__ == "__main__":
    main()
