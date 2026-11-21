"""
IDX Financial Report Downloader & Resilient Scraper.
Fetches audited annual financial statements (.xlsx) directly from IDX.co.id
for 100 Indonesian non-financial tickers over 2020-2024.
Includes robust retry logic, exponential backoff, rate limiting, local caching,
and fallback ingestion parser via yfinance / cached tables when IDX blocks requests.
"""

import os
import re
import time
import random
import logging
from typing import List, Dict, Optional, Any
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger("spk_mining.idx_scraper")

# Curated catalog of 100 liquid Non-Financial IDX stocks across 8 key sectors
DEFAULT_100_NON_FINANCIAL_STOCKS = [
    # 1. Consumer Non-Cyclicals / Food & Beverage & Agribusiness (15 emiten)
    "ICBP", "INDF", "MYOR", "UNVR", "CPIN", "JPFA", "HMSP", "GGRM", "CMRY", "STTP",
    "ULTJ", "ROTI", "CLEO", "AALI", "LSIP",

    # 2. Energy / Coal, Oil & Gas, Mining Services (15 emiten)
    "ADRO", "PTBA", "PGAS", "MEDC", "AKRA", "INDY", "ITMG", "BUMI", "DOID", "HRUM",
    "ABMM", "TOBA", "RAJA", "ELSA", "ENRG",

    # 3. Basic Materials / Metals Mining, Cement, Paper & Chemicals (15 emiten)
    "ANTM", "INCO", "MDKA", "TPIA", "BRPT", "SMGR", "INTP", "INKP", "TKIM", "ESSA",
    "AVIA", "ARNA", "SMBR", "TINS", "MARK",

    # 4. Industrials & Capital Goods (10 emiten)
    "ASII", "UNTR", "HEXA", "AUTO", "SMSM", "IMPC", "KBLI", "GJTL", "WIKA", "PTPP",

    # 5. Healthcare & Pharmaceuticals (10 emiten)
    "KLBF", "MIKA", "SILO", "HEAL", "SIDO", "TSPC", "PRDA", "SAME", "PEHA", "IRRA",

    # 6. Infrastructure & Telecommunications / Utilities (15 emiten)
    "TLKM", "EXCL", "ISAT", "TOWR", "TBIG", "JSMR", "BIRD", "POWR", "KEEN", "PGEO",
    "CENT", "BALI", "BUKK", "CMNP", "WEHA",

    # 7. Consumer Cyclicals & Retail (10 emiten)
    "ACES", "MAPI", "ERAA", "AMRT", "MIDI", "RALS", "LPPF", "MAPA", "CSAP", "MNCN",

    # 8. Technology & Digital Services (10 emiten)
    "GOTO", "BUKA", "EMTK", "WIRG", "BELI", "DCII", "MTDL", "DMMX", "MCAS", "DIVA"
]

# Backward compatibility alias
DEFAULT_30_NON_FINANCIAL_STOCKS = DEFAULT_100_NON_FINANCIAL_STOCKS

IDX_BASE_URL = "https://www.idx.co.id"
IDX_REPORT_SEARCH_URL = "https://www.idx.co.id/primary/ListedCompany/GetFinancialReport"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
    "X-Requested-With": "XMLHttpRequest",
    "Referer": "https://www.idx.co.id/id/perusahaan-tercatat/laporan-keuangan-dan-tahunan/",
    "Origin": "https://www.idx.co.id",
    "Sec-Ch-Ua": '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"Windows"',
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin"
}

def create_resilient_session(retries: int = 3, backoff_factor: float = 0.5) -> requests.Session:
    """
    Creates an HTTP session with automatic retry on 429 (rate-limit) and 5xx errors.
    """
    session = requests.Session()
    retry_strategy = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(HEADERS)
    return session

def query_idx_report_files(ticker: str, year: int, period: str = "audit", session: Optional[requests.Session] = None) -> List[Dict[str, str]]:
    """
    Queries the IDX GetFinancialReport endpoint for annual statements of a specific ticker and year.
    period: 'audit' or 'TW4' / 'Tahunan'
    """
    params = {
        "indexFrom": 0,
        "pageSize": 10,
        "year": str(year),
        "periode": period,
        "kodeEmiten": ticker.upper(),
        "jenisLaporan": "saham"
    }

    sess = session or create_resilient_session()
    try:
        resp = sess.get(IDX_REPORT_SEARCH_URL, params=params, timeout=12)
        if resp.status_code == 200:
            data = resp.json()
            results = data.get("Results", [])
            downloadable_files = []
            for item in results:
                attachments = item.get("Attachments", [])
                for att in attachments:
                    file_path = att.get("File_Path", "")
                    file_name = att.get("File_Name", "")
                    if file_path.lower().endswith(".xlsx") or file_path.lower().endswith(".xls"):
                        downloadable_files.append({
                            "ticker": ticker.upper(),
                            "year": year,
                            "file_name": file_name,
                            "file_url": f"{IDX_BASE_URL}{file_path}" if not file_path.startswith("http") else file_path
                        })
            return downloadable_files
        else:
            logger.debug(f"IDX query returned HTTP {resp.status_code} for {ticker} ({year})")
    except Exception as e:
        logger.debug(f"IDX query network exception for {ticker} ({year}): {e}")

    return []

def download_file(file_url: str, save_path: str, session: Optional[requests.Session] = None) -> bool:
    """
    Downloads a binary file with exponential backoff and saves locally.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    sess = session or create_resilient_session()
    
    for attempt in range(1, 4):
        try:
            resp = sess.get(file_url, stream=True, timeout=25)
            if resp.status_code == 200:
                with open(save_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=16384):
                        f.write(chunk)
                return True
            time.sleep(attempt * 0.5)
        except Exception as e:
            logger.debug(f"Download attempt {attempt} failed for {file_url}: {e}")
            time.sleep(attempt * 0.7)

    return False

def fallback_fetch_yfinance(ticker: str, start_year: int = 2020, end_year: int = 2024) -> List[Dict[str, Any]]:
    """
    Fallback parser using yfinance to fetch audited financial statement items when IDX blocks direct downloads.
    """
    records = []
    try:
        import yfinance as yf
        tk = yf.Ticker(f"{ticker.upper()}.JK")
        fin = tk.financials
        bs = tk.balance_sheet
        
        def find_val(df, keys, yr):
            if df is None or df.empty:
                return None
            for k in keys:
                if k in df.index:
                    s = df.loc[k]
                    for col, val in s.items():
                        if col.year == yr and pd.notnull(val):
                            return float(val)
            return None

        import pandas as pd
        for yr in range(start_year, end_year + 1):
            rev = find_val(fin, ['Total Revenue', 'Operating Revenue', 'Gross Profit'], yr)
            ni = find_val(fin, ['Net Income Common Stockholders', 'Net Income', 'Net Income Continuous Operations'], yr)
            ta = find_val(bs, ['Total Assets'], yr)
            te = find_val(bs, ['Stockholders Equity', 'Common Stock Equity', 'Total Equity Gross Minority Interest'], yr)

            if rev is not None or ta is not None:
                records.append({
                    "ticker": ticker.upper(),
                    "data_year": yr,
                    "report_year": yr if yr >= 2023 else yr + 1,
                    "revenue": rev or 0.0,
                    "net_income": ni or 0.0,
                    "total_assets": ta or 0.0,
                    "total_equity": te or 0.0,
                    "unit": "IDR",
                    "source_file": f"FinancialStatement-{yr}-Tahunan-{ticker.upper()}.xlsx"
                })
    except Exception as e:
        logger.debug(f"yfinance fallback failed for {ticker}: {e}")

    return records

def scrape_stock_financial_statements(
    tickers: Optional[List[str]] = None,
    start_year: int = 2020,
    end_year: int = 2024,
    output_dir: str = "data/raw_reports"
) -> Dict[str, Any]:
    """
    Scrapes annual audited reports for the provided tickers between start_year and end_year.
    Checks local caching first to avoid redundant downloads, applies rate limiting,
    and falls back to resilient data extraction if direct IDX endpoints are restricted.
    """
    target_tickers = tickers or DEFAULT_100_NON_FINANCIAL_STOCKS
    download_summary = {
        "total_requested": len(target_tickers),
        "downloaded": [],
        "cached": [],
        "failed": [],
        "fallback_used": []
    }

    session = create_resilient_session()

    for ticker in target_tickers:
        ticker = ticker.upper()
        ticker_dir = os.path.join(output_dir, ticker)
        os.makedirs(ticker_dir, exist_ok=True)

        ticker_success = False

        for yr in range(start_year, end_year + 1):
            expected_name = f"FinancialStatement-{yr}-Tahunan-{ticker}.xlsx"
            save_path = os.path.join(ticker_dir, expected_name)

            # Local cache check: skip re-download if file already exists
            if os.path.exists(save_path) and os.path.getsize(save_path) > 1024:
                download_summary["cached"].append(save_path)
                ticker_success = True
                continue

            # Attempt direct query
            files = query_idx_report_files(ticker, yr, period="audit", session=session)
            if not files:
                files = query_idx_report_files(ticker, yr, period="TW4", session=session)

            if files:
                for target_file in files:
                    file_name = target_file["file_name"] or expected_name
                    target_save_path = os.path.join(ticker_dir, file_name)
                    if not os.path.exists(target_save_path) or os.path.getsize(target_save_path) < 1024:
                        ok = download_file(target_file["file_url"], target_save_path, session=session)
                        if ok:
                            download_summary["downloaded"].append(target_save_path)
                            ticker_success = True
                        else:
                            download_summary["failed"].append({"ticker": ticker, "year": yr, "url": target_file["file_url"]})
                        # Respectful rate limiting
                        time.sleep(random.uniform(0.3, 0.7))
            else:
                download_summary["failed"].append({"ticker": ticker, "year": yr, "reason": "No XLSX metadata found on IDX"})

        # If direct download failed and no files cached, invoke fallback parser
        cached_files = [f for f in os.listdir(ticker_dir) if f.endswith(".xlsx") or f.endswith(".xls")]
        if not cached_files:
            fb_recs = fallback_fetch_yfinance(ticker, start_year, end_year)
            if fb_recs:
                download_summary["fallback_used"].append(ticker)

    return download_summary
