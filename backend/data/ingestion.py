"""
Data Ingestion and Feature Engineering module for EmitenLab.
Extracts fundamental and financial metrics for 100 non-financial IDX stocks (2020-2024).
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

from backend.data.idx_parser import get_30_non_financial_data, get_100_non_financial_data, parse_uploaded_reports_directory

logger = logging.getLogger("emitenlab.ingestion")

DEFAULT_100_TICKERS = [
    # 1. Consumer Non-Cyclical (15)
    "ICBP", "INDF", "MYOR", "UNVR", "CPIN", "JPFA", "HMSP", "GGRM", "CMRY", "STTP",
    "ULTJ", "ROTI", "CLEO", "AALI", "LSIP",
    # 2. Energy (15)
    "ADRO", "PTBA", "PGAS", "MEDC", "AKRA", "INDY", "ITMG", "BUMI", "DOID", "HRUM",
    "ABMM", "TOBA", "RAJA", "ELSA", "ENRG",
    # 3. Basic Materials (15)
    "ANTM", "INCO", "MDKA", "TPIA", "BRPT", "SMGR", "INTP", "INKP", "TKIM", "ESSA",
    "AVIA", "ARNA", "SMBR", "TINS", "MARK",
    # 4. Industrials (10)
    "ASII", "UNTR", "HEXA", "AUTO", "SMSM", "IMPC", "KBLI", "GJTL", "WIKA", "PTPP",
    # 5. Healthcare (10)
    "KLBF", "MIKA", "SILO", "HEAL", "SIDO", "TSPC", "PRDA", "SAME", "PEHA", "IRRA",
    # 6. Infrastructure & Telco (15)
    "TLKM", "EXCL", "ISAT", "TOWR", "TBIG", "JSMR", "BIRD", "POWR", "KEEN", "PGEO",
    "CENT", "BALI", "BUKK", "CMNP", "WEHA",
    # 7. Consumer Cyclicals (10)
    "ACES", "MAPI", "ERAA", "AMRT", "MIDI", "RALS", "LPPF", "MAPA", "CSAP", "MNCN",
    # 8. Technology (10)
    "GOTO", "BUKA", "EMTK", "WIRG", "BELI", "DCII", "MTDL", "DMMX", "MCAS", "DIVA"
]

DEFAULT_TICKERS = DEFAULT_100_TICKERS
DEFAULT_30_TICKERS = DEFAULT_100_TICKERS[:30]

SECTOR_MAP = {
    # Consumer Non-Cyclical
    "ICBP": "Consumer Non-Cyclical", "INDF": "Consumer Non-Cyclical", "MYOR": "Consumer Non-Cyclical",
    "UNVR": "Consumer Non-Cyclical", "CPIN": "Consumer Non-Cyclical", "JPFA": "Consumer Non-Cyclical",
    "HMSP": "Consumer Non-Cyclical", "GGRM": "Consumer Non-Cyclical", "CMRY": "Consumer Non-Cyclical",
    "STTP": "Consumer Non-Cyclical", "ULTJ": "Consumer Non-Cyclical", "ROTI": "Consumer Non-Cyclical",
    "CLEO": "Consumer Non-Cyclical", "AALI": "Consumer Non-Cyclical", "LSIP": "Consumer Non-Cyclical",

    # Energy
    "ADRO": "Energy", "PTBA": "Energy", "PGAS": "Energy", "MEDC": "Energy", "AKRA": "Energy",
    "INDY": "Energy", "ITMG": "Energy", "BUMI": "Energy", "DOID": "Energy", "HRUM": "Energy",
    "ABMM": "Energy", "TOBA": "Energy", "RAJA": "Energy", "ELSA": "Energy", "ENRG": "Energy",

    # Basic Materials
    "ANTM": "Basic Materials", "INCO": "Basic Materials", "MDKA": "Basic Materials",
    "TPIA": "Basic Materials", "BRPT": "Basic Materials", "SMGR": "Basic Materials",
    "INTP": "Basic Materials", "INKP": "Basic Materials", "TKIM": "Basic Materials",
    "ESSA": "Basic Materials", "AVIA": "Basic Materials", "ARNA": "Basic Materials",
    "SMBR": "Basic Materials", "TINS": "Basic Materials", "MARK": "Basic Materials",

    # Industrials
    "ASII": "Industrials", "UNTR": "Industrials", "HEXA": "Industrials", "AUTO": "Industrials",
    "SMSM": "Industrials", "IMPC": "Industrials", "KBLI": "Industrials", "GJTL": "Industrials",
    "WIKA": "Industrials", "PTPP": "Industrials",

    # Healthcare
    "KLBF": "Healthcare", "MIKA": "Healthcare", "SILO": "Healthcare", "HEAL": "Healthcare",
    "SIDO": "Healthcare", "TSPC": "Healthcare", "PRDA": "Healthcare", "SAME": "Healthcare",
    "PEHA": "Healthcare", "IRRA": "Healthcare",

    # Infrastructure / Telco
    "TLKM": "Infrastructure / Telecommunications", "EXCL": "Infrastructure / Telecommunications",
    "ISAT": "Infrastructure / Telecommunications", "TOWR": "Infrastructure / Telecommunications",
    "TBIG": "Infrastructure / Telecommunications", "JSMR": "Infrastructure / Telecommunications",
    "BIRD": "Infrastructure / Telecommunications", "POWR": "Infrastructure / Telecommunications",
    "KEEN": "Infrastructure / Telecommunications", "PGEO": "Infrastructure / Telecommunications",
    "CENT": "Infrastructure / Telecommunications", "BALI": "Infrastructure / Telecommunications",
    "BUKK": "Infrastructure / Telecommunications", "CMNP": "Infrastructure / Telecommunications",
    "WEHA": "Infrastructure / Telecommunications",

    # Consumer Cyclicals
    "ACES": "Consumer Cyclical", "MAPI": "Consumer Cyclical", "ERAA": "Consumer Cyclical",
    "AMRT": "Consumer Cyclical", "MIDI": "Consumer Cyclical", "RALS": "Consumer Cyclical",
    "LPPF": "Consumer Cyclical", "MAPA": "Consumer Cyclical", "CSAP": "Consumer Cyclical",
    "MNCN": "Consumer Cyclical",

    # Technology
    "GOTO": "Technology", "BUKA": "Technology", "EMTK": "Technology", "WIRG": "Technology",
    "BELI": "Technology", "DCII": "Technology", "MTDL": "Technology", "DMMX": "Technology",
    "MCAS": "Technology", "DIVA": "Technology"
}

ACTIVE_UNIVERSE_FILE = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'active_stock_universe.json')
CACHE_FILE = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'stocks_cache.json')
KMEANS_DATASET_CSV = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'kmeans_dataset_yoy.csv')
RAW_CSV_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'financial_raw.csv')

def generate_kmeans_dataset_yoy(
    raw_csv_path: Optional[str] = None,
    output_csv_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Processes financial_raw.csv to calculate 5-year YoY growth metrics, ROA, ROE, and DER
    across 2020-2024 for all tickers, ensuring zero NaN or infinite values.
    """
    in_path = raw_csv_path or RAW_CSV_PATH
    out_path = output_csv_path or KMEANS_DATASET_CSV
    
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"Raw financial data not found at {in_path}")

    df_raw = pd.read_csv(in_path)
    tickers = df_raw["ticker"].unique()
    yoy_records = []

    for t in tickers:
        sub = df_raw[df_raw["ticker"] == t].sort_values("data_year")
        company = sub["company"].iloc[0] if "company" in sub.columns else t
        sector = SECTOR_MAP.get(t.upper(), "Non-Financial")

        revs = sub["revenue"].tolist()
        nis = sub["net_income"].tolist()
        assets = sub["total_assets"].tolist()
        equities = sub["total_equity"].tolist()

        def bounded_avg_growth(vals, clip_min=-80.0, clip_max=120.0):
            growths = []
            for i in range(1, len(vals)):
                prev = vals[i-1]
                curr = vals[i]
                if prev != 0 and pd.notnull(prev) and pd.notnull(curr):
                    g = (curr - prev) / abs(prev) * 100.0
                    growths.append(max(clip_min, min(clip_max, g)))
                else:
                    growths.append(5.0)
            return round(float(np.mean(growths)), 3) if growths else 5.0

        rev_g = bounded_avg_growth(revs, -50.0, 100.0)
        net_g = bounded_avg_growth(nis, -80.0, 120.0)
        ass_g = bounded_avg_growth(assets, -40.0, 80.0)
        eq_g = bounded_avg_growth(equities, -40.0, 80.0)

        # Efficiency & Leverage ratios
        roas = [max(-30.0, min(50.0, nis[i] / assets[i] * 100.0)) if assets[i] != 0 else 5.0 for i in range(len(revs))]
        roes = [max(-50.0, min(80.0, nis[i] / equities[i] * 100.0)) if equities[i] != 0 else 10.0 for i in range(len(revs))]
        ders = [max(0.05, min(10.0, (assets[i] - equities[i]) / equities[i])) if equities[i] > 0 else 1.0 for i in range(len(revs))]

        unit_str = str(sub["unit"].iloc[0]).lower() if "unit" in sub.columns else "idr"
        mult_to_b = 1.0
        if "billion" in unit_str:
            mult_to_b = 1.0
        elif "million" in unit_str:
            mult_to_b = 1e-3
        elif "idr" in unit_str:
            mult_to_b = 1e-9

        avg_rev_b = round(float(np.mean(revs)) * mult_to_b, 2)
        avg_ni_b = round(float(np.mean(nis)) * mult_to_b, 2)
        avg_assets_b = round(float(np.mean(assets)) * mult_to_b, 2)
        avg_equity_b = round(float(np.mean(equities)) * mult_to_b, 2)

        yoy_records.append({
            "ticker": t,
            "company": company,
            "name": company,
            "sector": sector,
            "avg_revenue_growth": rev_g,
            "avg_net_income_growth": net_g,
            "avg_asset_growth": ass_g,
            "avg_equity_growth": eq_g,
            "rev_growth": rev_g,
            "net_growth": net_g,
            "asset_growth": ass_g,
            "equity_growth": eq_g,
            "roa": round(float(np.mean(roas)), 2),
            "roe": round(float(np.mean(roes)), 2),
            "der": round(float(np.mean(ders)), 2),
            "avg_revenue_b": avg_rev_b,
            "avg_net_income_b": avg_ni_b,
            "avg_assets_b": avg_assets_b,
            "avg_equity_b": avg_equity_b
        })

    df_out = pd.DataFrame(yoy_records)
    df_out.to_csv(out_path, index=False)
    logger.info(f"Generated YoY features for {len(df_out)} stocks in {out_path}")
    return df_out

def get_active_universe() -> List[Dict[str, Any]]:
    """
    Returns the current active stock universe (100 non-financial companies by default).
    Persists expanded universe if custom stocks have been added.
    """
    if os.path.exists(ACTIVE_UNIVERSE_FILE):
        try:
            with open(ACTIVE_UNIVERSE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if data and isinstance(data, list):
                    for item in data:
                        t = item.get("ticker", "").upper()
                        s = item.get("sector")
                        if t and s:
                            SECTOR_MAP[t] = s
                        if "company" in item and "name" not in item:
                            item["name"] = item["company"]
                        elif "name" in item and "company" not in item:
                            item["company"] = item["name"]
                    return [dict(x) for x in data]
        except Exception as e:
            logger.warning(f"Failed to read active universe file: {e}")

    # Primary source: kmeans_dataset_yoy.csv or get_100_non_financial_data
    if os.path.exists(KMEANS_DATASET_CSV):
        try:
            df = pd.read_csv(KMEANS_DATASET_CSV)
            if not df.empty:
                if "company" in df.columns and "name" not in df.columns:
                    df["name"] = df["company"]
                elif "name" in df.columns and "company" not in df.columns:
                    df["company"] = df["name"]
                records = df.to_dict(orient="records")
                for r in records:
                    t = r.get("ticker", "").upper()
                    s = r.get("sector")
                    if t and s:
                        SECTOR_MAP[t] = s
                return records
        except Exception as e:
            logger.warning(f"Failed to read kmeans_dataset_yoy.csv: {e}")

    default_data = [dict(x) for x in get_100_non_financial_data()]
    for item in default_data:
        t = item.get("ticker", "").upper()
        s = item.get("sector")
        if t and s:
            SECTOR_MAP[t] = s
        if "company" in item and "name" not in item:
            item["name"] = item["company"]
        elif "name" in item and "company" not in item:
            item["company"] = item["name"]
    return default_data

def add_stocks_to_universe(new_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Appends eligible non-financial stock records to the active universe, avoiding duplicates.
    """
    current_universe = get_active_universe()
    existing_tickers = {r["ticker"].upper() for r in current_universe}
    
    added = []
    for rec in new_records:
        t = rec["ticker"].upper()
        if t not in existing_tickers:
            rec_copy = dict(rec)
            if "company" in rec_copy and "name" not in rec_copy:
                rec_copy["name"] = rec_copy["company"]
            elif "name" in rec_copy and "company" not in rec_copy:
                rec_copy["company"] = rec_copy["name"]
            current_universe.append(rec_copy)
            existing_tickers.add(t)
            if rec.get("sector"):
                SECTOR_MAP[t] = rec["sector"]
            added.append(t)
            
    if added:
        os.makedirs(os.path.dirname(os.path.abspath(ACTIVE_UNIVERSE_FILE)), exist_ok=True)
        with open(ACTIVE_UNIVERSE_FILE, "w", encoding="utf-8") as f:
            json.dump(current_universe, f, indent=2)
        logger.info(f"Expanded universe by {len(added)} stocks: {added}. Total count: {len(current_universe)}")

    return current_universe

def upsert_stocks_to_universe(new_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Updates existing stock records in-place or appends new non-financial stocks
    to the active universe, persisting to ACTIVE_UNIVERSE_FILE.
    """
    current_universe = get_active_universe()
    index_by_ticker = {r["ticker"].upper(): idx for idx, r in enumerate(current_universe)}

    changed = False
    for rec in new_records:
        t = rec["ticker"].upper()
        rec_copy = dict(rec)
        rec_copy["ticker"] = t
        if "company" in rec_copy and "name" not in rec_copy:
            rec_copy["name"] = rec_copy["company"]
        elif "name" in rec_copy and "company" not in rec_copy:
            rec_copy["company"] = rec_copy["name"]

        if rec_copy.get("sector"):
            SECTOR_MAP[t] = rec_copy["sector"]

        if t in index_by_ticker:
            current_universe[index_by_ticker[t]] = rec_copy
        else:
            index_by_ticker[t] = len(current_universe)
            current_universe.append(rec_copy)
        changed = True

    if changed:
        os.makedirs(os.path.dirname(os.path.abspath(ACTIVE_UNIVERSE_FILE)), exist_ok=True)
        with open(ACTIVE_UNIVERSE_FILE, "w", encoding="utf-8") as f:
            json.dump(current_universe, f, indent=2)
        logger.info(f"Upserted {len(new_records)} stocks into universe. Total count: {len(current_universe)}")

    return current_universe

def remove_stock_from_universe(ticker: str) -> List[Dict[str, Any]]:
    """
    Removes a specific stock ticker from the active universe.
    """
    current_universe = get_active_universe()
    t_target = ticker.strip().upper()
    filtered = [r for r in current_universe if r.get("ticker", "").upper() != t_target]
    
    os.makedirs(os.path.dirname(os.path.abspath(ACTIVE_UNIVERSE_FILE)), exist_ok=True)
    with open(ACTIVE_UNIVERSE_FILE, "w", encoding="utf-8") as f:
        json.dump(filtered, f, indent=2)
    logger.info(f"Removed stock {t_target} from active universe. New count: {len(filtered)}")
    return filtered

def reset_stock_universe() -> List[Dict[str, Any]]:
    """
    Resets the stock universe back to the 100 non-financial companies.
    """
    if os.path.exists(ACTIVE_UNIVERSE_FILE):
        try:
            os.remove(ACTIVE_UNIVERSE_FILE)
        except Exception as e:
            logger.warning(f"Could not remove active universe file: {e}")
            
    return get_active_universe()

def save_cache(data: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(CACHE_FILE)), exist_ok=True)
    with open(CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)

def load_cache() -> List[Dict[str, Any]]:
    return get_active_universe()

def fetch_live_stock_data(tickers: Optional[List[str]] = None) -> pd.DataFrame:
    data = load_cache()
    df = pd.DataFrame(data)
    if "company" in df.columns and "name" not in df.columns:
        df["name"] = df["company"]
    elif "name" in df.columns and "company" not in df.columns:
        df["company"] = df["name"]
    if tickers:
        clean_tickers = [t.replace(".JK", "").upper() for t in tickers]
        df = df[df["ticker"].str.upper().isin(clean_tickers)]
    
    # Clean for JSON safety (handle NaN/Inf in numeric columns)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    return df
