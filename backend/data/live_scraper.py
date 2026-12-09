"""
Live Web Scraper & Extraction Orchestrator for EmitenLab.
Bridges IDX Playwright downloader (download.py), Excel XBRL extractor (extract.py),
sector eligibility validator (sector_validator.py), and universe state (ingestion.py)
with real-time job progress tracking for the Web UI.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from playwright.async_api import Browser, async_playwright

from backend.data.download import Job, ResultRow, ensure_dir, process_stock
from backend.data.extract import extract_stock_series
from backend.data.ingestion import SECTOR_MAP, upsert_stocks_to_universe
from backend.data.sector_validator import (
    KNOWN_NON_FINANCIAL_CATALOG,
    evaluate_ticker_eligibility,
)

logger = logging.getLogger("emitenlab.live_scraper")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TEMP_DIR = DATA_DIR / "temp_downloads"
RAW_CSV_PATH = DATA_DIR / "financial_raw.csv"
RAW_CSV_COLUMNS = [
    "ticker",
    "company",
    "data_year",
    "report_year",
    "revenue",
    "net_income",
    "total_assets",
    "total_equity",
    "unit",
    "source_file",
]

# In-memory job tracker for live Web UI polling
SCRAPE_JOBS: Dict[str, Dict[str, Any]] = {}
MAX_JOB_HISTORY = 30


def _now_ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _append_log(job: Dict[str, Any], message: str) -> None:
    line = f"[{_now_ts()}] {message}"
    job["logs"].append(line)
    if len(job["logs"]) > 200:
        job["logs"] = job["logs"][-200:]


def _prune_old_jobs() -> None:
    if len(SCRAPE_JOBS) <= MAX_JOB_HISTORY:
        return
    ordered = sorted(SCRAPE_JOBS.items(), key=lambda kv: kv[1].get("created_at", ""))
    for old_id, _ in ordered[: len(SCRAPE_JOBS) - MAX_JOB_HISTORY]:
        SCRAPE_JOBS.pop(old_id, None)


def compute_yoy_from_series(
    ticker: str,
    series_rows: List[Dict[str, Any]],
    sector_hint: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Aggregates extracted multi-year raw financial statement rows into
    YoY growth percentages and scale metrics matching ingestion.py.
    """
    if not series_rows:
        return None

    df = pd.DataFrame(series_rows).sort_values("data_year")
    t = ticker.strip().upper()
    company = (
        str(df["company"].dropna().iloc[-1]).strip()
        if "company" in df.columns and not df["company"].dropna().empty
        else f"PT {t} Tbk"
    )
    known_info = KNOWN_NON_FINANCIAL_CATALOG.get(t, {})
    sector = (
        sector_hint
        or SECTOR_MAP.get(t)
        or known_info.get("sector")
        or "Non-Financial / IDX Listed"
    )

    revs = pd.to_numeric(df["revenue"], errors="coerce").fillna(0.0).tolist()
    nis = pd.to_numeric(df["net_income"], errors="coerce").fillna(0.0).tolist()
    assets = pd.to_numeric(df["total_assets"], errors="coerce").fillna(0.0).tolist()
    equities = pd.to_numeric(df["total_equity"], errors="coerce").fillna(0.0).tolist()

    def bounded_avg_growth(vals: List[float], clip_min: float = -80.0, clip_max: float = 120.0) -> float:
        growths: List[float] = []
        for i in range(1, len(vals)):
            prev = vals[i - 1]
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

    roas = [
        max(-30.0, min(50.0, nis[i] / assets[i] * 100.0)) if assets[i] != 0 else 5.0
        for i in range(len(revs))
    ]
    roes = [
        max(-50.0, min(80.0, nis[i] / equities[i] * 100.0)) if equities[i] != 0 else 10.0
        for i in range(len(revs))
    ]
    ders = [
        max(0.05, min(10.0, (assets[i] - equities[i]) / equities[i])) if equities[i] > 0 else 1.0
        for i in range(len(revs))
    ]

    unit_str = str(df["unit"].iloc[0]).lower() if "unit" in df.columns and not df["unit"].empty else "idr"
    mult_to_b = 1.0
    if "billion" in unit_str:
        mult_to_b = 1.0
    elif "million" in unit_str:
        mult_to_b = 1e-3
    elif "thousand" in unit_str:
        mult_to_b = 1e-6
    elif "idr" in unit_str:
        mult_to_b = 1e-9

    avg_rev_b = round(float(np.mean(revs)) * mult_to_b, 2)
    avg_ni_b = round(float(np.mean(nis)) * mult_to_b, 2)
    avg_assets_b = round(float(np.mean(assets)) * mult_to_b, 2)
    avg_equity_b = round(float(np.mean(equities)) * mult_to_b, 2)

    return {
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
        "avg_equity_b": avg_equity_b,
    }


def upsert_raw_financial_rows(
    series_rows: List[Dict[str, Any]],
    raw_csv_path: Path = RAW_CSV_PATH,
) -> int:
    """
    Upserts extracted multi-year financial statement rows into data/financial_raw.csv
    keyed by (ticker, data_year) so Audited Annual History and raw parsers immediately
    reflect newly scraped issuers without duplicate rows.
    """
    if not series_rows:
        return 0

    incoming_df = pd.DataFrame(series_rows)
    for col in RAW_CSV_COLUMNS:
        if col not in incoming_df.columns:
            incoming_df[col] = None
    incoming_df = incoming_df[RAW_CSV_COLUMNS].copy()
    incoming_df["ticker"] = incoming_df["ticker"].astype(str).str.strip().str.upper()
    incoming_df["data_year"] = pd.to_numeric(incoming_df["data_year"], errors="coerce")
    incoming_df = incoming_df.dropna(subset=["ticker", "data_year"]).copy()
    incoming_df["data_year"] = incoming_df["data_year"].astype(int)

    if raw_csv_path.exists():
        existing_df = pd.read_csv(raw_csv_path)
        for col in RAW_CSV_COLUMNS:
            if col not in existing_df.columns:
                existing_df[col] = None
        existing_df = existing_df[RAW_CSV_COLUMNS].copy()
        existing_df["ticker"] = existing_df["ticker"].astype(str).str.strip().str.upper()
        existing_df["data_year"] = pd.to_numeric(existing_df["data_year"], errors="coerce").astype("Int64")

        incoming_keys = set(zip(incoming_df["ticker"], incoming_df["data_year"]))
        keep_mask = [
            (t, int(y)) not in incoming_keys if pd.notnull(y) else True
            for t, y in zip(existing_df["ticker"], existing_df["data_year"])
        ]
        combined_df = pd.concat([existing_df.loc[keep_mask], incoming_df], ignore_index=True)
    else:
        raw_csv_path.parent.mkdir(parents=True, exist_ok=True)
        combined_df = incoming_df

    combined_df = combined_df.sort_values(["ticker", "data_year"]).reset_index(drop=True)
    combined_df.to_csv(raw_csv_path, index=False)
    return len(incoming_df)


def create_scrape_job(
    raw_tickers: List[str],
    start_year: int,
    end_year: int,
    use_playwright: bool = True,
    allow_fallback: bool = True,
) -> Dict[str, Any]:
    """
    Validates requested tickers against IDX-IC financial exclusions and registers a scrape job.
    """
    _prune_old_jobs()
    job_id = f"scrape_{uuid.uuid4().hex[:10]}"

    accepted_tickers: List[str] = []
    accepted_info: Dict[str, Dict[str, Any]] = {}
    rejected_list: List[Dict[str, Any]] = []

    seen = set()
    for raw_t in raw_tickers:
        t = raw_t.strip().upper()
        if not t or t in seen:
            continue
        seen.add(t)
        eligible, info = evaluate_ticker_eligibility(t)
        if not eligible:
            rejected_list.append(
                {
                    "ticker": t,
                    "name": info.get("name", t),
                    "sector": info.get("sector", "Financials"),
                    "idx_classification": "IDX-IC Sektor Keuangan (IDXFINANCE)",
                    "status": "REJECTED",
                    "action": "SKIPPED",
                    "reason": info.get("reason", "Financial sector stock skipped."),
                }
            )
        else:
            accepted_tickers.append(t)
            accepted_info[t] = info

    job: Dict[str, Any] = {
        "job_id": job_id,
        "status": "running" if accepted_tickers else "completed",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "finished_at": None if accepted_tickers else datetime.now().isoformat(timespec="seconds"),
        "start_year": start_year,
        "end_year": end_year,
        "use_playwright": use_playwright,
        "allow_fallback": allow_fallback,
        "requested_count": len(accepted_tickers) + len(rejected_list),
        "accepted_tickers": accepted_tickers,
        "accepted_info": accepted_info,
        "rejected": rejected_list,
        "skipped": rejected_list,
        "accepted": [],
        "failed": [],
        "progress_pct": 5 if accepted_tickers else 100,
        "current_ticker": accepted_tickers[0] if accepted_tickers else None,
        "logs": [],
        "universe_count": None,
        "message": (
            f"Memulai scraping {len(accepted_tickers)} emiten non-finansial..."
            if accepted_tickers
            else f"Semua {len(rejected_list)} emiten termasuk sektor keuangan (dilewati)."
        ),
    }

    for rej in rejected_list:
        _append_log(job, f"[{rej['ticker']}] SKIPPED (IDXFINANCE) — {rej['sector']}")

    SCRAPE_JOBS[job_id] = job
    return job


def _has_msedge_installed() -> bool:
    if sys.platform == "win32":
        return True
    if shutil.which("microsoft-edge") or shutil.which("microsoft-edge-stable"):
        return True
    return Path("/opt/microsoft/msedge/msedge").exists()


async def _launch_playwright_browser(
    playwright_instance: Any,
    headless: bool = True,
) -> Tuple[Browser, str]:
    """
    Launches Playwright using Microsoft Edge (msedge) or Chromium with robust
    cross-platform fallbacks (Windows / Linux / macOS).
    """
    launch_kwargs: Dict[str, Any] = {
        "headless": headless,
        "ignore_default_args": ["--enable-automation"],
        "args": ["--disable-blink-features=AutomationControlled"],
    }
    if sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0:
        launch_kwargs["args"].append("--no-sandbox")

    attempts: List[Tuple[str, Dict[str, Any]]] = []
    if _has_msedge_installed():
        attempts.append(("Microsoft Edge (msedge)", {"channel": "msedge", **launch_kwargs}))

    # Prefer full Chromium (channel="chromium", new headless mode) over legacy headless_shell
    # so Cloudflare on IDX.co.id does not flag HeadlessChrome with HTTP 403.
    attempts.append(("Playwright Chromium (full)", {"channel": "chromium", **launch_kwargs}))
    attempts.append(("Playwright Chromium (shell)", dict(launch_kwargs)))

    # Secondary fallback: system Chrome / Chromium / Edge binaries if bundled Chromium isn't installed
    if not _has_msedge_installed():
        attempts.append(("Microsoft Edge (msedge)", {"channel": "msedge", **launch_kwargs}))
    attempts.append(("Google Chrome (chrome)", {"channel": "chrome", **launch_kwargs}))

    for exe_name, label in (
        ("microsoft-edge-stable", "System Microsoft Edge"),
        ("microsoft-edge", "System Microsoft Edge"),
        ("chromium", "System Chromium"),
        ("chromium-browser", "System Chromium"),
        ("google-chrome-stable", "System Google Chrome"),
        ("google-chrome", "System Google Chrome"),
    ):
        exe_path = shutil.which(exe_name)
        if exe_path:
            attempts.append((label, {"executable_path": exe_path, **launch_kwargs}))

    errors: List[str] = []
    for label, kwargs in attempts:
        try:
            browser = await playwright_instance.chromium.launch(**kwargs)
            return browser, label
        except Exception as exc:
            err_detail = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            errors.append(f"{label}: {err_detail}")

    raise RuntimeError(" | ".join(errors) or "No Chromium/Edge browser could be launched.")


async def _execute_live_scrape_job(job_id: str, headless: bool = True) -> None:
    """
    Core async implementation: runs Playwright IDX download + Excel extraction + YoY calculation
    for all accepted tickers in the registered job.
    """
    job = SCRAPE_JOBS.get(job_id)
    if not job:
        return

    accepted_tickers: List[str] = job["accepted_tickers"]
    if not accepted_tickers:
        return

    start_year: int = job["start_year"]
    end_year: int = job["end_year"]
    years = list(range(start_year, end_year + 1))
    use_playwright: bool = job["use_playwright"]
    allow_fallback: bool = job["allow_fallback"]
    accepted_info: Dict[str, Dict[str, Any]] = job["accepted_info"]

    ensure_dir(RAW_DIR)
    ensure_dir(TEMP_DIR)

    new_records: List[Dict[str, Any]] = []
    all_extracted_rows: List[Dict[str, Any]] = []
    browser: Optional[Browser] = None
    playwright_ctx = None

    try:
        if use_playwright:
            _append_log(job, f"Meluncurkan Playwright headless browser untuk {len(accepted_tickers)} emiten ({start_year}-{end_year})...")
            try:
                playwright_ctx = await async_playwright().start()
                browser, browser_label = await _launch_playwright_browser(playwright_ctx, headless=headless)
                _append_log(job, f"Browser Playwright siap ({browser_label}). Mengakses endpoint resmi IDX.co.id...")
            except Exception as exc:
                err_msg = str(exc).strip() or repr(exc)
                _append_log(job, f"Peringatan: Playwright browser gagal diluncurkan ({type(exc).__name__}: {err_msg}).")
                logger.warning("Playwright launch failed for job %s: %r", job_id, exc)
                browser = None

        total = len(accepted_tickers)
        semaphore = asyncio.Semaphore(1)

        for idx, ticker in enumerate(accepted_tickers):
            job["current_ticker"] = ticker
            base_pct = int(10 + (idx / max(1, total)) * 80)
            job["progress_pct"] = base_pct

            downloaded_files: List[str] = []
            extracted_rows: List[Dict[str, Any]] = []
            record: Optional[Dict[str, Any]] = None
            source_label = "IDX Playwright (.xlsx)"

            # Step A: Playwright Download from IDX
            if use_playwright and browser is not None:
                _append_log(job, f"[{ticker}] Mengunduh laporan tahunan IDX ({start_year}-{end_year})...")
                try:
                    dl_rows: List[ResultRow] = await process_stock(
                        browser=browser,
                        job=Job(ticker=ticker, years=tuple(years)),
                        workers_lock=semaphore,
                        temp_root=TEMP_DIR,
                        delay=0.6,
                        headless=headless,
                    )
                    for r in dl_rows:
                        if r.status in ("OK", "SKIPPED") and r.filename:
                            downloaded_files.append(r.filename)
                        _append_log(job, f"[{ticker}] {r.year} -> {r.status} ({r.filename or r.message})")
                except Exception as exc:
                    _append_log(job, f"[{ticker}] Error download Playwright: {exc}")

            # Step B: Parse downloaded Excel workbooks using extract.py
            ticker_raw_dir = RAW_DIR / ticker
            if ticker_raw_dir.exists():
                try:
                    extracted_rows = extract_stock_series(ticker_raw_dir, years)
                    if extracted_rows:
                        all_extracted_rows.extend(extracted_rows)
                        info_hint = accepted_info.get(ticker, {})
                        record = compute_yoy_from_series(
                            ticker=ticker,
                            series_rows=extracted_rows,
                            sector_hint=info_hint.get("sector"),
                        )
                        _append_log(
                            job,
                            f"[{ticker}] Ekstraksi XBRL/Excel berhasil ({len(extracted_rows)} periode): "
                            f"Rev YoY {record['rev_growth']}%, NI YoY {record['net_growth']}%, ROE {record['roe']}%",
                        )
                except Exception as exc:
                    _append_log(job, f"[{ticker}] Error ekstraksi Excel: {exc}")

            # Step C: Fallback if IDX did not return extractable Excel files
            if record is None and allow_fallback:
                info = accepted_info.get(ticker, {})
                metrics = info.get("metrics", {})
                if metrics:
                    source_label = "Catalog / Statistical Fallback"
                    record = {
                        "ticker": ticker,
                        "name": info.get("name", f"PT {ticker} Tbk"),
                        "company": info.get("name", f"PT {ticker} Tbk"),
                        "sector": info.get("sector", "Non-Financial / Diversified"),
                        "rev_growth": metrics.get("rev_growth", 10.0),
                        "net_growth": metrics.get("net_growth", 12.0),
                        "asset_growth": metrics.get("asset_growth", 8.0),
                        "equity_growth": metrics.get("equity_growth", 10.0),
                        "avg_revenue_b": metrics.get("avg_revenue_b", 20000.0),
                        "avg_net_income_b": metrics.get("avg_net_income_b", 2500.0),
                        "avg_assets_b": metrics.get("avg_assets_b", 35000.0),
                        "avg_equity_b": metrics.get("avg_equity_b", 18000.0),
                    }
                    _append_log(
                        job,
                        f"[{ticker}] Menggunakan profil fallback ({'Quick Mode' if not use_playwright else 'IDX file tidak lengkap'}).",
                    )

            if record is not None:
                new_records.append(record)
                job["accepted"].append(
                    {
                        "ticker": ticker,
                        "name": record["name"],
                        "sector": record["sector"],
                        "status": "ACCEPTED",
                        "action": "ADDED",
                        "source": source_label,
                        "files_count": len(downloaded_files),
                        "periods_extracted": len(extracted_rows),
                        "rev_growth": record["rev_growth"],
                        "net_growth": record["net_growth"],
                    }
                )
            else:
                fail_msg = "Tidak ada laporan tahunan .xlsx yang berhasil diunduh/diekstrak dari IDX."
                job["failed"].append(
                    {
                        "ticker": ticker,
                        "status": "FAILED",
                        "reason": fail_msg,
                    }
                )
                _append_log(job, f"[{ticker}] GAGAL — {fail_msg}")

        # Persist raw extracted multi-year records to data/financial_raw.csv
        if all_extracted_rows:
            saved_raw_count = upsert_raw_financial_rows(all_extracted_rows)
            _append_log(job, f"Data mentah tahunan ({saved_raw_count} baris baru) disimpan ke financial_raw.csv.")

        # Persist to active universe JSON
        if new_records:
            updated_universe = upsert_stocks_to_universe(new_records)
            job["universe_count"] = len(updated_universe)
        else:
            from backend.data.ingestion import get_active_universe

            job["universe_count"] = len(get_active_universe())

        job["progress_pct"] = 100
        job["current_ticker"] = None
        job["status"] = "completed"
        job["finished_at"] = datetime.now().isoformat(timespec="seconds")
        job["message"] = (
            f"Live scraping selesai: {len(job['accepted'])} emiten ditambahkan/diperbarui, "
            f"{len(job['rejected'])} sektor keuangan dilewati, {len(job['failed'])} gagal. "
            f"Total universe aktif: {job['universe_count']} emiten."
        )
        _append_log(job, job["message"])

    except Exception as exc:
        logger.exception("Live scrape job %s crashed", job_id)
        job["status"] = "failed"
        job["current_ticker"] = None
        job["finished_at"] = datetime.now().isoformat(timespec="seconds")
        job["message"] = f"Live scraping gagal: {exc}"
        _append_log(job, f"ERROR FATAL: {exc}")
    finally:
        if browser is not None:
            try:
                await browser.close()
            except Exception:
                pass
        if playwright_ctx is not None:
            try:
                await playwright_ctx.stop()
            except Exception:
                pass


def _run_job_in_isolated_loop(job_id: str, headless: bool) -> None:
    """
    Runs the async Playwright scrape job inside its own event loop on a worker thread.
    On Windows, explicitly uses ProactorEventLoop so Playwright subprocess spawning works
    even when FastAPI/Uvicorn runs under SelectorEventLoop (e.g. with --reload).
    """
    if sys.platform == "win32":
        loop = asyncio.ProactorEventLoop()
    else:
        loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(_execute_live_scrape_job(job_id, headless=headless))
    finally:
        try:
            loop.close()
        except Exception:
            pass


async def run_live_scrape_job(job_id: str, headless: bool = True) -> None:
    """
    Background async task: dispatches Playwright IDX download + Excel extraction
    into an isolated worker thread with a subprocess-capable event loop.
    """
    await asyncio.to_thread(_run_job_in_isolated_loop, job_id, headless)

