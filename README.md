# EmitenLab: Quantitative Equity Decision Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/tests-8%2F8%20passed-brightgreen.svg)]()

**EmitenLab** adalah platform *Decision Support System* (Sistem Pendukung Keputusan / SPK) dan analisis kuantitatif berbasis web yang mengintegrasikan **Unsupervised Machine Learning (K-Means Clustering & PCA)** dengan **Multi-Criteria Decision Making (TOPSIS)** untuk mengelompokkan, mengklasifikasikan ke dalam **3-Tier Investasi**, serta merangking **100 emiten saham non-keuangan di Bursa Efek Indonesia (BEI / IDX)** berdasarkan laporan keuangan tahunan teraudit periode **2020–2024**.

---

## 1. Latar Belakang & Batasan Metodologis

Dalam menyaring dan menganalisis performa fundamental emiten IDX, analis menghadapi dua tantangan utama:
1. **Behavioral Cohort Bias:** Karakteristik struktur modal dan laju pertumbuhan antar industri sangat bervariasi. Membandingkan seluruh saham secara langsung tanpa segmentasi kohort membuat perusahaan padat modal terlihat bias saat disandingkan dengan sektor beraset ringan.
2. **Subjective Ranking Dilemma:** Menentukan emiten terbaik di antara kriteria pertumbuhan yang saling beradu (*trade-off* antara pertumbuhan omzet, laba bersih, ekspansi aset, dan ekuitas) memerlukan kalkulasi multi-kriteria yang deterministik dan transparan.

**EmitenLab** menjembatani kedua pendekatan tersebut melalui dua tahap analitik:
- **Tahap 1 — Data Mining (K-Means & PCA):** Mengelompokkan emiten secara otomatis ke dalam kohort perilaku pertumbuhan dan memetakannya ke **3-Tier Klasifikasi Investasi** (*Tier 1: Recommended Buy / Top Performers*, *Tier 2: Stagnant Hold / Defensive*, *Tier 3: Underperforming / Avoid*) lengkap dengan proyeksi reduksi dimensi **PCA 2D & 3D**.
- **Tahap 2 — SPK (TOPSIS):** Menghitung skor kedekatan relatif ($V_i \in [0, 1]$), peringkat keseluruhan (*overall rank*), dan peringkat dalam tier (*within-tier rank*) dengan bobot kriteria yang dapat disimulasikan secara *real-time* di peramban.

> **Mengapa Hanya Sektor Non-Keuangan? (Batasan Resmi IDX-IC)**  
> Lembaga keuangan dan perbankan (Klasifikasi Resmi BEI: **IDX-IC Sektor Keuangan / `IDXFINANCE`** — bank, multifinance, asuransi, sekuritas) memiliki struktur neraca yang berbeda secara fundamental: dana pihak ketiga (DPK/tabungan) dicatat sebagai liabilitas dan kredit dicatat sebagai aset, dengan rasio *leverage* wajar mencapai 6x–10x ekuitas. Memasukkan sektor keuangan akan merusak standardisasi varians $Z$-Score pada K-Means dan mendistorsi Solusi Ideal Positif ($A^+$) pada TOPSIS. Modul `backend/data/sector_validator.py` secara otomatis memfilter dan menolak ticker sektor keuangan dengan penjelasan metodologis.

---

## 2. Cakupan Dataset (100 Emiten IDX × 8 Sektor Non-Keuangan)

Dataset inti (`data/financial_raw.csv` & `data/kmeans_dataset_yoy.csv`) mencakup **500 baris laporan keuangan tahunan teraudit (100 emiten × 5 tahun: 2020–2024)** yang tersebar pada 8 sektor non-keuangan IDX:

| Sektor Non-Keuangan | Jumlah Emiten | Contoh Ticker |
| :--- | :---: | :--- |
| **Consumer Non-Cyclical** | 15 | `ICBP`, `INDF`, `MYOR`, `UNVR`, `CPIN`, `CLEO` |
| **Energy** | 15 | `ADRO`, `PTBA`, `PGAS`, `MEDC`, `AKRA`, `RAJA` |
| **Basic Materials** | 15 | `ANTM`, `INCO`, `MDKA`, `TPIA`, `BRPT`, `INKP` |
| **Infrastructure / Telecommunications** | 15 | `TLKM`, `EXCL`, `ISAT`, `JSMR`, `TOWR`, `PGEO` |
| **Industrials** | 10 | `ASII`, `UNTR`, `HEXA`, `AUTO`, `SMSM` |
| **Healthcare** | 10 | `KLBF`, `MIKA`, `SILO`, `HEAL`, `SIDO` |
| **Consumer Cyclical** | 10 | `ACES`, `MAPI`, `ERAA`, `AMRT`, `MAPA` |
| **Technology** | 10 | `GOTO`, `BUKA`, `EMTK`, `DCII`, `MTDL` |
| **Total Universe Default** | **100** | — |

Setiap emiten juga dilengkapi rasio fundamental pendukung (**ROA**, **ROE**, **DER**) serta nilai rata-rata 5 tahun (*Revenue*, *Net Income*, *Total Assets*, *Total Equity* dalam miliar IDR).

---

## 3. Alur Metodologi & Formulasi Matematis

```
                [ Audited IDX Financials (2020–2024, 100 Emiten) ]
                                        │
                                        ▼
                [ Ekstraksi 4 Indikator Pertumbuhan Tahunan (YoY) ]
                      (Revenue, Net Income, Assets, Equity)
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 ▼                                             ▼
      [ K-Means Clustering ]                        [ TOPSIS Ranking ]
   • Standarisasi Z-Score                        • Normalisasi Vektor (r_ij)
   • Optimasi k (Elbow & Silhouette)             • Matriks Terbobot (v_ij)
   • Reduksi Dimensi PCA (2D & 3D)               • Solusi Ideal (A+ / A-)
   • Pemetaan Kohort → 3-Tier Classification     • Jarak Euclidean (D+ / D-)
                 │                               • Skor Preferensi (V_i) & Rank
                 └──────────────────────┬──────────────────────┘
                                        ▼
                      [ EmitenLab Quantitative Cockpit ]
                       • Live TOPSIS Weight Mixer & Presets
                       • PCA 2D Scatter & Dynamic k Switcher (k=2..6)
                       • Diagnostics (Elbow Inertia & Silhouette)
                       • Live TradingView Technical Chart (IDX:<TICKER>)
                       • Audit Matrix Modal & Raw Financials Viewer
```

### A. Ekstraksi Metrik Pertumbuhan Tahunan (`backend/data/ingestion.py`)
Berdasarkan data laporan keuangan teraudit per tahun (2020–2024):
$$\text{YoY Growth} = \frac{\text{Nilai}_t - \text{Nilai}_{t-1}}{|\text{Nilai}_{t-1}|} \times 100\%$$

Empat kriteria pertumbuhan utama (*benefit criteria*) beserta bobot bawaan pada `backend/spk/topsis.py`:
- **Revenue Growth ($C_1$, $w = 0.30$):** Laju rata-rata pertumbuhan pendapatan usaha.
- **Net Income Growth ($C_2$, $w = 0.35$):** Laju rata-rata pertumbuhan laba bersih.
- **Asset Growth ($C_3$, $w = 0.15$):** Laju ekspansi kapasitas dan total aset.
- **Equity Growth ($C_4$, $w = 0.20$):** Laju pertumbuhan ekuitas bersih pemegang saham.

### B. Data Mining: K-Means, PCA & 3-Tier Classification (`backend/mining/clustering.py`)
1. **Standardisasi Fitur ($Z$-Score):**
   $$z = \frac{x - \mu}{\sigma}$$
2. **Evaluasi Jumlah Klaster ($k = 2 \dots 8$):**
   - **Silhouette Analysis:** Puncak skor kohesi & separasi tercapai pada **$k = 3$** dengan **Silhouette Score $s = 0.3289$** (dibanding $k=2$: $0.3147$, $k=4$: $0.3174$).
   - **Elbow Method (Inertia/WCSS):** Penurunan inersia dari $253.93$ ($k=2$) menjadi **$203.91$** ($k=3$).
3. **Reduksi Dimensi PCA:**
   - **PCA 2D** ($PC_1 = 59.34\%$, $PC_2 = 19.74\%$) menangkap **79.08%** total varians.
   - **PCA 3D** menambahkan $PC_3 = 13.99\%$ sehingga total varians mencapai **93.07%**.
4. **Profil Klaster & Klasifikasi 3-Tier ($k=3$):**
   - **Tier 1 — *Aggressive High-Growth Expansion* (27 emiten):** Rata-rata pertumbuhan omzet $+15.93\%$, laba bersih $+15.88\%$, aset $+14.77\%$, ekuitas $+13.94\%$ (ROA $8.9\%$, ROE $16.51\%$). Rekomendasi: *Recommended Buy / Strong Buy*.
   - **Tier 2 — *Steady Compounder & Value Creator* (61 emiten):** Rata-rata pertumbuhan omzet $+5.03\%$, laba bersih $+7.23\%$, aset $+5.47\%$, ekuitas $+6.50\%$ (ROA $7.43\%$, ROE $14.04\%$). Rekomendasi: *Stagnant Hold*.
   - **Tier 3 — *Underperforming / Distressed* (12 emiten):** Rata-rata pertumbuhan omzet $-1.51\%$, laba bersih $-14.82\%$, aset $-1.71\%$, ekuitas $-3.47\%$ (ROA $0.61\%$, ROE $6.65\%$, DER $1.98\text{x}$). Rekomendasi: *Underperforming / Avoid*.

### C. Sistem Pendukung Keputusan: TOPSIS (`backend/spk/topsis.py`)
1. **Normalisasi Vektor ($R$):** $r_{ij} = \frac{x_{ij}}{\sqrt{\sum_{k=1}^m x_{kj}^2}}$
2. **Matriks Normalisasi Terbobot ($V$):** $v_{ij} = w_j \cdot r_{ij}$, dengan $\sum w_j = 1.0$
3. **Solusi Ideal Positif ($A^+$) & Negatif ($A^-$):** $A^+ = \{ \max_i(v_{ij}) \}$, $A^- = \{ \min_i(v_{ij}) \}$ (untuk kriteria *benefit*)
4. **Jarak Euclidean:** $D_i^+ = \sqrt{\sum_{j=1}^n (v_{ij} - v_j^+)^2}$, $D_i^- = \sqrt{\sum_{j=1}^n (v_{ij} - v_j^-)^2}$
5. **Skor Kedekatan Relatif ($V_i$):** $V_i = \frac{D_i^-}{D_i^+ + D_i^-}, \quad V_i \in [0, 1]$

---

## 4. Struktur Direktori Proyek

```
EmitenLab/
├── backend/
│   ├── main.py                  # Entrypoint server FastAPI & static UI mounting
│   ├── api/
│   │   └── routes.py            # Endpoint REST (Stocks, Validate, Scrape, Upload, Cluster, TOPSIS)
│   ├── data/
│   │   ├── download.py          # Downloader laporan keuangan IDX via Playwright headless browser
│   │   ├── idx_scraper.py       # Scraper API IDX + fallback yfinance & local caching
│   │   ├── extract.py           # Ekstraktor openpyxl sheet [1000000], [1210000], [1321000]
│   │   ├── idx_parser.py        # Parser workbook .xlsx/.zip & agregasi metrik fundamental
│   │   ├── ingestion.py         # Universe manager, perhitungan YoY/ROA/ROE/DER & persistence
│   │   └── sector_validator.py  # Validator sektor IDX-IC (filter blacklist IDXFINANCE)
│   ├── mining/
│   │   └── clustering.py        # K-Means, Elbow, Silhouette, PCA 2D/3D, & 3-Tier mapping
│   └── spk/
│       └── topsis.py            # Kalkulator TOPSIS, 3-Tier & within-tier ranking
├── frontend/
│   └── static/
│       ├── index.html           # Single-page quantitative cockpit (4 tabs, TradingView, Light/Dark)
│       └── emitenlab-logo.png   # Aset logo resmi EmitenLab
├── data/
│   ├── financial_raw.csv        # 500 baris data laporan keuangan teraudit (100 emiten × 5 tahun)
│   ├── financial_raw.xlsx       # Workbook data mentah teraudit
│   ├── kmeans_dataset_yoy.csv   # Dataset agregat YoY growth & rasio (ROA, ROE, DER)
│   ├── data_quality_report.csv  # Laporan audit integritas data (CRISP-DM Tahap 3)
│   ├── parsed_idx_metrics.json  # Cache metrik hasil parsing workbook
│   ├── stocks_cache.json        # Cache data universe saham
│   └── raw_reports/             # Direktori file .xlsx laporan tahunan IDX per ticker
├── docs/                        # Dokumen laporan CRISP-DM (.pdf) & panduan presentasi
├── tests/
│   └── test_engine.py           # Integration & unit test suite (8/8 passed)
├── LOGBOOK.md                   # Logbook perkembangan berkala dan solusi teknis
├── requirements.txt             # Dependensi Python
└── pytest.ini                   # Konfigurasi pengujian pytest
```

---

## 5. Endpoint REST API (`backend/api/routes.py`)

| Method | Endpoint | Deskripsi |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Status kesehatan layanan (`EmitenLab Engine`) |
| `GET` | `/api/stocks` / `/api/data` | Mengambil data fundamental seluruh emiten di universe aktif |
| `GET` | `/api/stocks/raw?ticker=...` | Riwayat item laporan keuangan tahunan teraudit (2020–2024) |
| `GET` | `/api/stocks/validate?query=...` | Pre-flight validasi ticker (non-keuangan diterima vs `IDXFINANCE` ditolak) |
| `POST` | `/api/data/scrape` | Menambah & men-scrape ticker baru ke universe (otomatis menolak sektor keuangan) |
| `POST` | `/api/data/upload` | Unggah file `.xlsx` / `.xls` / `.zip` laporan keuangan untuk di-parse |
| `POST` | `/api/data/reset-universe` | Mengembalikan universe ke dataset default non-keuangan |
| `DELETE` | `/api/stocks/{ticker}` | Menghapus emiten tertentu dari universe evaluasi (tersedia juga `POST /api/stocks/delete`) |
| `GET` / `POST` | `/api/cluster` / `/api/mining/cluster` | Menjalankan K-Means clustering (`k=2..8`), PCA 2D/3D, & 3-Tier summary |
| `GET` | `/api/mining/elbow` | Menghitung kurva Elbow Inertia & Silhouette score (`k=2..8`) |
| `GET` / `POST` | `/api/spk/topsis` / `/api/spk/rank` | Menghitung peringkat TOPSIS, skor $V_i$, $D^+/D^-$, dan *within-tier rank* |
| `GET` | `/api/spk/criteria` | Mengambil definisi & bobot default kriteria TOPSIS |

---

## 6. Cara Menjalankan Aplikasi

### Prasyarat
- Python 3.10 atau lebih baru
- Virtual environment disarankan (`.venv`)

### 1. Instalasi Dependensi
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Jalankan Pengujian Otomatis
```bash
pytest tests/test_engine.py -v
```

### 3. Jalankan Server Web
```bash
uvicorn backend.main:app --reload --port 8000
```
Buka peramban (browser) dan akses **`http://localhost:8000`**.

---

## 7. Fitur Utama Cockpit Web (`frontend/static/index.html`)

- **4 Tab Analitik Terintegrasi:**
  1. **PCA Scatter (`1`):** Peta persebaran klaster 2D interaktif dengan *focus ring*, persentase varians terjelaskan, dan *dynamic $k$ switcher* ($k = 2 \dots 6$).
  2. **Weights (`2`):** Slider bobot kriteria TOPSIS secara langsung (*real-time* di memori peramban) lengkap dengan 4 *Strategy Presets* (*Balanced LQ45*, *Aggressive Growth*, *Defensive Quality*, *Asset Expansion*).
  3. **Diagnostics (`3`):** Grafik batang interaktif *Elbow Method (Inertia)* dan *Silhouette Analysis* untuk validasi $k$ optimal.
  4. **Chart (`4`):** Integrasi widget **TradingView** real-time (`IDX:<TICKER>`) lengkap dengan indikator SMA, RSI, dan Volume (zona waktu Asia/Jakarta).
- **Tabel Ranking & Filter Sektor:** Filter berdasarkan 8 sektor non-keuangan maupun pencarian ticker/nama (`/` atau `s`), lengkap dengan badge *Tier & Within-Tier Rank*.
- **Panel Detail Emiten:** Menampilkan skor TOPSIS ($V_i$), jarak ideal ($D^+, D^-$), 4 metrik pertumbuhan YoY dibandingkan rata-rata universe, serta rasio **ROA, ROE, DER**, dan rata-rata laba bersih 5 tahun.
- **Audit Matrix Modal (`m`):** Transparansi langkah matematis TOPSIS ($w$, $r_{ij}$, $v_{ij}$, $A^+$, $A^-$, $D^+$, $D^-$) untuk Top 10 emiten.
- **Audited Annual History Viewer:** Klik *Audited Annual History (2020–2024)* pada detail emiten untuk melihat angka mentah per tahun dan nama file sumber `.xlsx` BEI.
- **Ekspor & Manajemen Universe:** Ekspor peringkat ke **CSV** atau **JSON** (`e`), hapus emiten individual dari universe (`✕`), serta dukungan **Light / Dark Mode** (`d`).
