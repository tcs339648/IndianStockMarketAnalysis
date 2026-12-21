import io
import sqlite3
import time
import numpy as np
import pandas as pd
import requests
import yfinance as yf

DB_PATH = "stocks.db"
UNIVERSE_CSV = "universe.csv"
MIN_MCAP_CR = 5000.0  # Strict filter: Only store stocks with Market Cap >= 5,000 Cr (Large-Cap & Mid-Cap)

NIFTY500_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
NIFTY_MIDSMALL400_URL = "https://www.niftyindices.com/IndexConstituent/ind_niftymidsmallcap400list.csv"

SECTOR_REGULATOR_MAP = {
    "bank": "RBI",
    "financial": "RBI / SEBI",
    "insurance": "IRDAI",
    "telecom": "TRAI",
    "pharma": "CDSCO / USFDA",
    "healthcare": "CDSCO / State Health",
    "defense": "MoD (Ministry of Defence)",
    "aerospace": "MoD / DGCA",
    "aviation": "DGCA",
    "power": "CERC / SERC",
    "utilities": "CERC / SERC",
    "energy": "PNGRB / MoPNG",
    "oil": "PNGRB / MoPNG",
    "real estate": "RERA",
    "it": "SEBI / US-EU Macro",
    "technology": "SEBI / US-EU Macro",
}

HYPE_KEYWORDS = [
    "bollywood", "film star", "celebrity", "glamour", "bouncer",
    "crypto", "metaverse", "web3", "nft",
]


def infer_regulator(sector: str, industry: str) -> str:
    combined = f"{sector} {industry}".lower()
    for kw, reg in SECTOR_REGULATOR_MAP.items():
        if kw in combined:
            return reg
    return "SEBI"


def classify_cap(mcap_cr: float) -> str:
    if np.isnan(mcap_cr):
        return "Unknown"
    if mcap_cr >= 20000:
        return "Large-Cap"
    if mcap_cr >= 5000:
        return "Mid-Cap"
    return "Small-Cap"


def compute_dynamic_fair_pe(
    sector: str,
    industry: str,
    pat_growth: float,
    sales_growth: float,
    roce: float,
    roe: float,
    de: float,
    ocf_to_pat: float,
    fii_dii_pct: float,
) -> float:
    """
    Computes a stock-specific Dynamic Fair P/E based on:
      1. Sector structural baseline multiple
      2. Sustainable earnings & revenue growth (PEG-anchored)
      3. Capital efficiency premium (ROCE / ROE)
      4. Balance-sheet, cash-conversion & institutional quality adjustments
    """
    s_text = f"{sector} {industry}".lower()

    # 1. Sector structural baseline P/E
    if any(k in s_text for k in ["fmcg", "consumer defensive", "consumer cyclical", "retail", "jewel", "beverage", "paint"]):
        base_pe = 28.0
    elif any(k in s_text for k in ["healthcare", "hospital", "pharma", "diagnostic"]):
        base_pe = 25.0
    elif any(k in s_text for k in ["it", "software", "technology", "internet", "fintech"]):
        base_pe = 22.0
    elif any(k in s_text for k in ["capital goods", "defense", "aerospace", "industrial", "auto", "chemical"]):
        base_pe = 20.0
    elif any(k in s_text for k in ["bank", "financial", "nbfc", "insurance"]):
        base_pe = 16.0
    elif any(k in s_text for k in ["power", "utilities", "oil", "gas", "energy", "metal", "mining", "coal"]):
        base_pe = 13.0
    else:
        base_pe = 18.0

    # 2. Growth-driven multiple component (blends PAT & Sales growth to avoid one-quarter spikes)
    g_candidates = [g for g in [pat_growth, sales_growth] if pd.notna(g)]
    if g_candidates:
        blended_growth = float(np.mean(g_candidates))
    else:
        blended_growth = 12.0
    # Cap sustainable growth assumption at 32% so temporary hyper-spikes don't create bubble targets
    sustainable_growth = min(32.0, max(5.0, blended_growth))
    growth_pe = sustainable_growth * 1.25

    dynamic_pe = 0.45 * base_pe + 0.55 * growth_pe

    # 3. Capital Efficiency Premium (ROCE / ROE)
    eff = roce if pd.notna(roce) else (roe if pd.notna(roe) else 14.0)
    if eff >= 25.0:
        dynamic_pe *= 1.22
    elif eff >= 18.0:
        dynamic_pe *= 1.12
    elif eff < 10.0:
        dynamic_pe *= 0.80

    # 4. Balance Sheet, Cash Conversion & Institutional Backing Adjustments
    if pd.notna(de):
        if de <= 0.25:
            dynamic_pe *= 1.05
        elif de > 1.2:
            dynamic_pe *= 0.85

    if pd.notna(ocf_to_pat):
        if ocf_to_pat >= 0.95:
            dynamic_pe *= 1.05
        elif ocf_to_pat < 0.60:
            dynamic_pe *= 0.82

    if pd.notna(fii_dii_pct) and fii_dii_pct >= 20.0:
        dynamic_pe *= 1.05

    # Sensible guardrails: 10x floor for cyclicals, 55x ceiling for high-ROCE compounders
    return round(float(min(55.0, max(10.0, dynamic_pe))), 1)


def fetch_nse_asm_symbols() -> set:
    """Attempts to fetch live NSE ASM surveillance list; falls back gracefully if blocked."""
    asm_syms = set()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json,text/csv,*/*",
    }
    urls = [
        "https://www.nseindia.com/api/report-asm?index=equities",
        "https://nsearchives.nseindia.com/content/equities/ASM.csv",
    ]
    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=6)
            if resp.status_code == 200 and len(resp.text) > 100:
                for line in resp.text.splitlines():
                    parts = [p.strip().strip('"').upper() for p in line.split(",")]
                    for token in parts[:3]:
                        if token.isalpha() and 2 <= len(token) <= 15:
                            asm_syms.add(f"{token}.NS")
                if asm_syms:
                    break
        except Exception:
            continue
    return asm_syms


def fetch_all_nse_candidates() -> pd.DataFrame:
    """
    Fetches official NSE Nifty 500 + MidSmallcap 400 lists (~650+ liquid NSE stocks)
    so every Indian stock with Market Cap > 5,000 Cr is scanned automatically.
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    frames = []
    for url in [NIFTY500_CSV_URL, NIFTY_MIDSMALL400_URL]:
        try:
            r = requests.get(url, headers=headers, timeout=12)
            if r.status_code == 200 and "Symbol" in r.text:
                df = pd.read_csv(io.StringIO(r.text))
                df = df[df["Series"] == "EQ"] if "Series" in df.columns else df
                sub = pd.DataFrame({
                    "symbol": df["Symbol"].astype(str).str.strip().str.upper() + ".NS",
                    "name": df["Company Name"].astype(str).str.strip() if "Company Name" in df.columns else df["Symbol"],
                    "sector": df["Industry"].astype(str).str.strip() if "Industry" in df.columns else "Diversified",
                })
                frames.append(sub)
        except Exception as exc:
            print(f"Warning: Could not download {url}: {exc}")

    try:
        local_df = pd.read_csv(UNIVERSE_CSV)
        if "symbol" in local_df.columns:
            local_sub = pd.DataFrame({
                "symbol": local_df["symbol"].astype(str).str.strip().str.upper(),
                "name": local_df["name"] if "name" in local_df.columns else local_df["symbol"],
                "sector": local_df["sector"] if "sector" in local_df.columns else "Diversified",
            })
            frames.append(local_sub)
    except Exception:
        pass

    if not frames:
        return pd.DataFrame(columns=["symbol", "name", "sector"])

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined["symbol"].str.endswith(".NS")]
    combined = combined.drop_duplicates(subset=["symbol"]).reset_index(drop=True)
    return combined


def init_db(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS stocks_master (
            symbol TEXT PRIMARY KEY,
            name TEXT,
            sector TEXT,
            regulator TEXT,
            notes TEXT,
            last_updated TEXT,
            price REAL,
            market_cap_cr REAL,
            cap_category TEXT,
            pe REAL,
            peg REAL,
            pb REAL,
            roe REAL,
            roce REAL,
            debt_to_equity REAL,
            sales_growth_yoy REAL,
            pat_growth_yoy REAL,
            price_return_1y REAL,
            ocf_to_pat_ratio REAL,
            fii_dii_pct REAL,
            split_bonus_18m INTEGER,
            auto_hype_flag INTEGER,
            auto_asm_flag INTEGER,
            fair_value REAL,
            upside_pct REAL,
            score INTEGER,
            verdict TEXT,
            veto_reasons TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS quarterly_financials (
            symbol TEXT,
            quarter_date TEXT,
            sales_cr REAL,
            ebitda_cr REAL,
            pat_cr REAL,
            net_profit_margin_pct REAL,
            onetime_cash_cr REAL,
            onetime_to_pat_pct REAL,
            PRIMARY KEY (symbol, quarter_date)
        )
    """)
    conn.commit()


def safe_get(df: pd.DataFrame, possible_keys: list, col) -> float:
    if df is None or df.empty:
        return np.nan
    for key in possible_keys:
        if key in df.index:
            val = df.loc[key, col]
            if pd.notna(val):
                return float(val)
    return np.nan


def evaluate_stock(metrics: dict) -> tuple[int, str, str]:
    vetoes = []

    if metrics["auto_asm_flag"] == 1:
        vetoes.append("Surveillance / Circuit Volatility Alert (ASM-type)")
    if metrics["auto_hype_flag"] == 1:
        vetoes.append("Promotional / Hype Risk Flagged")
    if metrics["split_bonus_18m"] >= 2:
        vetoes.append(f"Optical Engineering: {metrics['split_bonus_18m']} Split/Bonus actions in 18m")
    if (
        pd.notna(metrics["price_return_1y"])
        and pd.notna(metrics["pat_growth_yoy"])
        and metrics["price_return_1y"] > 150
        and metrics["price_return_1y"] > (max(metrics["pat_growth_yoy"], 10) * 3)
    ):
        vetoes.append("Operator Trap Risk: Price surge disconnected from profit growth")
    if pd.notna(metrics["ocf_to_pat_ratio"]) and metrics["ocf_to_pat_ratio"] < 0.50:
        vetoes.append("Poor Cash Conversion (OCF < 50% of PAT)")
    if pd.notna(metrics["onetime_latest_pct"]) and abs(metrics["onetime_latest_pct"]) > 30:
        vetoes.append("Profit Quality Alert: >30% of PAT from Onetime/Other Income")

    score = 0
    roe = metrics["roe"] if pd.notna(metrics["roe"]) else 0
    roce = metrics["roce"] if pd.notna(metrics["roce"]) else 0
    score += min(13, max(0, (roe / 20.0) * 13))
    score += min(12, max(0, (roce / 20.0) * 12))

    sg = metrics["sales_growth_yoy"] if pd.notna(metrics["sales_growth_yoy"]) else 0
    pg = metrics["pat_growth_yoy"] if pd.notna(metrics["pat_growth_yoy"]) else 0
    ocf_r = metrics["ocf_to_pat_ratio"] if pd.notna(metrics["ocf_to_pat_ratio"]) else 0.8
    score += min(8, max(0, (sg / 18.0) * 8))
    score += min(9, max(0, (pg / 20.0) * 9))
    score += min(8, max(0, min(ocf_r, 1.2) / 1.0 * 8))

    de = metrics["debt_to_equity"] if pd.notna(metrics["debt_to_equity"]) else 0.5
    if de <= 0.3:
        score += 15
    elif de <= 0.8:
        score += 10
    elif de <= 1.5:
        score += 5

    inst = metrics["fii_dii_pct"] if pd.notna(metrics["fii_dii_pct"]) else 0
    if inst >= 20:
        score += 15
    elif inst >= 5:
        score += 10
    elif inst >= 1:
        score += 5

    peg = metrics["peg"]
    pe = metrics["pe"]
    if pd.notna(peg) and 0 < peg <= 1.2:
        score += 20
    elif pd.notna(peg) and peg <= 1.8:
        score += 13
    elif pd.notna(pe) and 0 < pe <= 22:
        score += 12
    elif pd.notna(pe) and pe <= 35:
        score += 6

    final_score = int(round(min(100, max(0, score))))

    if vetoes:
        final_score = min(final_score, 39)
        verdict = "AVOID (Risk / Surveillance Veto)"
    elif final_score >= 72 and (pd.notna(metrics["upside_pct"]) and metrics["upside_pct"] >= 10):
        verdict = "STRONG BUY (Quality + Fair Value)"
    elif final_score >= 62:
        if pd.notna(metrics["upside_pct"]) and metrics["upside_pct"] < -10:
            verdict = "WATCHLIST (Good Business, Expensive)"
        else:
            verdict = "ACCUMULATE IN TRANCHES"
    elif final_score >= 50:
        verdict = "HOLD / NEUTRAL"
    else:
        verdict = "AVOID (Weak Fundamentals)"

    return final_score, verdict, " | ".join(vetoes) if vetoes else "Clean — No Governance/Operator Red Flags"


def fetch_and_store_symbol(
    symbol: str,
    conn: sqlite3.Connection,
    asm_set: set,
    fallback_name: str = "",
    fallback_sector: str = "",
    min_mcap_cr: float = MIN_MCAP_CR,
    force_include: bool = False,
) -> bool:
    symbol = symbol.strip().upper()
    if not symbol.endswith(".NS") and not symbol.endswith(".BO"):
        symbol = f"{symbol}.NS"

    tk = yf.Ticker(symbol)
    info = tk.info or {}

    price = info.get("currentPrice") or info.get("regularMarketPrice") or np.nan
    mcap = info.get("marketCap")
    mcap_cr = (mcap / 1e7) if mcap else np.nan

    if pd.isna(price) and pd.isna(mcap_cr):
        return False

    if not force_include and (pd.isna(mcap_cr) or mcap_cr < min_mcap_cr):
        return False

    name = info.get("longName") or info.get("shortName") or fallback_name or symbol.replace(".NS", "")
    sector = info.get("sector") or fallback_sector or "Diversified"
    industry = info.get("industry") or ""
    summary = str(info.get("longBusinessSummary") or "")
    regulator = infer_regulator(sector, industry)

    pe = info.get("trailingPE") or np.nan
    peg = info.get("pegRatio") or np.nan
    pb = info.get("priceToBook") or np.nan
    roe = (info.get("returnOnEquity") * 100) if info.get("returnOnEquity") else np.nan
    de = (info.get("debtToEquity") / 100.0) if info.get("debtToEquity") is not None else np.nan
    fii_dii_pct = (info.get("heldPercentInstitutions") * 100) if info.get("heldPercentInstitutions") else 0.0

    hist = tk.history(period="1y")
    price_return_1y = np.nan
    circuit_days = 0
    if not hist.empty and len(hist) > 10:
        price_return_1y = ((hist["Close"].iloc[-1] / hist["Close"].iloc[0]) - 1) * 100
        daily_ret = hist["Close"].pct_change().abs()
        circuit_days = int((daily_ret >= 0.095).sum())

    split_bonus_18m = 0
    actions = tk.actions
    if actions is not None and not actions.empty:
        cutoff = pd.Timestamp.now(tz=actions.index.tz) - pd.DateOffset(months=18)
        recent_actions = actions[actions.index >= cutoff]
        if "Stock Splits" in recent_actions.columns:
            split_bonus_18m = int((recent_actions["Stock Splits"] > 0).sum())

    auto_asm_flag = 1 if (symbol in asm_set or circuit_days >= 12) else 0
    auto_hype_flag = 1 if (
        any(kw in summary.lower() for kw in HYPE_KEYWORDS)
        or (pd.notna(pe) and pe > 40 and fii_dii_pct < 2.0 and pd.notna(mcap_cr) and mcap_cr < 10000)
    ) else 0

    q_inc = tk.quarterly_income_stmt
    q_rows = []
    onetime_latest_pct = np.nan

    if q_inc is not None and not q_inc.empty:
        cols = sorted(q_inc.columns, reverse=True)[:6]
        for idx, col in enumerate(cols):
            q_date = pd.Timestamp(col).strftime("%Y-%m-%d")
            sales = safe_get(q_inc, ["Total Revenue", "Operating Revenue"], col) / 1e7
            ebitda = safe_get(q_inc, ["EBITDA", "Normalized EBITDA", "Operating Income"], col) / 1e7
            pat = safe_get(q_inc, ["Net Income", "Net Income Common Stockholders"], col) / 1e7
            other_inc = safe_get(
                q_inc,
                ["Other Non Operating Income Expenses", "Other Income Expense", "Special Income Charges"],
                col,
            )
            onetime_cash = (other_inc / 1e7) if pd.notna(other_inc) else 0.0
            npm = (pat / sales * 100) if (pd.notna(pat) and pd.notna(sales) and sales != 0) else np.nan
            ot_pct = (onetime_cash / pat * 100) if (pd.notna(pat) and pat != 0) else 0.0

            if idx == 0:
                onetime_latest_pct = ot_pct

            q_rows.append((
                symbol,
                q_date,
                round(sales, 2) if pd.notna(sales) else None,
                round(ebitda, 2) if pd.notna(ebitda) else None,
                round(pat, 2) if pd.notna(pat) else None,
                round(npm, 2) if pd.notna(npm) else None,
                round(onetime_cash, 2),
                round(ot_pct, 2),
            ))

    cur = conn.cursor()
    if q_rows:
        cur.executemany("""
            INSERT OR REPLACE INTO quarterly_financials
            (symbol, quarter_date, sales_cr, ebitda_cr, pat_cr, net_profit_margin_pct, onetime_cash_cr, onetime_to_pat_pct)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, q_rows)

    inc = tk.income_stmt
    cf = tk.cashflow
    bs = tk.balance_sheet

    sales_growth = (info.get("revenueGrowth") * 100) if info.get("revenueGrowth") else np.nan
    pat_growth = (info.get("earningsGrowth") * 100) if info.get("earningsGrowth") else np.nan

    roce = np.nan
    if inc is not None and not inc.empty and bs is not None and not bs.empty:
        c0 = inc.columns[0]
        ebit = safe_get(inc, ["EBIT", "Operating Income"], c0)
        tot_assets = safe_get(bs, ["Total Assets"], bs.columns[0])
        curr_liab = safe_get(bs, ["Current Liabilities"], bs.columns[0])
        cap_emp = tot_assets - curr_liab if (pd.notna(tot_assets) and pd.notna(curr_liab)) else np.nan
        if pd.notna(ebit) and pd.notna(cap_emp) and cap_emp > 0:
            roce = (ebit / cap_emp) * 100

    ocf_to_pat = np.nan
    if cf is not None and not cf.empty and inc is not None and not inc.empty:
        ocf_vals = [safe_get(cf, ["Operating Cash Flow", "Total Cash From Operating Activities"], c) for c in cf.columns[:3]]
        pat_vals = [safe_get(inc, ["Net Income"], c) for c in inc.columns[:3]]
        ocf_sum = np.nansum(ocf_vals)
        pat_sum = np.nansum(pat_vals)
        if pat_sum > 0:
            ocf_to_pat = ocf_sum / pat_sum

    if (pd.isna(peg) or peg <= 0) and pd.notna(pe) and pd.notna(pat_growth) and pat_growth > 0:
        peg = pe / pat_growth

    # Stock-Specific Dynamic Fair P/E (No rigid 28x cap!)
    eps = info.get("trailingEps") or np.nan
    bvps = info.get("bookValue") or np.nan
    dynamic_fair_pe = compute_dynamic_fair_pe(
        sector=sector,
        industry=industry,
        pat_growth=pat_growth,
        sales_growth=sales_growth,
        roce=roce,
        roe=roe,
        de=de,
        ocf_to_pat=ocf_to_pat,
        fii_dii_pct=fii_dii_pct,
    )

    fair_val = np.nan
    if pd.notna(eps) and eps > 0:
        earn_val = eps * dynamic_fair_pe
        book_mult = 3.5 if (pd.notna(roe) and roe >= 18) else 2.2
        book_val = (bvps * book_mult) if (pd.notna(bvps) and bvps > 0) else earn_val
        # Banks/NBFCs rely more on Book Value; non-financials rely 80% on Dynamic Earnings Value
        if any(k in f"{sector} {industry}".lower() for k in ["bank", "financial", "nbfc"]):
            fair_val = 0.55 * earn_val + 0.45 * book_val
        else:
            fair_val = 0.80 * earn_val + 0.20 * book_val

    upside_pct = ((fair_val / price) - 1) * 100 if (pd.notna(fair_val) and pd.notna(price) and price > 0) else np.nan

    metrics = {
        "roe": roe,
        "roce": roce,
        "debt_to_equity": de,
        "sales_growth_yoy": sales_growth,
        "pat_growth_yoy": pat_growth,
        "price_return_1y": price_return_1y,
        "ocf_to_pat_ratio": ocf_to_pat,
        "fii_dii_pct": fii_dii_pct,
        "peg": peg,
        "pe": pe,
        "split_bonus_18m": split_bonus_18m,
        "auto_hype_flag": auto_hype_flag,
        "auto_asm_flag": auto_asm_flag,
        "onetime_latest_pct": onetime_latest_pct,
        "upside_pct": upside_pct,
    }

    score, verdict, veto_reasons = evaluate_stock(metrics)
    notes = (
        f"{industry or sector} | Dynamic Fair P/E: {dynamic_fair_pe}x | MCap: ₹{mcap_cr:,.0f} Cr | "
        f"Circuit Days (1Y): {circuit_days}"
    )

    cur.execute("""
        INSERT OR REPLACE INTO stocks_master VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
    """, (
        symbol,
        name,
        sector,
        regulator,
        notes,
        pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        round(price, 2) if pd.notna(price) else None,
        round(mcap_cr, 1) if pd.notna(mcap_cr) else None,
        classify_cap(mcap_cr),
        round(pe, 2) if pd.notna(pe) else None,
        round(peg, 2) if pd.notna(peg) else None,
        round(pb, 2) if pd.notna(pb) else None,
        round(roe, 2) if pd.notna(roe) else None,
        round(roce, 2) if pd.notna(roce) else None,
        round(de, 2) if pd.notna(de) else None,
        round(sales_growth, 2) if pd.notna(sales_growth) else None,
        round(pat_growth, 2) if pd.notna(pat_growth) else None,
        round(price_return_1y, 2) if pd.notna(price_return_1y) else None,
        round(ocf_to_pat, 2) if pd.notna(ocf_to_pat) else None,
        round(fii_dii_pct, 2),
        split_bonus_18m,
        auto_hype_flag,
        auto_asm_flag,
        round(fair_val, 2) if pd.notna(fair_val) else None,
        round(upside_pct, 1) if pd.notna(upside_pct) else None,
        score,
        verdict,
        veto_reasons,
    ))
    conn.commit()
    return True


def main():
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    asm_set = fetch_nse_asm_symbols()
    candidates = fetch_all_nse_candidates()
    print(f"Scanning {len(candidates)} NSE symbols for Market Cap >= ₹{MIN_MCAP_CR:,.0f} Cr...")

    saved_count = 0
    for idx, row in candidates.iterrows():
        try:
            ok = fetch_and_store_symbol(
                row["symbol"],
                conn,
                asm_set,
                fallback_name=row.get("name", ""),
                fallback_sector=row.get("sector", ""),
                min_mcap_cr=MIN_MCAP_CR,
                force_include=False,
            )
            if ok:
                saved_count += 1
            if (idx + 1) % 25 == 0:
                print(f"Processed {idx + 1}/{len(candidates)} | Saved (>5,000 Cr MCap): {saved_count}")
            time.sleep(0.25)
        except Exception as exc:
            print(f"Error on {row['symbol']}: {exc}")

    conn.execute("DELETE FROM stocks_master WHERE market_cap_cr < ?", (MIN_MCAP_CR,))
    conn.commit()
    conn.close()
    print(f"Done! Stored {saved_count} NSE stocks with Market Cap >= ₹{MIN_MCAP_CR:,.0f} Cr in {DB_PATH}.")


if __name__ == "__main__":
    main()
