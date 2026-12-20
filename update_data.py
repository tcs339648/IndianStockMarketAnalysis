import re
import sqlite3
import time
import numpy as np
import pandas as pd
import requests
import yfinance as yf

DB_PATH = "stocks.db"
UNIVERSE_CSV = "universe.csv"

SECTOR_REGULATOR_MAP = {
    "bank": "RBI (Reserve Bank of India)",
    "financ": "RBI / SEBI",
    "nbfc": "RBI (Reserve Bank of India)",
    "insurance": "IRDAI",
    "fintech": "RBI / IRDAI / NPCI",
    "telecom": "TRAI / DoT",
    "pharma": "CDSCO / USFDA",
    "health": "CDSCO / National Health Authority",
    "power": "CERC / Ministry of Power",
    "energy": "PNGRB / Ministry of Petroleum",
    "oil": "PNGRB / Ministry of Petroleum",
    "defense": "Ministry of Defence",
    "aerospace": "DGCA / Ministry of Defence",
    "aviation": "DGCA",
    "auto": "MoRTH / ARAI",
    "real estate": "RERA",
    "it": "SEBI / Global Client Macro",
    "tech": "MeitY / SEBI",
    "fmcg": "FSSAI / SEBI",
    "retail": "SEBI / Consumer Affairs",
}

HYPE_KEYWORDS = [
    "bollywood", "celebrity", "film star", "actor", "actress",
    "bouncer", "glamour", "blockbuster", "superstar", "vip security"
]


def infer_regulator(sector: str, industry: str = "") -> str:
    blob = f"{sector} {industry}".lower()
    for key, reg in SECTOR_REGULATOR_MAP.items():
        if key in blob:
            return reg
    return "SEBI / MCA"


def fetch_nse_asm_symbols() -> set:
    '''
    Auto-fetches live NSE ASM (Additional Surveillance Measure) list when reachable.
    Falls back cleanly to empty set if NSE blocks cloud IP, relying on algorithmic anomaly detection.
    '''
    asm_symbols = set()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json,text/plain,*/*",
        "Referer": "https://www.nseindia.com/reports/asm",
    }
    try:
        sess = requests.Session()
        sess.get("https://www.nseindia.com", headers=headers, timeout=6)
        resp = sess.get("https://www.nseindia.com/api/report-asm", headers=headers, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            for section in data.values():
                if isinstance(section, list):
                    for item in section:
                        sym = item.get("symbol") or item.get("SYMBOL")
                        if sym:
                            asm_symbols.add(f"{sym.strip().upper()}.NS")
    except Exception:
        pass
    return asm_symbols


def init_db(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.execute('''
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
    ''')
    cur.execute('''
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
    ''')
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


def classify_cap(mcap_cr: float) -> str:
    if np.isnan(mcap_cr):
        return "Unknown"
    if mcap_cr >= 20000:
        return "Large-Cap"
    if mcap_cr >= 5000:
        return "Mid-Cap"
    return "Small-Cap"


def detect_auto_flags(
    symbol: str,
    info: dict,
    hist: pd.DataFrame,
    live_asm_set: set,
    split_bonus_18m: int,
    pe: float,
    pat_growth: float,
    price_return_1y: float,
    fii_dii_pct: float,
    mcap_cr: float,
) -> tuple[int, int, list]:
    '''
    Auto-populates ASM/Surveillance and Management Hype flags without manual CSV entry.
    '''
    auto_asm = 1 if symbol.upper() in live_asm_set else 0
    auto_hype = 0
    auto_notes = []

    # 1. Algorithmic ASM / Operator Anomaly Proxy (catches Cupid-style surges & circuit gaps)
    if not hist.empty and len(hist) > 20:
        daily_ret = hist["Close"].pct_change().dropna()
        extreme_days = int((daily_ret.abs() >= 0.095).sum())
        max_30d = ((hist["Close"].iloc[-1] / hist["Close"].iloc[max(0, len(hist)-22)]) - 1) * 100
        if extreme_days >= 6 or max_30d >= 85 or (pd.notna(price_return_1y) and price_return_1y > 250):
            auto_asm = 1
            auto_notes.append(f"Surveillance/Volatility Alert ({extreme_days} circuit-like days in 1Y)")

    if symbol.upper() in live_asm_set:
        auto_notes.append("Listed on Live NSE ASM Surveillance")

    # 2. Algorithmic Management Hype / Optical Engineering Proxy (catches Kapston-style behavior)
    summary_text = str(info.get("longBusinessSummary", "")).lower()
    matched_kw = [kw for kw in HYPE_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", summary_text)]
    if matched_kw:
        auto_hype = 1
        auto_notes.append(f"Glamour/Celebrity Keywords in Profile ({', '.join(matched_kw[:2])})")

    if split_bonus_18m >= 2:
        auto_hype = 1
        auto_notes.append(f"Frequent Optical Actions ({split_bonus_18m} Split/Bonus events in 18m)")

    if pd.notna(mcap_cr) and mcap_cr > 500 and fii_dii_pct < 1.5 and pd.notna(pe) and pe > 40:
        auto_hype = 1
        auto_notes.append("High P/E (>40x) with Near-Zero Institutional (FII+DII <1.5%) Backing")

    return auto_asm, auto_hype, auto_notes


def evaluate_stock(metrics: dict) -> tuple[int, str, str]:
    vetoes = list(metrics.get("auto_notes", []))

    if (
        pd.notna(metrics["price_return_1y"])
        and pd.notna(metrics["pat_growth_yoy"])
        and metrics["price_return_1y"] > 150
        and metrics["price_return_1y"] > (max(metrics["pat_growth_yoy"], 10) * 3)
    ):
        vetoes.append("Price Surge Disconnected from Profit Growth")

    if pd.notna(metrics["ocf_to_pat_ratio"]) and metrics["ocf_to_pat_ratio"] < 0.50:
        vetoes.append("Weak Cash Conversion (OCF < 50% of PAT)")

    if pd.notna(metrics["onetime_latest_pct"]) and abs(metrics["onetime_latest_pct"]) > 30:
        vetoes.append("Profit Quality Alert (>30% PAT from OnetimeCash)")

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

    if vetoes or metrics["auto_asm_flag"] == 1 or metrics["auto_hype_flag"] == 1:
        final_score = min(final_score, 39)
        verdict = "AVOID (Risk / Surveillance Veto)"
    elif final_score >= 75 and (pd.notna(metrics["upside_pct"]) and metrics["upside_pct"] >= 8):
        verdict = "STRONG BUY (Quality + Fair Value)"
    elif final_score >= 65:
        if pd.notna(metrics["upside_pct"]) and metrics["upside_pct"] < -10:
            verdict = "WATCHLIST (Good Business, Expensive)"
        else:
            verdict = "ACCUMULATE IN TRANCHES"
    elif final_score >= 50:
        verdict = "HOLD / NEUTRAL"
    else:
        verdict = "AVOID (Weak Fundamentals)"

    return final_score, verdict, " | ".join(dict.fromkeys(vetoes)) if vetoes else "Clean — Passed All 8 Checks"


def fetch_and_store_symbol(symbol: str, conn: sqlite3.Connection, live_asm_set: set, custom_name: str = "", custom_sector: str = "", custom_notes: str = "") -> bool:
    symbol = symbol.strip().upper()
    if not symbol.endswith(".NS") and not symbol.endswith(".BO"):
        symbol = f"{symbol}.NS"

    tk = yf.Ticker(symbol)
    info = tk.info or {}
    price = info.get("currentPrice") or info.get("regularMarketPrice") or np.nan
    if pd.isna(price):
        return False

    name = custom_name or info.get("longName") or info.get("shortName") or symbol
    sector = custom_sector or info.get("sector") or "Diversified"
    industry = info.get("industry") or ""
    regulator = infer_regulator(sector, industry)
    notes = custom_notes or f"Auto-analyzed ({industry or sector})"

    mcap = info.get("marketCap")
    mcap_cr = (mcap / 1e7) if mcap else np.nan
    pe = info.get("trailingPE") or np.nan
    peg = info.get("pegRatio") or np.nan
    pb = info.get("priceToBook") or np.nan
    roe = (info.get("returnOnEquity") * 100) if info.get("returnOnEquity") else np.nan
    de = (info.get("debtToEquity") / 100.0) if info.get("debtToEquity") is not None else np.nan
    fii_dii_pct = (info.get("heldPercentInstitutions") * 100) if info.get("heldPercentInstitutions") else 0.0

    hist = tk.history(period="1y")
    price_return_1y = np.nan
    if not hist.empty and len(hist) > 10:
        price_return_1y = ((hist["Close"].iloc[-1] / hist["Close"].iloc[0]) - 1) * 100

    split_bonus_18m = 0
    actions = tk.actions
    if actions is not None and not actions.empty:
        cutoff = pd.Timestamp.now(tz=actions.index.tz) - pd.DateOffset(months=18)
        recent_actions = actions[actions.index >= cutoff]
        if "Stock Splits" in recent_actions.columns:
            split_bonus_18m = int((recent_actions["Stock Splits"] > 0).sum())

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
    cur.executemany('''
        INSERT OR REPLACE INTO quarterly_financials
        (symbol, quarter_date, sales_cr, ebitda_cr, pat_cr, net_profit_margin_pct, onetime_cash_cr, onetime_to_pat_pct)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', q_rows)

    inc = tk.income_stmt
    cf = tk.cashflow
    bs = tk.balance_sheet

    sales_growth = (info.get("revenueGrowth") * 100) if info.get("revenueGrowth") else np.nan
    pat_growth = (info.get("earningsGrowth") * 100) if info.get("earningsGrowth") else np.nan

    roce = np.nan
    if inc is not None and not inc.empty and bs is not None and not bs.empty:
        ebit = safe_get(inc, ["EBIT", "Operating Income"], inc.columns[0])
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

    eps = info.get("trailingEps") or np.nan
    bvps = info.get("bookValue") or np.nan
    fair_pe = min(30.0, max(12.0, (pat_growth if pd.notna(pat_growth) and pat_growth > 0 else 15.0) * 1.2))
    fair_val = np.nan
    if pd.notna(eps) and eps > 0:
        earn_val = eps * fair_pe
        book_val = (bvps * 2.5) if (pd.notna(bvps) and bvps > 0) else earn_val
        fair_val = 0.75 * earn_val + 0.25 * book_val

    upside_pct = ((fair_val / price) - 1) * 100 if (pd.notna(fair_val) and pd.notna(price) and price > 0) else np.nan

    auto_asm, auto_hype, auto_notes = detect_auto_flags(
        symbol, info, hist, live_asm_set, split_bonus_18m, pe, pat_growth, price_return_1y, fii_dii_pct, mcap_cr
    )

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
        "auto_hype_flag": auto_hype,
        "auto_asm_flag": auto_asm,
        "auto_notes": auto_notes,
        "onetime_latest_pct": onetime_latest_pct,
        "upside_pct": upside_pct,
    }

    score, verdict, veto_reasons = evaluate_stock(metrics)

    cur.execute('''
        INSERT OR REPLACE INTO stocks_master VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
    ''', (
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
        auto_hype,
        auto_asm,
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
    live_asm = fetch_nse_asm_symbols()
    df = pd.read_csv(UNIVERSE_CSV)
    for _, row in df.iterrows():
        try:
            fetch_and_store_symbol(
                row["symbol"],
                conn,
                live_asm,
                custom_name=str(row.get("name", "")),
                custom_sector=str(row.get("sector", "")),
                custom_notes=str(row.get("notes", "")),
            )
            time.sleep(0.4)
        except Exception as exc:
            print(f"Error on {row['symbol']}: {exc}")
    conn.close()


if __name__ == "__main__":
    main()
