import os
import sqlite3
import numpy as np
import pandas as pd
import streamlit as st
from update_data import (
    DB_PATH,
    fetch_and_store_symbol,
    fetch_nse_asm_symbols,
    init_db,
    main as refresh_database,
)

st.set_page_config(page_title="Beginner Indian Stock & Portfolio Advisor", page_icon="📈", layout="wide")

ISIN_TO_NSE = {
    "INE437A01024": "APOLLOHOSP.NS",
    "INE263A01024": "BEL.NS",
    "INE0HOQ01053": "GROWW.NS",
    "INE040A01034": "HDFCBANK.NS",
    "INE009A01021": "INFY.NS",
    "INE018A01030": "LT.NS",
    "INE002A01018": "RELIANCE.NS",
    "INE02A801020": "ROSSARI.NS",
    "INE467B01029": "TCS.NS",
    "INE090A01021": "ICICIBANK.NS",
    "INE397D01024": "BHARTIARTL.NS",
    "INE154A01025": "ITC.NS",
    "INE044A01036": "SUNPHARMA.NS",
    "INE280A01028": "TITAN.NS",
    "INE296A01024": "BAJFINANCE.NS",
    "INE585B01010": "MARUTI.NS",
    "INE101A01026": "M&M.NS",
    "INE066F01020": "HAL.NS",
    "INE733E01010": "NTPC.NS",
    "INE849A01020": "TRENT.NS",
    "INE417T01026": "POLICYBZR.NS",
    "INE758T01015": "ETERNAL.NS",
    "INE271C01023": "DLF.NS",
    "INE509F01011": "CUPID.NS",
    "INE542Z01028": "KAPSTON.NS",
}

NAME_TO_NSE = {
    "APOLLO HOSPITALS": "APOLLOHOSP.NS",
    "BHARAT ELECTRONICS": "BEL.NS",
    "BILLIONBRAINS GARAGE": "GROWW.NS",
    "HDFC BANK": "HDFCBANK.NS",
    "INFOSYS": "INFY.NS",
    "LARSEN & TOUBRO": "LT.NS",
    "RELIANCE INDUSTRIES": "RELIANCE.NS",
    "ROSSARI BIOTECH": "ROSSARI.NS",
    "TATA CONSULTANCY": "TCS.NS",
    "ICICI BANK": "ICICIBANK.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "ITC": "ITC.NS",
    "SUN PHARMACEUTICAL": "SUNPHARMA.NS",
    "TITAN COMPANY": "TITAN.NS",
    "BAJAJ FINANCE": "BAJFINANCE.NS",
    "MARUTI SUZUKI": "MARUTI.NS",
    "MAHINDRA & MAHINDRA": "M&M.NS",
    "HINDUSTAN AERONAUTICS": "HAL.NS",
    "NTPC": "NTPC.NS",
    "TRENT": "TRENT.NS",
    "PB FINTECH": "POLICYBZR.NS",
    "POLICYBAZAAR": "POLICYBZR.NS",
    "ZOMATO": "ETERNAL.NS",
    "ETERNAL": "ETERNAL.NS",
    "DLF": "DLF.NS",
    "CUPID": "CUPID.NS",
    "KAPSTON": "KAPSTON.NS",
}

# Expanded NSE quality universe across untouched sectors (FMCG, Pharma, Power, Auto, Metals, Chemicals, Consumer)
BONUS_DISCOVERY_SYMBOLS = [
    "ITC.NS", "SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS", "NTPC.NS",
    "POWERGRID.NS", "COALINDIA.NS", "ONGC.NS", "M&M.NS", "BAJAJ-AUTO.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "TATASTEEL.NS", "PIDILITIND.NS",
    "BRITANNIA.NS", "NESTLEIND.NS", "DABUR.NS", "MARICO.NS",
    "SBIN.NS", "AXISBANK.NS", "KOTAKBANK.NS", "BAJAJFINSV.NS",
]


def resolve_ticker(raw_val: str, isin_val: str = "") -> str:
    isin_clean = str(isin_val).strip().upper()
    if isin_clean in ISIN_TO_NSE:
        return ISIN_TO_NSE[isin_clean]

    s = str(raw_val).strip().upper().replace("-EQ", "")
    if s.endswith(".NS") or s.endswith(".BO"):
        return s

    for prefix, ticker in NAME_TO_NSE.items():
        if prefix in s:
            return ticker

    token = s.split()[0] if s else ""
    return f"{token}.NS" if token else ""


@st.cache_data(ttl=600)
def load_data():
    if not os.path.exists(DB_PATH):
        refresh_database()
    conn = sqlite3.connect(DB_PATH)
    master = pd.read_sql_query("SELECT * FROM stocks_master ORDER BY score DESC", conn)
    quarters = pd.read_sql_query("SELECT * FROM quarterly_financials ORDER BY symbol, quarter_date DESC", conn)
    conn.close()
    return master, quarters


def build_why_buy_now(row: pd.Series, port_ctx: dict | None = None) -> str:
    """Builds a plain-English reason explaining why to invest (or wait) right now."""
    reasons = []
    verdict = str(row.get("verdict", ""))
    upside = row.get("upside_pct")
    roce = row.get("roce")
    roe = row.get("roe")
    pe = row.get("pe")
    peg = row.get("peg")
    pat_g = row.get("pat_growth_yoy")
    fii_dii = row.get("fii_dii_pct")

    if pd.notna(upside) and upside >= 30:
        reasons.append(f"Deep Discount: Fair value (₹{row.get('fair_value')}) is {upside:.0f}% above CMP")
    elif pd.notna(upside) and upside >= 8:
        reasons.append(f"Trading ~{upside:.0f}% below estimated fair value (₹{row.get('fair_value')})")
    elif "WATCHLIST" in verdict:
        reasons.append(f"Strong business, but currently expensive at {pe}x P/E—wait for a dip near ₹{row.get('fair_value')}")
        return " | ".join(reasons)
    elif pd.notna(pe) and 0 < pe <= 22:
        reasons.append(f"Reasonably priced at {pe:.1f}x P/E (₹{pe:.0f} paid per ₹1 of profit)")

    if pd.notna(peg) and 0 < peg <= 1.4:
        reasons.append(f"Attractive PEG ({peg:.2f}) relative to profit growth")

    eff = roce if pd.notna(roce) else roe
    eff_label = "ROCE" if pd.notna(roce) else "ROE"
    if pd.notna(eff) and eff >= 15:
        reasons.append(f"Strong capital efficiency ({eff_label}: {eff:.0f}% profit per ₹100 invested)")

    if pd.notna(pat_g) and pat_g >= 12:
        reasons.append(f"Profit growing {pat_g:.0f}% YoY")

    if pd.notna(fii_dii) and fii_dii >= 15:
        reasons.append(f"High institutional trust ({fii_dii:.0f}% owned by Mutual Funds & FIIs)")

    if port_ctx and port_ctx.get("loaded"):
        reasons.append(f"New untouched sector ({row.get('sector')}) diversifies your holdings")

    return " • ".join(reasons) if reasons else f"Solid {row.get('cap_category')} compounder ({row.get('score')}/100 score)"


def render_beginner_dictionary():
    with st.expander("📖 Beginner's Plain-English Stock Dictionary (Click to Read Before Buying)", expanded=False):
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("""
            * **P/E Ratio (Price-to-Earnings):** **How many Rupees you are paying today to buy ₹1 of the company's annual profit.** *(Example: A P/E of 20 means you pay ₹20 to earn ₹1 of yearly profit. Lower is cheaper, as long as the business is healthy.)*
            * **PEG Ratio:** **Checks if the P/E is justified by profit growth.** Below **1.0–1.5** means you are getting fast growth at a fair price; above **2.5** means the stock is expensive.
            * **ROE (Return on Equity):** **How much profit the company makes for every ₹100 of shareholders' money.** Above **15%** means management is multiplying owner money well.
            * **ROCE (Return on Capital Employed):** **How much profit the company generates on ALL money used in the business (both owner money + loans).** Above **15–18%** proves a strong, profitable core business.
            """)
        with d2:
            st.markdown("""
            * **Fair Value Upside % (Beyond Fair Price):** **How much higher the stock's estimated intrinsic fair value is compared to today's market price.** For example, **+35% upside** means a ₹100 stock has an estimated fair value of ₹135—giving you a strong safety cushion.
            * **FII + DII Holding %:** **Percentage of the company owned by big Mutual Funds, Insurance firms, and Foreign Institutions.** High institutional ownership means professional analysts have audited the company.
            * **OnetimeCash / Other Income:** **Extra cash from one-time events (like selling land or old investments) rather than regular daily business.** If >30% of profit comes from one-time income, don't assume it will repeat next quarter.
            * **ASM / Surveillance Trap:** **A warning tag placed by NSE/BSE when a stock's price jumps abnormally due to operator speculation.** Beginners should avoid these completely.
            """)


def read_uploaded_holdings(uploaded_file) -> pd.DataFrame:
    if uploaded_file.name.endswith(".csv"):
        raw_no_hdr = pd.read_csv(uploaded_file, header=None)
    else:
        raw_no_hdr = pd.read_excel(uploaded_file, header=None)

    header_idx = 0
    for idx, row in raw_no_hdr.iterrows():
        row_str = " ".join(str(v).strip().lower() for v in row.values if pd.notna(v))
        if ("stock name" in row_str or "symbol" in row_str or "instrument" in row_str or "scrip" in row_str) and (
            "qty" in row_str or "quantity" in row_str
        ):
            header_idx = idx
            break

    df = raw_no_hdr.iloc[header_idx + 1 :].copy()
    df.columns = [str(c).strip().lower() for c in raw_no_hdr.iloc[header_idx].values]
    df = df.dropna(how="all")

    sym_col = next((c for c in df.columns if any(k in c for k in ["stock name", "symbol", "instrument", "scrip", "ticker"])), None)
    isin_col = next((c for c in df.columns if "isin" in c), None)
    qty_col = next((c for c in df.columns if any(k in c for k in ["qty", "quantity", "net qty", "shares"])), None)
    avg_col = next((c for c in df.columns if any(k in c for k in ["average buy", "avg", "buy price", "cost", "average"])), None)
    cmp_col = next((c for c in df.columns if any(k in c for k in ["closing price", "ltp", "current price", "market price"])), None)

    if sym_col is None or qty_col is None:
        return pd.DataFrame()

    out = pd.DataFrame()
    out["raw_name"] = df[sym_col].astype(str).str.strip()
    out["isin"] = df[isin_col].astype(str).str.strip() if isin_col else ""
    out["symbol"] = [resolve_ticker(r, i) for r, i in zip(out["raw_name"], out["isin"])]
    out["qty"] = pd.to_numeric(df[qty_col], errors="coerce").fillna(0)
    out["avg_price"] = pd.to_numeric(df[avg_col], errors="coerce").fillna(0) if avg_col else 0.0
    out["broker_cmp"] = pd.to_numeric(df[cmp_col], errors="coerce").fillna(np.nan) if cmp_col else np.nan

    out = out[(out["qty"] > 0) & (out["symbol"] != "")]
    out = out.groupby("symbol", as_index=False).agg({
        "raw_name": "first",
        "qty": "sum",
        "avg_price": "mean",
        "broker_cmp": "first",
    })
    return out


def compute_time_to_exit(row: pd.Series, quarters_df: pd.DataFrame) -> str:
    sym = row["symbol"]
    cap = str(row.get("cap_category", ""))
    verdict = str(row.get("verdict", ""))
    reasons = str(row.get("veto_reasons", ""))
    pe = row.get("pe")
    peg = row.get("peg")
    roe = row.get("roe")
    pat_g = row.get("pat_growth_yoy")
    sales_g = row.get("sales_growth_yoy")
    ocf_r = row.get("ocf_to_pat_ratio")

    if row.get("auto_asm_flag") == 1 or row.get("auto_hype_flag") == 1 or "Surveillance" in reasons or "Glamour" in reasons or "Optical" in reasons:
        return "🚨 EXIT IMMEDIATELY (Surveillance / Hype Trap — Ignore P&L)"

    q_sub = quarters_df[quarters_df["symbol"] == sym].sort_values("quarter_date", ascending=False)
    consec_pat_drop = False
    if len(q_sub) >= 3:
        pats = q_sub["pat_cr"].dropna().tolist()
        if len(pats) >= 3 and pats[0] < pats[1] < pats[2]:
            consec_pat_drop = True

    if (
        (pd.notna(sales_g) and sales_g < -5 and pd.notna(pat_g) and pat_g < -10)
        or (consec_pat_drop and pd.notna(roe) and roe < 10)
    ):
        return "🔴 EXIT NOW (Business Deteriorating — Don't Wait to Break Even)"

    if pd.notna(ocf_r) and ocf_r < 0.45 and cap != "Large-Cap":
        return "🟠 EXIT IN 1–2 TRANCHES (Weak Cash Flow Quality)"

    if (pd.notna(pe) and pe > 75 and (pd.isna(pat_g) or pat_g < 15)) or (pd.notna(peg) and peg > 3.5 and cap != "Large-Cap"):
        return "🟡 TRIM / EXIT ON RALLY (Extreme Valuation Stretch)"

    if cap == "Large-Cap" and "AVOID" in verdict:
        return "⏳ HOLD & WATCH NEXT 2 QUARTERS (Large-Cap; Review if Core Margin Drops)"

    if "STRONG BUY" in verdict or "ACCUMULATE" in verdict:
        return "🟢 NO EXIT — HOLD 3–5+ YRS (Exit Only if ROCE < 12% or 2 Weak Qtrs)"

    return "🟢 HOLD & REVIEW ANNUALLY (Exit if Sector Thesis Breaks)"


st.title("📈 Beginner Indian Stock & Portfolio Advisor")
st.caption(
    "Plain-English stock screener & portfolio analyzer: Filters out operator/hype traps, finds undervalued stocks in untouched sectors, and tells you why to buy or exit."
)

render_beginner_dictionary()

with st.sidebar:
    st.header("⚡ Instant Stock Lookup")
    quick_sym = st.text_input("Type any NSE Symbol (e.g., WIPRO, GROWW, ROSSARI)", placeholder="e.g. WIPRO")
    if st.button("Analyze & Add to Database"):
        if quick_sym.strip():
            with st.spinner(f"Auto-fetching financials & risk flags for {quick_sym.upper()}..."):
                conn = sqlite3.connect(DB_PATH)
                init_db(conn)
                ok = fetch_and_store_symbol(quick_sym, conn, fetch_nse_asm_symbols())
                conn.close()
                st.cache_data.clear()
            if ok:
                st.success(f"Added {quick_sym.upper()}!")
                st.rerun()
            else:
                st.error("Could not fetch symbol. Check the NSE ticker spelling.")

    st.divider()
    st.header("🛡️ Beginner Safety Filters")
    hide_vetoed = st.checkbox("Hide Surveillance / Hype Traps (Recommended)", value=True)
    only_actionable_tab1 = st.checkbox("Show Only 'Buy / Accumulate' on First Page", value=False)
    cap_filter = st.multiselect(
        "Market Capitalization",
        ["Large-Cap", "Mid-Cap", "Small-Cap"],
        default=["Large-Cap", "Mid-Cap", "Small-Cap"],
    )
    max_peg = st.slider("Max PEG Ratio (Lower = Safer Value)", 0.5, 5.0, 2.5, 0.1)
    min_score = st.slider("Minimum Quality Score (0–100)", 0, 90, 50, 5)

    st.divider()
    if st.button("🔄 Refresh All Database Stocks"):
        with st.spinner("Updating stocks.db with latest financials & quarterly data..."):
            refresh_database()
            st.cache_data.clear()
        st.success("Database refreshed!")
        st.rerun()

master_df, quarters_df = load_data()

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Top Buying Ideas (Ranked)",
    "💼 My Portfolio, P/E & Exit Rules",
    "🧭 Portfolio-Aware Investment Planner",
    "🔬 Stock & Quarterly Deep-Dive",
])

# --- TAB 1: REDESIGNED BEGINNER-FIRST BUYING IDEAS ---
with tab1:
    st.subheader("🎯 Where Should a Beginner Invest Right Now?")

    verdict_priority = {
        "STRONG BUY (Quality + Fair Value)": 1,
        "ACCUMULATE IN TRANCHES": 2,
        "WATCHLIST (Good Business, Expensive)": 3,
        "HOLD / NEUTRAL": 4,
        "AVOID (Weak Fundamentals)": 5,
        "AVOID (Risk / Surveillance Veto)": 6,
    }

    filtered = master_df[master_df["cap_category"].isin(cap_filter)].copy()
    filtered = filtered[filtered["score"] >= min_score]
    filtered = filtered[(filtered["peg"].isna()) | (filtered["peg"] <= max_peg)]
    if hide_vetoed:
        filtered = filtered[~filtered["verdict"].str.contains("AVOID", na=False)]
    if only_actionable_tab1:
        filtered = filtered[filtered["verdict"].str.contains("BUY|ACCUMULATE", na=False)]

    filtered["priority"] = filtered["verdict"].map(verdict_priority).fillna(9)
    filtered = filtered.sort_values(by=["priority", "upside_pct", "score"], ascending=[True, False, False]).copy()
    filtered["why_buy_now"] = filtered.apply(lambda r: build_why_buy_now(r), axis=1)

    c1, c2, c3 = st.columns(3)
    buy_count = int(master_df["verdict"].str.contains("BUY|ACCUMULATE", na=False).sum())
    watch_count = int(master_df["verdict"].str.contains("WATCHLIST", na=False).sum())
    trap_count = int(master_df["verdict"].str.contains("AVOID", na=False).sum())

    c1.metric("✅ Buy / Accumulate Now", f"{buy_count} Stocks", "Good quality + fair price")
    c2.metric("⏳ Good Business, Wait for Dip", f"{watch_count} Stocks", "Expensive right now")
    c3.metric("🚨 Blocked by Risk / Hype Veto", f"{trap_count} Stocks", "Hidden for your safety")

    top_buys = filtered[filtered["verdict"].str.contains("BUY|ACCUMULATE", na=False)].head(3)
    if not top_buys.empty:
        st.markdown("#### 🌟 Top Picks Ready to Buy / Accumulate Today")
        card_cols = st.columns(len(top_buys))
        for idx, (_, row) in enumerate(top_buys.iterrows()):
            with card_cols[idx]:
                st.success(f"**{row['name']} (`{row['symbol']}`)**")
                st.write(
                    f"**Price:** ₹{row['price']} | **Est. Fair Value:** ₹{row['fair_value']} "
                    f"(**+{row['upside_pct']}%** upside to fair value)"
                )
                st.write(f"**P/E:** {row['pe']}x *(₹{row['pe']} paid per ₹1 profit)* | **ROCE:** {row['roce']}%")
                st.caption(f"**Why Buy Now:** {row['why_buy_now']}")

    st.markdown("#### 📋 Full Screened List (Sorted by Action Signal & Fair Value Upside)")
    display_cols = [
        "verdict", "symbol", "name", "sector", "cap_category", "price", "fair_value",
        "upside_pct", "pe", "peg", "roce", "score", "why_buy_now"
    ]
    st.dataframe(
        filtered[display_cols].rename(columns={
            "verdict": "Action Signal",
            "symbol": "Symbol",
            "name": "Company",
            "sector": "Sector",
            "cap_category": "Cap Size",
            "price": "CMP (₹)",
            "fair_value": "Fair Value (₹)",
            "upside_pct": "Fair Value Upside %",
            "pe": "P/E (₹ paid/₹1 profit)",
            "peg": "PEG",
            "roce": "ROCE %",
            "score": "Score (/100)",
            "why_buy_now": "Why Buy / Wait Now (Plain English)",
        }),
        use_container_width=True,
        hide_index=True,
    )

# --- TAB 2: PORTFOLIO, WEIGHTED P/E & TIME TO EXIT ---
with tab2:
    st.subheader("💼 Upload Your Holdings: Portfolio P/E & Strict Exit Rules")
    st.write(
        "Upload your Groww, Zerodha, Upstox, or Angel One holdings file—Tab 3 will automatically exclude all sectors you already hold and find stocks with >30% Fair Value upside."
    )

    col_up, col_sample = st.columns([2, 1])
    uploaded_file = col_up.file_uploader("Upload Broker Holdings (.csv or .xlsx)", type=["csv", "xlsx"])
    use_sample = col_sample.checkbox("Use Sample Beginner Portfolio", value=(uploaded_file is None))

    port_df = pd.DataFrame()
    if uploaded_file is not None:
        port_df = read_uploaded_holdings(uploaded_file)
        if port_df.empty:
            st.error("Could not detect Stock Name/Symbol and Quantity columns in this file.")
    elif use_sample:
        port_df = pd.DataFrame({
            "symbol": ["TCS.NS", "HDFCBANK.NS", "ITC.NS", "TRENT.NS", "CUPID.NS"],
            "raw_name": ["TCS", "HDFC Bank", "ITC", "Trent", "Cupid"],
            "qty": [10, 25, 80, 3, 50],
            "avg_price": [3800.0, 1620.0, 440.0, 5200.0, 180.0],
            "broker_cmp": [np.nan] * 5,
        })

    if not port_df.empty:
        missing_syms = [s for s in port_df["symbol"] if s not in set(master_df["symbol"])]
        if missing_syms:
            with st.spinner(f"Auto-fetching live fundamentals for {', '.join(missing_syms)}..."):
                conn = sqlite3.connect(DB_PATH)
                init_db(conn)
                live_asm = fetch_nse_asm_symbols()
                for ms in missing_syms:
                    fetch_and_store_symbol(ms, conn, live_asm)
                conn.close()
                st.cache_data.clear()
                master_df, quarters_df = load_data()

        merged = pd.merge(port_df, master_df, on="symbol", how="left")
        merged["effective_price"] = merged["price"].fillna(merged["broker_cmp"]).fillna(merged["avg_price"])
        merged["current_value"] = merged["qty"] * merged["effective_price"]
        merged["invested_value"] = merged["qty"] * merged["avg_price"]
        merged["pnl"] = merged["current_value"] - merged["invested_value"]
        merged["weight_pct"] = (merged["current_value"] / merged["current_value"].sum()) * 100

        valid_pe = merged[(merged["pe"].notna()) & (merged["pe"] > 0)].copy()
        if not valid_pe.empty and valid_pe["current_value"].sum() > 0:
            lookthrough_earnings = (valid_pe["current_value"] / valid_pe["pe"]).sum()
            portfolio_pe = valid_pe["current_value"].sum() / lookthrough_earnings if lookthrough_earnings > 0 else np.nan
            simple_weighted_pe = np.average(valid_pe["pe"], weights=valid_pe["current_value"])
        else:
            portfolio_pe, simple_weighted_pe = np.nan, np.nan

        avg_port_score = np.average(merged["score"].fillna(50), weights=merged["current_value"])

        severe_mask = (merged["auto_asm_flag"] == 1) | (merged["auto_hype_flag"] == 1) | (
            (merged["cap_category"] != "Large-Cap") & merged["verdict"].str.contains("AVOID", na=False)
        )
        trap_exposure = merged[severe_mask]["weight_pct"].sum()

        sector_weights = (
            merged.fillna({"sector": "Other"})
            .groupby("sector")["weight_pct"]
            .sum()
            .to_dict()
        )
        held_sectors_set = set(merged["sector"].dropna().unique().tolist())

        st.session_state["portfolio_context"] = {
            "loaded": True,
            "total_value": float(merged["current_value"].sum()),
            "portfolio_pe": float(portfolio_pe) if pd.notna(portfolio_pe) else np.nan,
            "avg_score": float(avg_port_score),
            "held_symbols": set(merged["symbol"].tolist()),
            "held_sectors": held_sectors_set,
            "sector_weights": sector_weights,
            "overweight_sectors": [sec for sec, w in sector_weights.items() if w >= 18.0],
            "exit_flagged_symbols": merged[severe_mask]["symbol"].tolist(),
        }

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Portfolio Current Value", f"₹{merged['current_value'].sum():,.0f}", f"P&L: ₹{merged['pnl'].sum():,.0f}")
        p2.metric(
            "True Portfolio P/E (₹ paid/₹1 profit)",
            f"{portfolio_pe:.1f}x" if pd.notna(portfolio_pe) else "N/A",
            f"Simple Avg P/E: {simple_weighted_pe:.1f}x" if pd.notna(simple_weighted_pe) else "",
        )
        p3.metric("Portfolio Quality Score", f"{avg_port_score:.0f} / 100")
        p4.metric("Severe Trap / Small-Cap Risk", f"{trap_exposure:.1f}%", "Target: 0%")

        if pd.notna(portfolio_pe):
            if portfolio_pe <= 22:
                st.success(f"**Portfolio Valuation Verdict (P/E {portfolio_pe:.1f}x):** You are paying ₹{portfolio_pe:.1f} per ₹1 of portfolio profit—comfortably valued with a healthy margin of safety.")
            elif portfolio_pe <= 32:
                st.info(f"**Portfolio Valuation Verdict (P/E {portfolio_pe:.1f}x):** You are paying ₹{portfolio_pe:.1f} per ₹1 of portfolio profit—moderately priced (similar to Nifty 50). Add new money selectively.")
            else:
                st.warning(f"**Portfolio Valuation Verdict (P/E {portfolio_pe:.1f}x):** Expensive portfolio! High-P/E stocks are driving your valuation—prioritize value picks for fresh capital.")

        def portfolio_action(row):
            if row.get("auto_asm_flag") == 1 or row.get("auto_hype_flag") == 1:
                return "🚨 EXIT (Risk / Surveillance Veto)"
            if row["weight_pct"] > 22:
                return "⚖️ TRIM CONCENTRATION (>22%)"
            if "STRONG BUY" in str(row["verdict"]) or "ACCUMULATE" in str(row["verdict"]):
                return "✅ HOLD / ADD ON DIPS"
            return "⏸️ HOLD (Do Not Chase)"

        merged["portfolio_signal"] = merged.apply(portfolio_action, axis=1)
        merged["time_to_exit"] = merged.apply(lambda r: compute_time_to_exit(r, quarters_df), axis=1)
        merged["display_name"] = merged["name"].fillna(merged["raw_name"])

        st.dataframe(
            merged[[
                "symbol", "display_name", "sector", "qty", "current_value", "weight_pct",
                "pe", "peg", "score", "portfolio_signal", "time_to_exit", "veto_reasons"
            ]].rename(columns={
                "symbol": "Symbol",
                "display_name": "Company",
                "sector": "Sector",
                "qty": "Qty",
                "current_value": "Value (₹)",
                "weight_pct": "Weight %",
                "pe": "Stock P/E",
                "peg": "PEG",
                "score": "Score",
                "portfolio_signal": "Portfolio Action",
                "time_to_exit": "TimetoExit (Even if in Loss)",
                "veto_reasons": "Risk Audit",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Sector Allocation Breakdown")
        sec_df = merged.fillna({"sector": "Other"}).groupby("sector", as_index=False)["current_value"].sum().set_index("sector")
        st.bar_chart(sec_df)
    else:
        st.session_state["portfolio_context"] = {"loaded": False}

# --- TAB 3: PORTFOLIO-AWARE ANALYST QUESTIONNAIRE (>30% FAIR VALUE & UNTOUCHED SECTORS) ---
with tab3:
    st.subheader("🧭 Portfolio-Aware Stock Market Analyst Planner")

    p_ctx = st.session_state.get("portfolio_context", {"loaded": False})
    if p_ctx.get("loaded"):
        held_secs_list = sorted(list(p_ctx.get("held_sectors", set())))
        st.info(
            f"🔗 **Linked to Your Active Portfolio (₹{p_ctx['total_value']:,.0f} | True P/E: {p_ctx['portfolio_pe']:.1f}x):** "
            f"Automatically **excluding ALL sectors you already own** ({', '.join(held_secs_list)}) and filtering for stocks trading with **≥ 30% Fair Value Upside** so you don't have to wait for a dip."
        )
    else:
        st.warning(
            "💡 **Tip:** Upload your broker holdings in **Tab 2** first so this planner can exclude all your existing sectors and tailor picks around your current portfolio."
        )

    q1, q2 = st.columns(2)
    with q1:
        fresh_amount = st.number_input("1. How much fresh capital do you plan to invest (₹)?", min_value=5000, value=100000, step=5000)
        horizon = st.selectbox(
            "2. What is your true holding horizon for this money?",
            ["Less than 1 year (Short-term)", "1 to 3 years (Medium-term)", "5+ years (Long-term wealth building)"],
            index=2,
        )
        drawdown_tol = st.selectbox(
            "3. If your stocks fall 20% in a market correction, what will you do?",
            ["Panic and sell to stop losses", "Feel uneasy and stop investing", "Stay calm and buy more at lower prices"],
            index=1,
        )
    with q2:
        goal = st.selectbox(
            "4. Primary goal for this investment?",
            ["Capital protection + steady dividends", "Balanced compounding (beats inflation safely)", "Aggressive growth (accepting high volatility)"],
            index=1,
        )
        emergency_fund = st.radio(
            "5. Do you already have 6 months of expenses in FD/Liquid funds & health insurance?",
            ["Yes, fully covered", "Partially covered", "No, this is my only savings"],
            index=0,
        )
        deploy_style = st.radio(
            "6. How do you prefer to deploy this money?",
            ["Staggered in 3 monthly tranches (SIP-style)", "Lump sum on dips"],
            index=0,
        )

    c_filt1, c_filt2 = st.columns(2)
    min_fair_upside = c_filt1.slider(
        "Minimum Fair Value Upside % (Default: ≥ 30% below Fair Price)",
        min_value=0,
        max_value=80,
        value=30,
        step=5,
    )
    exclude_all_held_sectors = c_filt2.checkbox(
        "Strictly Exclude ALL Sectors Already in My Portfolio",
        value=True,
    )

    if st.button("🔎 Scan Wider NSE Universe for More ≥30% Fair-Value Stocks"):
        missing_bonus = [s for s in BONUS_DISCOVERY_SYMBOLS if s not in set(master_df["symbol"])]
        if missing_bonus:
            with st.spinner(f"Fetching {len(missing_bonus)} additional NSE stocks across untouched sectors (FMCG, Pharma, Power, Auto, Metals)..."):
                conn = sqlite3.connect(DB_PATH)
                init_db(conn)
                live_asm = fetch_nse_asm_symbols()
                for sym in missing_bonus:
                    try:
                        fetch_and_store_symbol(sym, conn, live_asm)
                    except Exception:
                        pass
                conn.close()
                st.cache_data.clear()
            st.success("Expanded database with untouched sectors!")
            st.rerun()
        else:
            st.info("All 22 bonus sector leaders are already loaded in your database!")

    st.divider()
    if emergency_fund == "No, this is my only savings" or horizon == "Less than 1 year (Short-term)":
        st.error(
            "🛑 **Analyst Recommendation: Do NOT put this money into stocks right now.** "
            "Money needed within 12 months or without an emergency fund belongs in a Liquid Mutual Fund or Bank FD."
        )
    else:
        if drawdown_tol == "Panic and sell to stop losses" or goal == "Capital protection + steady dividends":
            rec_caps = ["Large-Cap"]
            alloc_note = "100% Large-Cap leaders (highest stability, lowest operator risk)"
        elif drawdown_tol == "Feel uneasy and stop investing" or goal == "Balanced compounding (beats inflation safely)":
            rec_caps = ["Large-Cap", "Mid-Cap"]
            alloc_note = "70% Large-Cap + 30% Quality Mid-Cap"
        else:
            rec_caps = ["Large-Cap", "Mid-Cap", "Small-Cap"]
            alloc_note = "50% Large-Cap + 30% Mid-Cap + max 20% vetted Small-Cap (max 4% per small-cap)"

        candidates = master_df[
            (master_df["cap_category"].isin(rec_caps))
            & (~master_df["verdict"].str.contains("AVOID", na=False))
            & (master_df["score"] >= 55)
            & (master_df["upside_pct"].notna())
            & (master_df["upside_pct"] >= min_fair_upside)
        ].copy()

        if p_ctx.get("loaded"):
            held_syms = p_ctx.get("held_symbols", set())
            held_secs = p_ctx.get("held_sectors", set())
            candidates = candidates[~candidates["symbol"].isin(held_syms)].copy()
            if exclude_all_held_sectors and held_secs:
                candidates = candidates[~candidates["sector"].isin(held_secs)].copy()

        candidates = candidates.sort_values(by=["upside_pct", "score"], ascending=[False, False]).head(5).copy()

        st.success(f"✅ **Recommended Allocation Blueprint:** {alloc_note} | **Deployment:** {deploy_style}")
        if not candidates.empty:
            per_stock = fresh_amount / len(candidates)
            candidates["suggested_allocation_rs"] = round(per_stock, 0)
            candidates["tranche_1_rs"] = round(per_stock / 3, 0) if "3 monthly" in deploy_style else round(per_stock, 0)
            candidates["why_buy_now"] = candidates.apply(lambda r: build_why_buy_now(r, p_ctx), axis=1)

            st.markdown(
                f"#### Top {len(candidates)} Actionable Picks in Untouched Sectors with ≥ {min_fair_upside}% Fair Value Upside"
            )
            st.dataframe(
                candidates[[
                    "symbol", "name", "sector", "cap_category", "price", "fair_value",
                    "upside_pct", "pe", "score", "suggested_allocation_rs", "tranche_1_rs", "why_buy_now"
                ]].rename(columns={
                    "symbol": "Symbol",
                    "name": "Company",
                    "sector": "New Untouched Sector",
                    "cap_category": "Cap Bucket",
                    "price": "CMP (₹)",
                    "fair_value": "Est. Fair Value (₹)",
                    "upside_pct": "Fair Value Upside %",
                    "pe": "P/E",
                    "score": "Score",
                    "suggested_allocation_rs": "Total Target (₹)",
                    "tranche_1_rs": "Buy Today / Tranche 1 (₹)",
                    "why_buy_now": "Why Invest Now (Ready to Buy Today — No Dip Needed)",
                }),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.warning(
                f"Only a few stocks in the starter list are in untouched sectors with ≥ {min_fair_upside}% Fair Value upside. "
                "Click **'🔎 Scan Wider NSE Universe for More ≥30% Fair-Value Stocks'** right above to pull 22 more NSE leaders across FMCG, Pharma, Power, Auto, and Metals—or lower the Fair Value Upside slider slightly."
            )

# --- TAB 4: INDIVIDUAL STOCK & QUARTERLY BREAKDOWN ---
with tab4:
    selected_sym = st.selectbox(
        "Select a Stock to Inspect Quarterly Numbers & Risk Flags",
        master_df["symbol"].tolist(),
        format_func=lambda s: f"{s} — {master_df.loc[master_df['symbol'] == s, 'name'].values[0]}",
    )
    stk = master_df[master_df["symbol"] == selected_sym].iloc[0]

    st.markdown(f"### {stk['name']} (`{stk['symbol']}`) — **{stk['verdict']}**")
    if "AVOID" in str(stk["verdict"]):
        st.error(f"🚨 **Hard Veto Triggered:** {stk['veto_reasons']}")
    elif "BUY" in str(stk["verdict"]) or "ACCUMULATE" in str(stk["verdict"]):
        st.success(f"✅ **Why Buy Now:** {build_why_buy_now(stk)}")
    else:
        st.warning(f"⚠️ **Valuation / Watchlist Note:** {build_why_buy_now(stk)}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Overall Score", f"{stk['score']} / 100")
    m2.metric("CMP vs Fair Value", f"₹{stk['price']}", f"{stk['upside_pct']}% upside")
    m3.metric("P/E (₹ paid/₹1 profit)", f"{stk['pe']}x", f"PEG: {stk['peg']}")
    m4.metric("ROCE / ROE (Profit/₹100)", f"{stk['roce']}%", f"ROE: {stk['roe']}%")
    m5.metric("FII + DII Holding", f"{stk['fii_dii_pct']}%", stk["cap_category"])

    st.info(f"**Auto-Detected Regulator ({stk['regulator']}):** {stk['notes']}")

    st.markdown("#### 📊 Quarterly Financial Performance (`stocks.db`)")
    st.caption(
        "Tracks **Sales, EBITDA, PAT, Net Profit Margin, and OnetimeCash** across recent quarters so you can spot one-off profit spikes."
    )
    q_sub = quarters_df[quarters_df["symbol"] == selected_sym].copy()
    if not q_sub.empty:
        st.dataframe(
            q_sub[[
                "quarter_date", "sales_cr", "ebitda_cr", "pat_cr",
                "net_profit_margin_pct", "onetime_cash_cr", "onetime_to_pat_pct"
            ]].rename(columns={
                "quarter_date": "Quarter",
                "sales_cr": "Sales (₹ Cr)",
                "ebitda_cr": "EBITDA (₹ Cr)",
                "pat_cr": "PAT (₹ Cr)",
                "net_profit_margin_pct": "Net Profit Margin %",
                "onetime_cash_cr": "OnetimeCash / Other Inc (₹ Cr)",
                "onetime_to_pat_pct": "Onetime % of PAT",
            }),
            use_container_width=True,
            hide_index=True,
        )
        chart_df = q_sub.sort_values("quarter_date").set_index("quarter_date")[["sales_cr", "ebitda_cr", "pat_cr"]]
        st.bar_chart(chart_df)
    else:
        st.warning("No quarterly statement rows found for this ticker.")
