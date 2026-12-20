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

# ISIN & Company Name -> NSE Ticker mapping for Groww / Zerodha / Upstox statements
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

    # Fallback: take first alphanumeric token if it looks like a short NSE symbol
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


def read_uploaded_holdings(uploaded_file) -> pd.DataFrame:
    """
    Handles Groww, Zerodha, Upstox, and Angel One holdings files—including files
    with 8-15 metadata/summary rows above the real table header.
    """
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


st.title("📈 Beginner Indian Stock & Portfolio Advisor")
st.caption(
    "Zero manual maintenance: Auto-detects NSE regulators, surveillance traps, management hype, quarterly cash quality, and portfolio P/E health."
)

# Sidebar Controls & Instant Single-Stock Auto-Analyzer
with st.sidebar:
    st.header("⚡ Instant Stock Lookup")
    quick_sym = st.text_input("Type any NSE Symbol (e.g., WIPRO, GROWW, ROSSARI)", placeholder="e.g. GROWW")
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

filtered = master_df[master_df["cap_category"].isin(cap_filter)].copy()
filtered = filtered[filtered["score"] >= min_score]
filtered = filtered[(filtered["peg"].isna()) | (filtered["peg"] <= max_peg)]
if hide_vetoed:
    filtered = filtered[~filtered["verdict"].str.contains("AVOID", na=False)]

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Top Buying Ideas",
    "💼 My Portfolio & Current P/E Analyzer",
    "🧭 Analyst Investment Planner",
    "🔬 Stock & Quarterly Deep-Dive",
])

# --- TAB 1: BEGINNER BUYING SUGGESTIONS ---
with tab1:
    st.subheader("Beginner-Safe Buying Candidates")
    c1, c2, c3 = st.columns(3)
    buy_count = int(master_df["verdict"].str.contains("BUY|ACCUMULATE", na=False).sum())
    watch_count = int(master_df["verdict"].str.contains("WATCHLIST", na=False).sum())
    trap_count = int(master_df["verdict"].str.contains("AVOID", na=False).sum())

    c1.metric("Actionable Buy / Accumulate", f"{buy_count} Stocks")
    c2.metric("Good Business, Wait for Dip", f"{watch_count} Stocks")
    c3.metric("Blocked by Risk / Hype Veto", f"{trap_count} Stocks")

    display_cols = [
        "symbol", "name", "sector", "regulator", "cap_category", "price", "fair_value",
        "upside_pct", "score", "verdict", "pe", "peg", "roce", "fii_dii_pct", "veto_reasons"
    ]
    st.dataframe(
        filtered[display_cols].rename(columns={
            "symbol": "Symbol",
            "name": "Company",
            "sector": "Sector",
            "regulator": "Auto-Regulator",
            "cap_category": "Cap Size",
            "price": "CMP (₹)",
            "fair_value": "Est. Fair Value (₹)",
            "upside_pct": "Margin of Safety %",
            "score": "Score (/100)",
            "verdict": "Action Signal",
            "pe": "P/E",
            "peg": "PEG",
            "roce": "ROCE %",
            "fii_dii_pct": "FII+DII %",
            "veto_reasons": "Auto Risk Check",
        }),
        use_container_width=True,
        hide_index=True,
    )

# --- TAB 2: PORTFOLIO & WEIGHTED PORTFOLIO P/E ANALYZER ---
with tab2:
    st.subheader("💼 Upload Your Holdings & Check Your Portfolio's Current P/E")
    st.write(
        "Supports Groww, Zerodha, Upstox, and Angel One holdings statements (`.xlsx` or `.csv`)—even with summary headers at the top."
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
        trap_exposure = merged[merged["verdict"].str.contains("AVOID", na=False)]["weight_pct"].sum()

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Portfolio Current Value", f"₹{merged['current_value'].sum():,.0f}", f"P&L: ₹{merged['pnl'].sum():,.0f}")
        p2.metric(
            "True Portfolio P/E (Earnings-Weighted)",
            f"{portfolio_pe:.1f}x" if pd.notna(portfolio_pe) else "N/A",
            f"Simple Avg P/E: {simple_weighted_pe:.1f}x" if pd.notna(simple_weighted_pe) else "",
        )
        p3.metric("Portfolio Quality Score", f"{avg_port_score:.0f} / 100")
        p4.metric("High-Risk / Vetoed Exposure", f"{trap_exposure:.1f}%", "Target: 0%")

        if pd.notna(portfolio_pe):
            if portfolio_pe <= 22:
                st.success(f"**Portfolio Valuation Verdict (P/E {portfolio_pe:.1f}x):** Comfortably valued with a healthy margin of safety.")
            elif portfolio_pe <= 32:
                st.info(f"**Portfolio Valuation Verdict (P/E {portfolio_pe:.1f}x):** Moderately priced (comparable to Nifty 50 / quality growth). Add new money selectively.")
            else:
                st.warning(f"**Portfolio Valuation Verdict (P/E {portfolio_pe:.1f}x):** Expensive portfolio! High-P/E stocks are driving your valuation—prioritize value/GARP picks for fresh capital.")

        def portfolio_action(row):
            if "AVOID" in str(row["verdict"]):
                return "🚨 REVIEW / HIGH P/E VETO"
            if row["weight_pct"] > 25:
                return "⚖️ TRIM CONCENTRATION (>25%)"
            if "STRONG BUY" in str(row["verdict"]) or "ACCUMULATE" in str(row["verdict"]):
                return "✅ HOLD / ADD ON DIPS"
            return "⏸️ HOLD (Do Not Chase)"

        merged["portfolio_signal"] = merged.apply(portfolio_action, axis=1)
        merged["display_name"] = merged["name"].fillna(merged["raw_name"])

        st.dataframe(
            merged[[
                "symbol", "display_name", "sector", "qty", "current_value", "weight_pct",
                "pe", "peg", "score", "portfolio_signal", "veto_reasons"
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
                "veto_reasons": "Risk Audit",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Sector Allocation Breakdown")
        sec_df = merged.fillna({"sector": "Other"}).groupby("sector", as_index=False)["current_value"].sum().set_index("sector")
        st.bar_chart(sec_df)

# --- TAB 3: ANALYST QUESTIONNAIRE FOR FRESH CAPITAL ---
with tab3:
    st.subheader("🧭 Stock Market Analyst Pre-Investment Questionnaire")
    st.write("Answer the exact 6 questions a professional equity advisor asks before deploying fresh money:")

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
            & (master_df["score"] >= 60)
        ].head(5).copy()

        st.success(f"✅ **Recommended Allocation Blueprint:** {alloc_note} | **Deployment:** {deploy_style}")
        if not candidates.empty:
            per_stock = fresh_amount / len(candidates)
            candidates["suggested_allocation_rs"] = round(per_stock, 0)
            candidates["tranche_1_rs"] = round(per_stock / 3, 0) if "3 monthly" in deploy_style else round(per_stock, 0)
            st.markdown(f"#### Top {len(candidates)} Matched Stocks for Your ₹{fresh_amount:,.0f} Plan")
            st.dataframe(
                candidates[[
                    "symbol", "name", "cap_category", "price", "score", "verdict",
                    "suggested_allocation_rs", "tranche_1_rs"
                ]].rename(columns={
                    "symbol": "Symbol",
                    "name": "Company",
                    "cap_category": "Cap Bucket",
                    "price": "CMP (₹)",
                    "score": "Score",
                    "verdict": "Signal",
                    "suggested_allocation_rs": "Total Target (₹)",
                    "tranche_1_rs": "Buy Today / Tranche 1 (₹)",
                }),
                use_container_width=True,
                hide_index=True,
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
        st.success(f"✅ **Passes All 8 Checks:** {stk['veto_reasons']}")
    else:
        st.warning(f"⚠️ **Valuation / Watchlist Note:** {stk['veto_reasons']}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Overall Score", f"{stk['score']} / 100")
    m2.metric("CMP vs Fair Value", f"₹{stk['price']}", f"{stk['upside_pct']}% upside")
    m3.metric("P/E & PEG", f"{stk['pe']}x", f"PEG: {stk['peg']}")
    m4.metric("ROCE / ROE", f"{stk['roce']}%", f"ROE: {stk['roe']}%")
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
