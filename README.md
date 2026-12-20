# Beginner-Friendly Indian Stock & Portfolio Advisor (NSE)

A self-updating Streamlit app built on an 8-part Indian equity checklist—requiring **zero manual edits** to CSV flags.

## What's Automated Out of the Box
1. **Auto-Regulator & Risk Flagging (`update_data.py`):** Automatically maps sectors to RBI, SEBI, IRDAI, TRAI, CDSCO, etc., checks live NSE ASM surveillance lists, detects abnormal circuit-like price spikes (Cupid-type traps), and flags optical split/bonus frequency or glamour PR keywords (Kapston-type hype).
2. **Quarterly Quality Database (`stocks.db`):** Stores quarterly **Sales, EBITDA, PAT, NetProfitMargin, and OnetimeCash** so beginners can verify whether profits come from core business operations.
3. **Portfolio & True Portfolio P/E Analyzer:** Upload any Zerodha/Groww/Upstox holdings file (or use the built-in sample) to compute your **earnings-weighted Portfolio P/E**, sector concentration, and stock-level Hold/Trim/Exit actions.
4. **Analyst Pre-Investment Questionnaire:** Walks beginners through horizon, emergency-fund readiness, drawdown tolerance, and tranche sizing before suggesting stocks.
5. **Instant Ticker Lookup:** Type any NSE symbol in the sidebar to auto-fetch and score it on demand.

## Quick Deploy to Streamlit Community Cloud
1. Unzip and push all files to a public GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io), select your repo, and choose **`streamlit_app.py`**.
3. Click **Deploy**—`stocks.db` builds automatically on first launch.
