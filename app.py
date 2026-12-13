"""
NQMDE — Nifty Quantitative Market Discovery Engine
Streamlit research app. No trading signals by design.
"""

import os
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import httpx
import psycopg2
from streamlit_autorefresh import st_autorefresh

# ===========================================================================
# CONFIG
# ===========================================================================
UPSTOX_ACCESS_TOKEN = (
    "eyJ0eXAiOiJKV1QiLCJrZXlfaWQiOiJza192MS4wIiwiYWxnIjoiSFMyNTYifQ."
    "eyJzdWIiOiIxMDM2NjciLCJqdGkiOiI2OWQyMzJlMWNjZDUyZDRjZDQzMzc5NjYiLCJpc011bHRpQ2xpZW50IjpmYWxzZSwiaXNQbHVzUGxhbiI6ZmFsc2UsImlzRXh0ZW5kZWQiOnRydWUsImlhdCI6MTc3NTM4MzI2NSwiaXNzIjoidWRhcGktZ2F0ZXdheS1zZXJ2aWNlIiwiZXhwIjoxODA2OTYyNDAwfQ."
    "VFRZ5NP87NM1Vyn4-bCB2FAvanu4wsueNHo_POQtPv8"
)
UPSTOX_ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", UPSTOX_ACCESS_TOKEN).replace("Bearer ", "").strip()

IST = ZoneInfo("Asia/Kolkata")
COLLECT_INTERVAL_SEC = 5
MARKET_OPEN = (9, 15)
MARKET_CLOSE = (15, 30)

UPSTOX_BASE = "https://api.upstox.com/v2"
NIFTY_INDEX_KEY = "NSE_INDEX|Nifty 50"

# --- DATABASE CONNECTION ---
try:
    DB_URL = st.secrets["DB_URL"]
except Exception:
    DB_URL = "postgresql://postgres.xfwqjnzrdlkfoyrjwypf:Q5L6d6zVfg1nZkj8@aws-1-ap-south-1.pooler.supabase.com:5432/postgres?sslmode=require"

st.set_page_config(page_title="NQMDE", page_icon="🔬", layout="wide")

# ===========================================================================
# DATABASE (PostgreSQL)
# ===========================================================================
SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_snapshots (
    id SERIAL PRIMARY KEY, ts_ist TEXT NOT NULL,
    source TEXT, payload_json TEXT
);
CREATE TABLE IF NOT EXISTS spot_snapshots (
    id SERIAL PRIMARY KEY, ts_ist TEXT NOT NULL UNIQUE,
    ltp REAL, open REAL, high REAL, low REAL, close REAL, source TEXT
);
CREATE TABLE IF NOT EXISTS futures_snapshots (
    id SERIAL PRIMARY KEY, ts_ist TEXT NOT NULL UNIQUE,
    ltp REAL, oi REAL, oi_change REAL, volume REAL, basis REAL, source TEXT
);
CREATE TABLE IF NOT EXISTS option_chain_snapshots (
    id SERIAL PRIMARY KEY, ts_ist TEXT NOT NULL,
    expiry TEXT, strike REAL, option_type TEXT,
    ltp REAL, oi REAL, oi_change REAL, volume REAL, iv REAL, source TEXT
);
CREATE TABLE IF NOT EXISTS msoie_results (
    id SERIAL PRIMARY KEY, ts_ist TEXT NOT NULL,
    threshold REAL, gap_value REAL,
    ce_buildup_strikes INTEGER, pe_buildup_strikes INTEGER, details_json TEXT
);
CREATE TABLE IF NOT EXISTS research_runs (
    id SERIAL PRIMARY KEY, ts_ist TEXT NOT NULL,
    name TEXT, params_json TEXT, results_json TEXT
);
CREATE TABLE IF NOT EXISTS prediction_outcomes (
    id SERIAL PRIMARY KEY, ts_ist TEXT NOT NULL,
    model TEXT, prediction_json TEXT, actual_json TEXT
);
CREATE TABLE IF NOT EXISTS collection_errors (
    id SERIAL PRIMARY KEY, ts_ist TEXT NOT NULL, error TEXT
);
"""

def get_db():
    return psycopg2.connect(DB_URL)

@st.cache_resource
def init_db():
    try:
        conn = get_db()
        with conn.cursor() as cur:
            cur.execute(SCHEMA)
        conn.commit()
        conn.close()
        return True, None
    except Exception as e:
        return False, str(e)

db_ok, db_err = init_db()
if not db_ok:
    st.error(f"⚠️ **Database connection failed!** Please check your Streamlit Secrets.\n\nError details: `{db_err}`")
    st.stop()

def db_write(sql, params=()):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
        conn.commit()
    except Exception as e:
        conn.rollback()
        print(f"Write error: {e}")
        raise e
    finally:
        conn.close()

def db_read_df(sql, params=()):
    conn = get_db()
    try:
        return pd.read_sql_query(sql, conn, params=params)
    except Exception as e:
        print(f"Read error: {e}")
        return pd.DataFrame()
    finally:
        conn.close()

def clear_all_data():
    """Truncates all tables and resets IDs to 1."""
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                TRUNCATE TABLE 
                    raw_snapshots, 
                    spot_snapshots, 
                    futures_snapshots, 
                    option_chain_snapshots, 
                    msoie_results, 
                    research_runs, 
                    prediction_outcomes, 
                    collection_errors 
                RESTART IDENTITY CASCADE;
            """)
        conn.commit()
        return True, None
    except Exception as e:
        conn.rollback()
        return False, str(e)
    finally:
        conn.close()

# ===========================================================================
# MARKET HOURS
# ===========================================================================
def is_market_open(now=None):
    now = now or datetime.now(IST)
    if now.weekday() >= 5:
        return False
    o = now.replace(hour=MARKET_OPEN[0], minute=MARKET_OPEN[1], second=0, microsecond=0)
    c = now.replace(hour=MARKET_CLOSE[0], minute=MARKET_CLOSE[1], second=0, microsecond=0)
    return o <= now <= c

# ===========================================================================
# UPSTOX API (Lightweight endpoints)
# ===========================================================================
def _headers():
    return {"Accept": "application/json",
            "Authorization": f"Bearer {UPSTOX_ACCESS_TOKEN}"}

def _get(url, params=None, timeout=15):
    r = httpx.get(url, headers=_headers(), params=params, timeout=timeout)
    r.raise_for_status()
    body = r.json()
    if body.get("status") != "success":
        raise RuntimeError(f"Upstox error: {body}")
    return body

@st.cache_data(ttl=1800, show_spinner="Fetching nearest expiry...")
def get_nearest_expiry():
    try:
        r = httpx.get(
            f"{UPSTOX_BASE}/option/contract",
            params={'instrument_key': NIFTY_INDEX_KEY},
            headers=_headers(),
            timeout=10
        )
        d = r.json()
        expiries = sorted({c.get('expiry') for c in (d.get('data') or []) if c.get('expiry')})
        today_str = datetime.now(IST).strftime('%Y-%m-%d')
        upcoming = [e for e in expiries if e >= today_str]
        if upcoming:
            return upcoming[0]
    except Exception as e:
        print("Expiry fetch error:", e)
    return None

def fetch_spot_live():
    body = _get(f"{UPSTOX_BASE}/market-quote/quotes", {"instrument_key": NIFTY_INDEX_KEY})
    key = next(iter(body["data"]))
    q = body["data"][key]
    ohlc = q.get("ohlc", {}) or {}
    return {
        "ltp": float(q.get("last_price") or 0),
        "open": float(ohlc.get("open") or 0),
        "high": float(ohlc.get("high") or 0),
        "low": float(ohlc.get("low") or 0),
        "close": float(ohlc.get("close") or 0),
    }

def fetch_futures_live():
    url = f"{UPSTOX_BASE}/market/smartlist/futures"
    params = {'asset_type': 'INDEX', 'category': 'TOP_TRADED', 'page_number': 1, 'page_size': 20}
    r = httpx.get(url, headers=_headers(), params=params, timeout=10)
    body = r.json()
    if body.get("status") != "success":
        return None
    smartlist = body.get("data", {}).get("smartlist", [])
    for item in smartlist:
        symbol = str(item.get("trading_symbol", "")).upper()
        if "NIFTY" in symbol and "BANK" not in symbol:
            return {
                "ltp": float(item.get("price", {}).get("last_price", 0)),
                "oi": float(item.get("metric", {}).get("current", 0)),
                "oi_change": float(item.get("metric", {}).get("change_abs", 0)),
                "volume": float(item.get("volume", 0))
            }
    return None
    
def fetch_option_chain_live(expiry_date):
    body = _get(f"{UPSTOX_BASE}/option/chain",
                {"instrument_key": NIFTY_INDEX_KEY, "expiry_date": expiry_date},
                timeout=20)
    rows = []
    for item in body.get("data", []):
        strike = item.get("strike_price")
        for side, key in (("CE", "call_options"), ("PE", "put_options")):
            blk = item.get(key) or {}
            md = blk.get("market_data") or {}
            gk = blk.get("option_greeks") or {}
            oi = float(md.get("oi") or 0)
            prev_oi = float(md.get("prev_oi") or 0)
            rows.append({
                "expiry": expiry_date, "strike": float(strike),
                "option_type": side,
                "ltp": float(md.get("ltp") or 0),
                "oi": oi,
                "oi_change": oi - prev_oi if prev_oi else 0.0,
                "volume": float(md.get("volume") or 0),
                "iv": float(gk.get("iv") or 0),
            })
    return rows

def fetch_change_oi_live(expiry, date):
    url = f"{UPSTOX_BASE}/market/change-oi"
    params = {'instrument_key': NIFTY_INDEX_KEY, 'expiry': expiry, 'date': date, 'interval': 2}
    r = httpx.get(url, headers=_headers(), params=params, timeout=10)
    body = r.json()
    if body.get("status") != "success":
        return {}, {}
    items = body.get("data", {}).get("call_put_oi_data_list", [])
    ce_map, pe_map = {}, {}
    for it in items:
        s = float(it["strike_price"])
        ce_map[s] = float(it.get("call_change_oi", it.get("call_oi", 0)) or 0)
        pe_map[s] = float(it.get("put_change_oi", it.get("put_oi", 0)) or 0)
    return ce_map, pe_map

# ===========================================================================
# COLLECTOR
# ===========================================================================
def _write_snapshot(ts, spot, fut, chain, source):
    db_write(
        "INSERT INTO spot_snapshots (ts_ist,ltp,open,high,low,close,source) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (ts_ist) DO NOTHING",
        (ts, spot["ltp"], spot["open"], spot["high"], spot["low"], spot["close"], source),
    )
    db_write(
        "INSERT INTO futures_snapshots (ts_ist,ltp,oi,oi_change,volume,basis,source) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (ts_ist) DO NOTHING",
        (ts, fut["ltp"], fut["oi"], fut.get("oi_change", 0.0),
         fut["volume"], fut.get("basis", 0.0), source),
    )
    for r in chain:
        db_write(
            "INSERT INTO option_chain_snapshots "
            "(ts_ist,expiry,strike,option_type,ltp,oi,oi_change,volume,iv,source) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (ts, r["expiry"], r["strike"], r["option_type"],
             r["ltp"], r["oi"], r["oi_change"], r["volume"], r["iv"], source),
        )
    db_write("INSERT INTO raw_snapshots (ts_ist,source,payload_json) VALUES (%s,%s,%s)",
             (ts, source, json.dumps({"spot": spot, "fut": fut, "n_options": len(chain)})))

def collect_one_snapshot():
    ts = datetime.now(IST).isoformat()
    
    try:
        # 1. Fetch Spot
        spot = fetch_spot_live()
        
        # 2. Fetch Futures
        fut = fetch_futures_live()
        if not fut:
            raise RuntimeError("Could not find Nifty futures in smartlist. Market may be closed or feed delayed.")
        fut["basis"] = round(fut["ltp"] - spot["ltp"], 2)
        
        # 3. Fetch Options
        expiry = get_nearest_expiry()
        if not expiry:
            raise RuntimeError("Could not find nearest expiry.")
            
        chain = fetch_option_chain_live(expiry)
        if not chain:
            raise RuntimeError("Option chain empty.")
            
        ce_map, pe_map = fetch_change_oi_live(expiry, datetime.now(IST).strftime('%Y-%m-%d'))
        for r in chain:
            s = r["strike"]
            if r["option_type"] == "CE":
                r["oi_change"] = ce_map.get(s, r["oi_change"])
            else:
                r["oi_change"] = pe_map.get(s, r["oi_change"])
                
    except Exception as e:
        err_msg = str(e)
        db_write("INSERT INTO collection_errors (ts_ist,error) VALUES (%s,%s)", (ts, err_msg))
        return False, ts, "live", err_msg

    # If we reach here, ALL live fetches succeeded.
    try:
        _write_snapshot(ts, spot, fut, chain, "live")
        compute_msoie(ts)
        return True, ts, "live", None
    except Exception as e:
        return False, ts, "live", f"Database write failed: {e}"

# ===========================================================================
# MSOIE
# ===========================================================================
def compute_msoie(ts, threshold_pct=0.40):
    df = db_read_df("SELECT * FROM option_chain_snapshots WHERE ts_ist = %s", (ts,))
    if df.empty:
        return
    ce, pe = df[df.option_type == "CE"], df[df.option_type == "PE"]
    if ce.empty or pe.empty:
        return
    ce = ce.assign(abs_chg=ce.oi_change.abs())
    pe = pe.assign(abs_chg=pe.oi_change.abs())
    ce_max, pe_max = ce.abs_chg.max(), pe.abs_chg.max()
    ce_hot = ce[ce.abs_chg >= threshold_pct * ce_max] if ce_max > 0 else ce.iloc[0:0]
    pe_hot = pe[pe.abs_chg >= threshold_pct * pe_max] if pe_max > 0 else pe.iloc[0:0]
    gap = float(pe_hot.oi_change.sum() - ce_hot.oi_change.sum())
    details = {
        "ce_strikes": ce_hot[["strike", "oi_change"]].to_dict("records"),
        "pe_strikes": pe_hot[["strike", "oi_change"]].to_dict("records"),
    }
    db_write(
        "INSERT INTO msoie_results (ts_ist,threshold,gap_value,ce_buildup_strikes,pe_buildup_strikes,details_json) "
        "VALUES (%s,%s,%s,%s,%s,%s)",
        (ts, threshold_pct, gap, len(ce_hot), len(pe_hot), json.dumps(details)),
    )

# ===========================================================================
# HELPERS
# ===========================================================================
def forward_return(series, horizon_min, freq_sec=5):
    steps = max(1, int(horizon_min * 60 / freq_sec))
    return np.log(series.astype(float).shift(-steps) / series.astype(float))

def page_header(title, subtitle):
    st.markdown(f"## {title}")
    st.caption(subtitle)
    st.markdown("---")

# ===========================================================================
# PAGE 1 — LIVE MARKET
# ===========================================================================
def page_live_market():
    page_header("📈 Live Nifty Market",
                "Live spot + futures. Raw snapshots only. No signals.")
    
    exp = get_nearest_expiry()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Status")
        st.write(f"**Token set:** {'✅' if UPSTOX_ACCESS_TOKEN else '❌'}")
        st.write(f"**Market open:** {'Yes' if is_market_open() else 'No'}")
        st.write(f"**Now (IST):** {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')}")
        if exp:
            st.success(f"Expiry discovered — `{exp}`")
        else:
            st.error("Expiry discovery failed — check token / network.")
    with c2:
        st.subheader("Collection")
        auto = st.toggle("Auto-collect every 5s", value=False)
        if auto:
            st_autorefresh(interval=COLLECT_INTERVAL_SEC * 1000, key="live_auto")
        if st.button("Collect 1 snapshot now", type="primary"):
            with st.spinner("Collecting…"):
                ok, info, source, err = collect_one_snapshot()
            if ok:
                st.success(f"Live snapshot written at {info}")
            else:
                st.error(f"Failed to fetch live data. Nothing saved.\n\nReason: `{err}`")

    st.subheader("Latest spot snapshot")
    df = db_read_df("SELECT ts_ist,ltp,open,high,low,close,source "
                    "FROM spot_snapshots ORDER BY id DESC LIMIT 1")
    if not df.empty:
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No snapshots yet. Click **Collect 1 snapshot now**.")

    st.subheader("Latest futures snapshot")
    df = db_read_df("SELECT * FROM futures_snapshots ORDER BY id DESC LIMIT 1")
    if not df.empty:
        st.dataframe(df, use_container_width=True)

    st.subheader("Spot LTP history")
    hist = db_read_df("SELECT ts_ist,ltp FROM spot_snapshots ORDER BY id")
    if len(hist) > 1:
        fig = px.line(hist, x="ts_ist", y="ltp", title="Nifty spot LTP")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recent collection errors")
    errs = db_read_df("SELECT ts_ist,error FROM collection_errors ORDER BY id DESC LIMIT 20")
    if not errs.empty:
        st.dataframe(errs, use_container_width=True)
    else:
        st.caption("No errors logged.")

# ===========================================================================
# PAGE 2 — FUTURES
# ===========================================================================
def page_futures():
    page_header("🔁 Futures Behaviour", "Price / OI / Volume / Basis — descriptive only.")
    df = db_read_df("SELECT * FROM futures_snapshots ORDER BY id")
    if df.empty:
        st.info("No futures data yet."); return
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.line(df, x="ts_ist", y="ltp", title="Futures LTP"), use_container_width=True)
        st.plotly_chart(px.line(df, x="ts_ist", y="basis", title="Basis (Futures − Spot)"), use_container_width=True)
    with c2:
        st.plotly_chart(px.line(df, x="ts_ist", y="oi", title="Futures OI"), use_container_width=True)
        st.plotly_chart(px.line(df, x="ts_ist", y="volume", title="Futures Volume"), use_container_width=True)
    st.subheader("Descriptive statistics")
    st.dataframe(df[["ltp", "oi", "oi_change", "volume", "basis"]].describe(), use_container_width=True)

# ===========================================================================
# PAGE 3 — OPTIONS
# ===========================================================================
def page_options():
    page_header("🎯 CE/PE Options Positioning", "Strike-wise OI, ΔOI, volume, IV. Descriptive only.")
    latest = db_read_df("SELECT MAX(ts_ist) AS ts FROM option_chain_snapshots")
    if latest.empty or pd.isna(latest.ts[0]):
        st.info("No option data yet."); return
    ts = latest.ts[0]
    df = db_read_df("SELECT * FROM option_chain_snapshots WHERE ts_ist = %s", (ts,))
    st.caption(f"Snapshot: {ts}")
    ce = df[df.option_type == "CE"].sort_values("strike")
    pe = df[df.option_type == "PE"].sort_values("strike")

    st.subheader("Strike-wise OI")
    fig = go.Figure()
    fig.add_bar(x=ce.strike, y=ce.oi, name="CE OI", marker_color="red")
    fig.add_bar(x=pe.strike, y=pe.oi, name="PE OI", marker_color="green")
    fig.update_layout(barmode="group")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Strike-wise ΔOI")
    fig = go.Figure()
    fig.add_bar(x=ce.strike, y=ce.oi_change, name="CE ΔOI", marker_color="red")
    fig.add_bar(x=pe.strike, y=pe.oi_change, name="PE ΔOI", marker_color="green")
    fig.update_layout(barmode="group")
    st.plotly_chart(fig, use_container_width=True)

    merged = pd.merge(
        ce[["strike", "oi", "oi_change", "volume", "ltp"]],
        pe[["strike", "oi", "oi_change", "volume", "ltp"]],
        on="strike", suffixes=("_CE", "_PE")
    ).sort_values("strike")
    st.subheader("Full chain table")
    st.dataframe(merged, use_container_width=True)

# ===========================================================================
# PAGE 4 — MSOIE
# ===========================================================================
def page_msoie():
    page_header("📊 Multi-Strike OI Expansion/Imbalance (MSOIE)",
                "Configurable threshold. We store what happens — we do not assume interpretation.")
    threshold = st.slider("Buildup threshold (% of max |ΔOI| per side)", 20, 70, 40, 5) / 100.0
    latest = db_read_df("SELECT MAX(ts_ist) AS ts FROM option_chain_snapshots")
    if latest.empty or pd.isna(latest.ts[0]):
        st.info("No data yet."); return
    ts = latest.ts[0]
    if st.button("Recompute MSOIE for latest snapshot"):
        compute_msoie(ts, threshold); st.success("Recomputed.")

    df = db_read_df("SELECT * FROM msoie_results ORDER BY id")
    if df.empty:
        st.info("No MSOIE rows yet."); return
    st.plotly_chart(px.line(df, x="ts_ist", y="gap_value",
                            title="MSOIE Gap (PE ΔOI − CE ΔOI, flagged strikes)"),
                    use_container_width=True)
    st.dataframe(df.drop(columns=["details_json"]).tail(50), use_container_width=True)
    with st.expander("Latest details (strikes)"):
        st.json(json.loads(df.iloc[-1]["details_json"]))

# ===========================================================================
# PAGE 5 — HISTORICAL
# ===========================================================================
def page_historical():
    page_header("🕰️ Historical Snapshots", "Download any table as CSV for offline research.")
    tables = ["spot_snapshots", "futures_snapshots", "option_chain_snapshots",
              "msoie_results", "raw_snapshots", "collection_errors"]
    choice = st.selectbox("Table", tables)
    limit = st.number_input("Rows", 50, 200_000, 2000, 500)
    df = db_read_df(f"SELECT * FROM {choice} ORDER BY id DESC LIMIT {int(limit)}")
    st.dataframe(df, use_container_width=True)
    st.download_button("⬇️ Download CSV",
                       df.to_csv(index=False).encode("utf-8"),
                       file_name=f"{choice}.csv", mime="text/csv")

# ===========================================================================
# PAGE 6 — STATISTICAL RESEARCH
# ===========================================================================
def page_research():
    page_header("📐 Statistical Research",
                "Forward returns vs conditioning variables. No look-ahead.")
    spot = db_read_df("SELECT ts_ist,ltp FROM spot_snapshots ORDER BY id")
    fut = db_read_df("SELECT ts_ist,oi,oi_change,basis FROM futures_snapshots ORDER BY id")
    if len(spot) < 50 or fut.empty:
        st.info("Need ≥50 snapshots. Enable auto-collect or click 'Collect' repeatedly."); return

    horizon = st.selectbox("Forward horizon (min)", [1, 3, 5, 10, 15, 30], index=2)
    spot["fwd_ret"] = forward_return(spot.ltp, horizon)
    df = pd.merge(spot, fut[["ts_ist", "oi_change", "basis"]], on="ts_ist", how="inner").dropna()

    st.subheader("Conditional forward return — OI change sign × spot direction")
    df["oi_sign"] = np.where(df.oi_change > 0, "OI up", "OI down")
    df["spot_dir"] = np.where(df.ltp.diff() > 0, "Spot up", "Spot down")
    g = df.dropna().groupby(["oi_sign", "spot_dir"])["fwd_ret"].agg(["count", "mean", "std"]).reset_index()
    st.dataframe(g, use_container_width=True)

    st.subheader(f"Distribution of {horizon}-min forward log-return")
    st.plotly_chart(px.histogram(df.dropna(subset=["fwd_ret"]), x="fwd_ret", nbins=60),
                    use_container_width=True)

    corr = df[["basis", "fwd_ret"]].corr().iloc[0, 1]
    st.write(f"Pearson r (basis vs fwd_ret) = **{corr:.4f}** "
             f"(n = {df[['basis','fwd_ret']].dropna().shape[0]})")
    st.caption("Correlation ≠ predictive. Out-of-sample validation is required.")

    if st.button("Save this research run"):
        db_write("INSERT INTO research_runs (ts_ist,name,params_json,results_json) VALUES (%s,%s,%s,%s)",
                 (datetime.now(IST).isoformat(), "corr_basis_fwd",
                  json.dumps({"horizon_min": horizon}), json.dumps({"corr": float(corr)})))
        st.success("Saved.")

# ===========================================================================
# PAGE 7 — FEATURE DISCOVERY
# ===========================================================================
def page_features():
    page_header("🔬 Feature Discovery", "Test which features carry information. No models yet.")
    spot = db_read_df("SELECT ts_ist,ltp FROM spot_snapshots ORDER BY id")
    fut = db_read_df("SELECT ts_ist,oi,oi_change,basis FROM futures_snapshots ORDER BY id")
    msoie = db_read_df("SELECT ts_ist,gap_value FROM msoie_results ORDER BY id")
    if len(spot) < 50:
        st.info("Collect more data first."); return

    horizon = st.selectbox("Forward horizon (min)", [1, 5, 10, 15], index=1)
    spot["fwd_ret"] = forward_return(spot.ltp, horizon)
    spot["mom_1m"] = np.log(spot.ltp / spot.ltp.shift(12))
    spot["vol_5m"] = spot.ltp.pct_change().rolling(60).std()
    feat = pd.merge(spot, fut, on="ts_ist", how="inner")
    feat = pd.merge(feat, msoie, on="ts_ist", how="left").dropna(subset=["fwd_ret", "mom_1m"])
    if len(feat) < 30:
        st.warning("Not enough overlapping rows."); return

    candidates = [c for c in ["mom_1m", "vol_5m", "oi_change", "basis", "gap_value"] if c in feat.columns]
    rows = []
    for c in candidates:
        sub = feat[[c, "fwd_ret"]].dropna()
        if len(sub) < 10: continue
        rows.append({"feature": c, "n": len(sub),
                     "pearson_r": sub[c].corr(sub.fwd_ret),
                     "spearman_r": sub[c].corr(sub.fwd_ret, method="spearman")})
    st.subheader(f"Feature vs {horizon}-min forward return")
    st.dataframe(pd.DataFrame(rows).sort_values("pearson_r", key=abs, ascending=False),
                 use_container_width=True)

    cols = st.columns(2)
    for i, c in enumerate(candidates):
        sub = feat[[c, "fwd_ret"]].dropna()
        if len(sub) > 5:
            with cols[i % 2]:
                fig = px.scatter(sub, x=c, y="fwd_ret", title=c, opacity=0.5)
                fig.update_layout(height=280)
                st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
# PAGE 8 — DATA QUALITY
# ===========================================================================
def page_data_quality():
    page_header("✅ Data Quality & Logging", "Row counts, staleness, source mix, duplicates.")
    tables = ["raw_snapshots", "spot_snapshots", "futures_snapshots",
              "option_chain_snapshots", "msoie_results", "research_runs", "collection_errors"]
    rows = []
    for t in tables:
        try:
            n = db_read_df(f"SELECT COUNT(*) AS n FROM {t}").iloc[0].n
            rows.append({"table": t, "rows": int(n)})
        except Exception as e:
            rows.append({"table": t, "rows": f"err: {e}"})
    st.subheader("Row counts")
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.subheader("Source mix per table")
    for t in ("spot_snapshots", "futures_snapshots", "option_chain_snapshots"):
        try:
            mix = db_read_df(f"SELECT source, COUNT(*) AS n FROM {t} GROUP BY source")
            st.write(f"**{t}**")
            st.dataframe(mix, use_container_width=True)
        except Exception:
            pass

    st.subheader("Spot staleness")
    spot = db_read_df("SELECT ts_ist FROM spot_snapshots ORDER BY id")
    if len(spot) > 1:
        gaps = pd.to_datetime(spot.ts_ist).diff().dt.total_seconds().dropna()
        c1, c2, c3 = st.columns(3)
        c1.metric("Median gap (s)", f"{gaps.median():.1f}")
        c2.metric("Max gap (s)", f"{gaps.max():.1f}")
        c3.metric("Gaps > 30s", int((gaps > 30).sum()))
        st.plotly_chart(px.histogram(gaps, nbins=40, title="Spot snapshot interval (s)"),
                        use_container_width=True)

    dup = db_read_df("SELECT ts_ist, COUNT(*) AS n FROM spot_snapshots GROUP BY ts_ist HAVING COUNT(*) > 1")
    st.write(f"**Duplicate spot timestamps:** {len(dup)}")

    st.subheader("Recent collection errors")
    errs = db_read_df("SELECT ts_ist,error FROM collection_errors ORDER BY id DESC LIMIT 50")
    st.dataframe(errs, use_container_width=True)

    # =======================================================================
    # NEW: DANGER ZONE
    # =======================================================================
    st.markdown("---")
    st.subheader("🚨 Danger Zone: Database Maintenance")
    st.write("If you have accumulated demo data from previous runs and want to start fresh with pure live data, you can wipe the database below.")
    
    confirm = st.checkbox("I understand this will permanently delete ALL stored market data.")
    if st.button("🗑️ Clear All Data", type="primary", disabled=not confirm):
        with st.spinner("Clearing database..."):
            ok, err = clear_all_data()
        if ok:
            st.success("✅ All data has been successfully deleted and IDs reset.")
            st.rerun() # Refresh the page immediately
        else:
            st.error(f"Failed to clear data: {err}")

# ===========================================================================
# SIDEBAR & MAIN
# ===========================================================================
PAGES = {
    "📈 Live Market": page_live_market,
    "🔁 Futures Behaviour": page_futures,
    "🎯 CE/PE Options": page_options,
    "📊 Multi-Strike OI (MSOIE)": page_msoie,
    "🕰️ Historical Snapshots": page_historical,
    "📐 Statistical Research": page_research,
    "🔬 Feature Discovery": page_features,
    "✅ Data Quality": page_data_quality,
}

def main():
    st.sidebar.title("NQMDE")
    st.sidebar.caption("Nifty Quantitative Market Discovery Engine")
    st.sidebar.markdown(f"**Token:** {'set ✅' if UPSTOX_ACCESS_TOKEN else 'missing ❌'}")
    
    exp = get_nearest_expiry()
    if exp:
        st.sidebar.success(f"Nearest Expiry: `{exp}`")
    else:
        st.sidebar.error("Expiry discovery failed — check token / network.")
        
    st.sidebar.markdown("---")
    choice = st.sidebar.radio("Navigate", list(PAGES.keys()))
    st.sidebar.markdown("---")
    st.sidebar.caption("Research engine — no trading signals by design.")
    PAGES[choice]()

if __name__ == "__main__":
    main()
