# NQMDE — Nifty Quantitative Market Discovery Engine

A research-first Streamlit app that collects Nifty market data (spot, futures, options, OI),
stores it in a persistent SQLite database, and provides tools to **discover** whether any
relationships have predictive value — **without** manufacturing trading signals.

## Philosophy

- No BUY CE / BUY PE.
- No hard-coded weights or thresholds presented as truth.
- Everything must be validated statistically and out-of-sample.

## Features (v0.1)

- Live spot + futures + option chain collection (5s interval).
- MSOIE (Multi-Strike OI Expansion/Imbalance) engine with configurable 20–70% threshold.
- Persistence: SQLite (default), ready to migrate to Postgres/Supabase.
- Research tabs: forward returns, conditional probabilities, feature correlations.
- Data quality dashboard: row counts, staleness, duplicates.

## Runs out of the box

By default the app runs in **DEMO mode** using synthetic data, so you can see every page
without an Upstox token. Set `UPSTOX_ACCESS_TOKEN` in `.env` to switch to live data.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # optional, fill token later
streamlit run app.py
```

## Roadmap

- [x] Phase 0: architecture + data dictionary skeleton
- [x] Phase 1: repo + demo app
- [ ] Phase 2: live Upstox collector + field validation
- [ ] Phase 3: feature engineering
- [ ] Phase 4: statistical discovery
- [ ] Phase 5: predictive validation
- [ ] Phase 6: experimental model
- [ ] Phase 7: only if evidence supports it — decision system

## No trading advice

This repository is for quantitative research. Nothing here is financial advice.
