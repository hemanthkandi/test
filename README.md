# Bank Nifty ML Direction Engine

## Architecture

```
InfluxDB
   │
   ▼
┌──────────────────────────────────────────────┐
│  LAYER 1 — Feature Extraction  (features.py) │
│                                              │
│  Raw 44 values → 31 engineered features      │
│  • Per-strike net flow      (11 values)      │
│  • Zone aggregates ITM/ATM/OTM  (3 values)  │
│  • ITM agreement score      (3 values) ★    │
│  • OTM lead detection       (2 values)       │
│  • Sweep score              (2 values)       │
│  • BBN divergence           (3 values)       │
│  • Trap signal              (2 values)       │
│  • BBN price features       (5 values)       │
└──────────────────────────────────────────────┘
   │
   ▼  rolling 20-tick window
┌──────────────────────────────────────────────┐
│  LAYER 2 — LSTM Sequence Model  (model.py)   │
│                                              │
│  Input:  (20 ticks × 31 features)            │
│  LSTM(64) → Dropout → LSTM(32) → Dense(16)  │
│  Output: P(CALL), P(NEUTRAL), P(PUT)         │
│                                              │
│  Pure numpy inference — zero framework       │
│  overhead at runtime.                        │
│  Training via PyTorch (or GBM fallback).     │
└──────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────┐
│  LAYER 3 — Confidence Engine (confidence.py) │
│                                              │
│  Filter 1: ITM minimum threshold            │
│  Filter 2: Trap detection (ITM vs ATM)      │
│  Filter 3: Divergence duration              │
│  Filter 4: OTM lead confirmation            │
│  Filter 5: Sweep score bonus                │
│  Filter 6: ITM agreement trend              │
│                                              │
│  Output: direction + confidence %            │
└──────────────────────────────────────────────┘
   │
   ▼
Terminal Display (display.py)
```

## Files

| File | Purpose |
|---|---|
| `main.py` | Orchestrator — run this |
| `features.py` | Layer 1 feature extraction |
| `model.py` | Layer 2 LSTM model + training |
| `confidence.py` | Layer 3 filters |
| `db.py` | InfluxDB reader |
| `display.py` | Terminal UI |

## Install

```bash
# CPU PyTorch (recommended for trading server)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Run

```bash
# Train on historical data, run backtest, then go live
python3 main.py

# Force retrain even if saved model exists
python3 main.py --retrain

# Backtest only (no live loop)
python3 main.py --backtest
```

## What You See on Terminal

```
────────────────────────────────────────────────────────────────────────
  Tick #142    28-02-2026  10:23:45    uptime 00:07:06  retrain in 58t
────────────────────────────────────────────────────────────────────────
  ▲▲  CALL  ▲▲    Confidence :  78.3%
  ████████████████░░░░   LSTM:  C=71.2%  N=18.4%  P=10.4%
────────────────────────────────────────────────────────────────────────
  Bank Nifty    49,235.50   Chg:   +42   BBN trend: ▂▃▄▅▆▇█
  ITM Agree     ░░░░|████   +4/5   history: ▄▄███▄▄
  OTM Sweep     ▲ Call=71.2  Put=10.4   dir trend: ▲▲▲─▲▲▲
────────────────────────────────────────────────────────────────────────
  Strike Map    ITM←500 ──────────────── ATM ──────────── OTM→+500
   ↓    ↓    ↑    ↑    ▲    ◆    ▲    ▲    ▲    ▲    ─
   k    i    j    c    d    B    bn   e    f    g    h
────────────────────────────────────────────────────────────────────────
  Signals     👁 OTM LEAD   ▲ SWEEP(4)
────────────────────────────────────────────────────────────────────────
  Divergence  BBN vs Flow: none   Trap: none
  OTM Lead    ⚡ Active — smart money detected
────────────────────────────────────────────────────────────────────────
  Model       Val acc: 67.3%   Conf history: ▄▅▆▆▇█▇▆
```

## Key Design Decisions

**Why pure numpy inference?**
PyTorch adds ~200ms import time and ~50MB memory per prediction call.
Numpy LSTM runs in <1ms per tick, uses <5MB.

**Why 20-tick sequence?**
~60 seconds of context. Long enough to see OTM lead → ATM confirm pattern.
Short enough to not be confused by previous market regimes.

**Why ±15 BBN points as label threshold?**
Filters out microstructure noise. 15 points on Bank Nifty is meaningful
but achievable in 15 seconds during an active market session.

**Why time-based train/test split?**
Random split leaks future data into training → fake accuracy.
Chronological split is the only valid approach for financial time series.

**Why ITM agreement is the highest priority filter?**
ITM options are only traded by institutions. Retail never touches them.
When 4 or 5 ITM strikes agree on direction — big money has decided.
This is the most reliable signal in the entire dataset.

## Memory & CPU Profile

| Component | RAM | CPU per tick |
|---|---|---|
| Feature extractor | ~1KB | <0.1ms |
| Sequence buffer (20×31) | ~2.5KB | - |
| LSTM inference | ~3MB | ~0.8ms |
| Confidence engine | ~1KB | <0.1ms |
| Display | ~50KB | ~2ms |
| **Total** | **~6MB** | **~3ms** |
