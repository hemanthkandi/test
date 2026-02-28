#!/usr/bin/python3
"""
╔══════════════════════════════════════════════════════════════════╗
║   BANK NIFTY  ML  DIRECTION  ENGINE  —  MAIN                   ║
║   Layer 1: Feature Extraction                                   ║
║   Layer 2: LSTM Sequence Model                                  ║
║   Layer 3: Confidence + Context Filter                          ║
╚══════════════════════════════════════════════════════════════════╝

Usage:
    python3 main.py              # train + live
    python3 main.py --retrain    # force retrain even if model exists
    python3 main.py --backtest   # show backtest on historical data only
"""

import sys
import os
import time
import argparse
import signal
import numpy as np
from collections import deque
from pathlib import Path

# ── Local modules
sys.path.insert(0, os.path.dirname(__file__))
from features   import FeatureExtractor, parse_row, N_FEATURES, RawTick
from model      import (NumpyLSTMModel, train_model, build_sequences,
                        make_labels, SEQ_LEN, MODEL_PATH, SCALER_PATH,
                        CALL, NEUTRAL, PUT)
from confidence import ConfidenceEngine, Prediction, CLASS_LABELS
from db         import connect, fetch_historical, fetch_latest_n
from display    import Display

# ── Config
POLL_SECONDS    = 3       # live fetch interval
RETRAIN_EVERY   = 100     # ticks between fine-tune retrains
HISTORY_LIMIT   = 8000    # max rows to pull for training
MIN_TRAIN_ROWS  = 200     # minimum rows to attempt training
SEQUENCE_WINDOW = SEQ_LEN # 20 ticks per prediction

# ── CALL/NEUTRAL/PUT aliases for clarity
CALL    = 0
NEUTRAL = 1
PUT     = 2


# ═══════════════════════════════════════════
#  TRAINING PIPELINE
# ═══════════════════════════════════════════

def run_training(client, display: Display, force: bool = False) -> NumpyLSTMModel:
    """
    Full training pipeline.
    Returns loaded or freshly trained NumpyLSTMModel.
    """
    model = NumpyLSTMModel()

    # Try loading existing model
    if not force and model.load(MODEL_PATH):
        display.show_model_ready(
            val_acc  = getattr(model, '_val_acc', 0.0),
            n_params = _count_params(model)
        )
        display._model_acc = getattr(model, '_val_acc', 0.60)
        return model

    # Fetch historical data
    display.show_startup()
    display._print("  📡  Fetching training data from InfluxDB...")
    data = fetch_historical(client, limit=HISTORY_LIMIT,
                            print_fn=display._print)
    if data is None:
        display._print("  ❌  Cannot train — no data. Waiting for live data...")
        return model   # return untrained model (rule-based fallback will run)

    feat_matrix = data['feature_matrix']   # (T, 31)
    bbn_series  = data['bbn_series']       # (T,)
    n_rows      = data['n_rows']

    if n_rows < MIN_TRAIN_ROWS:
        display._print(f"  ⚠  Only {n_rows} rows — need {MIN_TRAIN_ROWS} minimum")
        display._print("  ⏳  Running in rule-based mode until more data arrives")
        return model

    # Build sequences and labels
    sequences = build_sequences(feat_matrix, SEQUENCE_WINDOW)   # (N, 20, 31)
    labels_full = make_labels(bbn_series)                         # (T,)
    labels      = labels_full[SEQUENCE_WINDOW:]                   # align with sequences

    n_seq  = len(sequences)
    counts = np.bincount(labels, minlength=3)
    display.show_training_start(n_rows, n_seq)
    display._print(f"  Labels:  CALL={counts[0]:,}  NEUTRAL={counts[1]:,}  PUT={counts[2]:,}")

    # ── Wrap epoch print to go through display
    epoch_data = {'best': 0.0}

    def epoch_print(epoch, total, loss, val_acc, best):
        epoch_data['best'] = max(epoch_data['best'], val_acc)
        display.show_training_epoch(epoch, total, loss, val_acc,
                                    val_acc == epoch_data['best'])

    # ── Patch train_model to route epoch prints through display
    import model as model_module
    _orig_print = model_module.print

    # Train
    display._print("\n  🧠  Training LSTM model...\n")
    trained = train_model(sequences, labels, print_fn=display._print)
    trained._val_acc = epoch_data['best']

    # Save
    trained.save(MODEL_PATH)
    display._print(f"\n  💾  Model saved to {MODEL_PATH}")

    display.show_model_ready(
        val_acc  = epoch_data['best'],
        n_params = _count_params(trained)
    )
    display._model_acc = epoch_data['best']
    return trained


def _count_params(model: NumpyLSTMModel) -> int:
    total = 0
    for attr in ['lstm1', 'lstm2']:
        cell = getattr(model, attr)
        for w in ['Wf','Wi','Wo','Wg','bf','bi','bo','bg']:
            total += getattr(cell, w).size
    total += model.W_dense.size + model.b_dense.size
    total += model.W_out.size   + model.b_out.size
    return total


# ═══════════════════════════════════════════
#  BACKTEST
# ═══════════════════════════════════════════

def run_backtest(client, model: NumpyLSTMModel,
                 display: Display, n_rows: int = 500):
    """Show historical predictions vs actuals."""
    display._print(f"\n  {'─'*68}")
    display._print(f"  📈  BACKTEST  —  last {n_rows} rows\n")

    data = fetch_historical(client, limit=n_rows, print_fn=display._print)
    if data is None:
        return

    feat_matrix = data['feature_matrix']
    bbn_series  = data['bbn_series']
    n           = len(feat_matrix)

    if n < SEQUENCE_WINDOW + 10:
        display._print("  ⚠  Not enough data for backtest")
        return

    sequences = build_sequences(feat_matrix, SEQUENCE_WINDOW)
    labels    = make_labels(bbn_series)[SEQUENCE_WINDOW:]
    engine    = ConfidenceEngine()

    correct = 0
    total   = 0
    skipped = 0

    header = (f"  {'Time':>6}  {'BBN':>10}  {'Actual':>8}  "
              f"{'Pred':>8}  {'Conf':>7}  {'ITM':>5}  {'OK':>4}")
    display._print(header)
    display._print("  " + "─" * 66)

    for idx in range(len(sequences)):
        seq   = sequences[idx]
        feats = feat_matrix[SEQUENCE_WINDOW + idx]
        bbn   = bbn_series[SEQUENCE_WINDOW + idx]
        label = labels[idx]

        proba = model.predict_proba(seq)
        pred  = engine.evaluate(proba, feats, bbn)

        actual_lbl = CLASS_LABELS[label]
        pred_lbl   = CLASS_LABELS[pred.direction]

        if pred.direction == NEUTRAL:
            skipped += 1
            ok_s = f"\033[90m  -\033[0m"
        else:
            total += 1
            match  = (pred.direction == label)
            correct += 1 if match else 0
            ok_s = ("\033[32m  ✓\033[0m" if match else "\033[31m  ✗\033[0m")

        a_col = "\033[32m" if label==CALL else ("\033[31m" if label==PUT else "\033[90m")
        p_col = "\033[32m" if pred.direction==CALL else ("\033[31m" if pred.direction==PUT else "\033[90m")

        row = (f"  {idx:>6}  {bbn:>10,.1f}  "
               f"{a_col}{actual_lbl:>8}\033[0m  "
               f"{p_col}{pred_lbl:>8}\033[0m  "
               f"{pred.confidence*100:>6.1f}%  "
               f"{pred.itm_agree:>+5}  {ok_s}")
        display._print(row)

    display._print("  " + "─" * 66)
    if total > 0:
        acc = correct / total
        c = "\033[32m" if acc >= 0.65 else ("\033[33m" if acc >= 0.55 else "\033[31m")
        display._print(f"\n  Accuracy (non-neutral): {c}{acc:.2%}\033[0m  "
                       f"({correct}/{total})   "
                       f"Neutral skipped: {skipped}\n")


# ═══════════════════════════════════════════
#  LIVE LOOP
# ═══════════════════════════════════════════

def run_live(client, model: NumpyLSTMModel, display: Display):
    """
    Main live loop:
    1. Maintain rolling 20-tick feature window
    2. Predict on every new tick
    3. Retrain every RETRAIN_EVERY ticks
    """
    extractor   = FeatureExtractor()
    engine      = ConfidenceEngine()
    seq_buf     = deque(maxlen=SEQUENCE_WINDOW)   # rolling window of feature vectors
    tick_count  = 0
    last_ts     = None

    # ── Prime the buffer with recent history
    display.show_waiting("Priming sequence buffer...")
    recent_rows = fetch_latest_n(client, n=SEQUENCE_WINDOW + 5)
    if recent_rows:
        for row in recent_rows[:-1]:   # all but last — last handled in live loop
            row['_time_unix'] = 0
            tick = parse_row(row)
            if tick:
                feat = extractor.extract(tick).copy()
                seq_buf.append(feat)
        last_ts = recent_rows[-2].get('time', '') if len(recent_rows) > 1 else None

    display._print(f"  ✅  Buffer primed with {len(seq_buf)} ticks")
    display._print(f"  🚀  Live prediction started  (poll every {POLL_SECONDS}s)\n")
    time.sleep(1)

    while True:
        try:
            # ── Fetch latest row
            rows = fetch_latest_n(client, n=1)
            if not rows:
                display.show_waiting("Waiting for data...")
                time.sleep(POLL_SECONDS)
                continue

            row = rows[0]
            ts  = row.get('time', '')

            if ts == last_ts:
                # No new data yet
                time.sleep(POLL_SECONDS)
                continue

            last_ts = ts

            # ── Parse + extract features
            row['_time_unix'] = 0
            tick = parse_row(row)
            if tick is None:
                time.sleep(POLL_SECONDS)
                continue

            feat = extractor.extract(tick).copy()   # (31,)
            seq_buf.append(feat)
            tick_count += 1

            # ── Need full window before predicting
            if len(seq_buf) < SEQUENCE_WINDOW:
                display.show_waiting(
                    f"Building sequence buffer {len(seq_buf)}/{SEQUENCE_WINDOW}...")
                time.sleep(POLL_SECONDS)
                continue

            # ── Build sequence array
            seq_arr = np.array(seq_buf, dtype=np.float32)   # (20, 31)

            # ── Layer 2: LSTM predict
            proba = model.predict_proba(seq_arr)   # (3,)

            # ── Layer 3: Confidence filter
            pred = engine.evaluate(proba, feat, tick.bbn)

            # ── Display
            retrain_in = RETRAIN_EVERY - (tick_count % RETRAIN_EVERY)
            display.show_tick(pred, feat, seq_arr, retrain_in)

            # ── Periodic retrain
            if tick_count % RETRAIN_EVERY == 0:
                display.show_retrain()
                data = fetch_historical(client, limit=HISTORY_LIMIT,
                                        print_fn=display._print)
                if data and data['n_rows'] >= MIN_TRAIN_ROWS:
                    seqs   = build_sequences(data['feature_matrix'])
                    labs   = make_labels(data['bbn_series'])[SEQUENCE_WINDOW:]
                    new_m  = train_model(seqs, labs, print_fn=display._print)
                    if hasattr(new_m, '_val_acc') and \
                       new_m._val_acc >= model._val_acc * 0.95:
                        model = new_m
                        model.save(MODEL_PATH)
                        display._model_acc = new_m._val_acc
                        display._print(f"  ✅  Model updated  acc={new_m._val_acc:.2%}")
                    else:
                        display._print("  ⚠  New model not better — keeping current")
                    engine.reset()   # reset state counters after retrain

            time.sleep(POLL_SECONDS)

        except KeyboardInterrupt:
            raise
        except Exception as e:
            display.show_error(str(e))
            time.sleep(POLL_SECONDS)


# ═══════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="BN ML Direction Engine")
    parser.add_argument("--retrain",  action="store_true",
                        help="Force retrain even if model exists")
    parser.add_argument("--backtest", action="store_true",
                        help="Run backtest only, no live loop")
    args = parser.parse_args()

    display = Display(seq_len=SEQUENCE_WINDOW)

    # ── Attach _print helper to display
    def _print(msg: str):
        print(msg)
    display._print = _print

    display.show_startup()

    # ── Connect DB
    try:
        client = connect()
        display._print("  ✅  Connected to InfluxDB")
    except Exception as e:
        display.show_error(f"InfluxDB connection failed: {e}")
        sys.exit(1)

    # ── Graceful shutdown
    def _shutdown(sig, frame):
        display._print("\n\n  ⏹  Stopped.")
        sys.exit(0)
    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # ── Train or load
    model = run_training(client, display, force=args.retrain)

    # ── Backtest
    if args.backtest:
        run_backtest(client, model, display)
        return

    # ── Backtest first (last 300 rows) then go live
    run_backtest(client, model, display, n_rows=300)
    display._print("\n  Press Enter to start live mode, or Ctrl+C to exit...")
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        return

    # ── Live loop
    run_live(client, model, display)


if __name__ == "__main__":
    main()
