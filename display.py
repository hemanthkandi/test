"""
Terminal Display Engine
Rich live terminal output using ANSI escape codes.
No external dependencies beyond colorama.
Designed for minimal CPU — only redraws changed lines.
"""

import sys
import os
import time
import datetime
import numpy as np
from collections import deque
from colorama import Fore, Back, Style, init

from confidence import Prediction, CALL, NEUTRAL, PUT, CLASS_LABELS
from features   import FEATURE_NAMES, STRIKE_OFFSETS

init(autoreset=True)

# ── Terminal helpers
def _clr():   return "\033[2J\033[H"          # clear screen + home cursor
def _up(n):   return f"\033[{n}A"             # cursor up N lines
def _col(n):  return f"\033[{n}G"             # cursor to column N
def _el():    return "\033[K"                  # erase to end of line
RESET  = Style.RESET_ALL
BOLD   = Style.BRIGHT
DIM    = "\033[2m"
CYAN   = Fore.CYAN
WHITE  = Fore.WHITE
YELLOW = Fore.YELLOW
GREEN  = Fore.GREEN
RED    = Fore.RED
GRAY   = "\033[90m"

# ── History buffer for mini sparkline
_HISTORY_LEN = 40


class Display:
    """
    Manages terminal output for the live ML engine.
    Uses partial screen redraws to minimise flicker and CPU.
    """

    def __init__(self, seq_len: int = 20):
        self._seq_len     = seq_len
        self._tick        = 0
        self._start_time  = time.time()
        self._pred_history: deque = deque(maxlen=_HISTORY_LEN)
        self._conf_history: deque = deque(maxlen=_HISTORY_LEN)
        self._bbn_history:  deque = deque(maxlen=_HISTORY_LEN)
        self._itm_history:  deque = deque(maxlen=_HISTORY_LEN)
        self._last_pred   = NEUTRAL
        self._streak      = 0
        self._model_acc   = 0.0
        self._initialized = False

    # ──────────────────────────────────────────
    def show_startup(self):
        os.system('cls' if os.name == 'nt' else 'clear')
        w = 72
        print(CYAN + BOLD + "╔" + "═"*(w-2) + "╗")
        print("║" + " "*((w-2-36)//2) +
              "  BANK NIFTY  ML  DIRECTION  ENGINE  " +
              " "*((w-2-36)//2) + "║")
        print("║" + " "*((w-2-28)//2) +
              "  3-Layer LSTM · Live Prediction  " +
              " "*((w-2-28)//2+1) + "║")
        print("╚" + "═"*(w-2) + "╝" + RESET)
        print()

    # ──────────────────────────────────────────
    def show_training_start(self, n_rows: int, n_sequences: int):
        print(CYAN + f"\n{'─'*72}")
        print(f"  📦  Training data  : {n_rows:,} rows  →  {n_sequences:,} sequences")
        print(f"  🧠  Architecture   : LSTM({64}) → LSTM({32}) → Dense(16) → Softmax(3)")
        print(f"  🎯  Label threshold: ±15 BBN points in next 5 ticks")
        print(f"{'─'*72}\n" + RESET)

    # ──────────────────────────────────────────
    def show_training_epoch(self, epoch: int, total: int,
                             loss: float, val_acc: float, best: bool):
        bar_len = 30
        filled  = int(bar_len * epoch / total)
        bar     = "█" * filled + "░" * (bar_len - filled)
        best_s  = GREEN + " ★ best" + RESET if best else ""
        print(f"  {CYAN}Epoch {epoch:>2}/{total}{RESET}  "
              f"[{YELLOW}{bar}{RESET}]  "
              f"loss={loss:.4f}  "
              f"val={GREEN if val_acc>0.6 else YELLOW}{val_acc:.1%}{RESET}"
              f"{best_s}")

    # ──────────────────────────────────────────
    def show_model_ready(self, val_acc: float, n_params: int):
        color = GREEN if val_acc >= 0.65 else (YELLOW if val_acc >= 0.55 else RED)
        print(f"\n  {GREEN}✅  Model ready{RESET}")
        print(f"  Validation accuracy : {color}{val_acc:.2%}{RESET}")
        print(f"  Model parameters    : {n_params:,}")
        self._model_acc = val_acc
        print(f"\n  {CYAN}Starting live prediction loop...{RESET}\n")
        time.sleep(1)
        self._initialized = False   # trigger full redraw on first tick

    # ──────────────────────────────────────────
    def show_tick(self,
                  pred:     Prediction,
                  features: np.ndarray,
                  seq_buf:  np.ndarray,    # (SEQ_LEN, N_FEATURES) current window
                  retrain_in: int):
        """
        Main live display — called every tick.
        First call does full clear. Subsequent calls use cursor-up redraw.
        """
        self._tick += 1
        self._pred_history.append(pred.direction)
        self._conf_history.append(pred.confidence)
        self._bbn_history.append(pred.bbn)
        self._itm_history.append(pred.itm_agree)

        LINES = 28   # number of lines in the live block

        if self._initialized:
            # Move cursor up to overwrite previous block
            sys.stdout.write(_up(LINES))
            sys.stdout.flush()
        else:
            os.system('cls' if os.name == 'nt' else 'clear')
            self.show_startup()
            self._initialized = True

        lines = self._build_lines(pred, features, seq_buf, retrain_in)
        for line in lines:
            sys.stdout.write(line + _el() + "\n")
        sys.stdout.flush()

    # ──────────────────────────────────────────
    def _build_lines(self, pred, features, seq_buf, retrain_in) -> list:
        """Build all display lines. Returns exactly LINES strings."""
        W   = 72
        now = datetime.datetime.now().strftime("%d-%m-%Y  %H:%M:%S")
        elapsed = int(time.time() - self._start_time)
        h, m, s = elapsed//3600, (elapsed%3600)//60, elapsed%60
        uptime  = f"{h:02d}:{m:02d}:{s:02d}"

        # ── Direction colors
        if pred.direction == CALL:
            d_col   = GREEN + BOLD
            d_label = "▲▲  CALL  ▲▲"
            d_bg    = Back.GREEN + Fore.BLACK + BOLD
        elif pred.direction == PUT:
            d_col   = RED + BOLD
            d_label = "▼▼  PUT   ▼▼"
            d_bg    = Back.RED + Fore.WHITE + BOLD
        else:
            d_col   = YELLOW + BOLD
            d_label = "◆ NEUTRAL ◆"
            d_bg    = Back.YELLOW + Fore.BLACK + BOLD

        conf_pct   = pred.confidence * 100
        conf_bar   = self._bar(pred.confidence, 20,
                               GREEN if pred.direction == CALL else
                               RED   if pred.direction == PUT  else YELLOW)

        bbn_chg_s  = f"{pred.bbn_chg:+.0f}"
        bbn_col    = GREEN if pred.bbn_chg >= 0 else RED

        # ── Sparklines
        dir_spark  = self._dir_sparkline(list(self._pred_history))
        conf_spark = self._num_sparkline(list(self._conf_history))
        bbn_spark  = self._num_sparkline(
                        [b - list(self._bbn_history)[0]
                         for b in list(self._bbn_history)]
                     ) if len(self._bbn_history) > 1 else "·" * 10
        itm_spark  = self._itm_sparkline(list(self._itm_history))

        # ── Strike heatmap (11 strikes, net flow direction)
        strike_heat = self._strike_heatmap(features)

        # ── Signal flags
        flags = []
        if pred.trap_active:   flags.append(YELLOW + "⚡TRAP"    + RESET)
        if pred.otm_lead:      flags.append(CYAN   + "👁 OTM LEAD" + RESET)
        if pred.divergence:    flags.append(YELLOW + f"↕ DIV({pred.diverge_ticks}t)" + RESET)
        if abs(pred.sweep_score) >= 3:
            sc = pred.sweep_score
            flags.append((GREEN if sc>0 else RED) + f"{'▲' if sc>0 else '▼'} SWEEP({abs(sc)})" + RESET)
        flags_str = "  ".join(flags) if flags else GRAY + "no active flags" + RESET

        # ── ITM agreement visual
        itm_vis = self._itm_visual(pred.itm_agree)

        # ── LSTM raw probabilities
        pc = pred.raw_proba[CALL]    * 100
        pn = pred.raw_proba[NEUTRAL] * 100
        pp = pred.raw_proba[PUT]     * 100

        # ── Model accuracy indicator
        acc_col = GREEN if self._model_acc >= 0.65 else (YELLOW if self._model_acc >= 0.55 else RED)

        out = []
        SEP = GRAY + "─" * W + RESET

        # Line 0
        out.append(SEP)
        # Line 1: timestamp + uptime
        out.append(f"  {GRAY}Tick #{self._tick:<6}{RESET}  "
                   f"{WHITE}{now}{RESET}  "
                   f"{GRAY}uptime {uptime}  "
                   f"retrain in {retrain_in}t{RESET}")
        # Line 2: sep
        out.append(SEP)
        # Line 3: MAIN DIRECTION
        out.append(f"  {d_bg}  {d_label}  {RESET}   "
                   f"{WHITE}Confidence : {d_col}{conf_pct:5.1f}%{RESET}")
        # Line 4: confidence bar
        out.append(f"  {conf_bar}   "
                   f"{WHITE}LSTM:  "
                   f"{GREEN}C={pc:4.1f}%{RESET} "
                   f"{YELLOW}N={pn:4.1f}%{RESET} "
                   f"{RED}P={pp:4.1f}%{RESET}")
        # Line 5: sep
        out.append(SEP)
        # Line 6: Bank Nifty
        out.append(f"  {CYAN}Bank Nifty{RESET}  "
                   f"{WHITE}{pred.bbn:>10,.2f}{RESET}  "
                   f"Chg: {bbn_col}{bbn_chg_s:>+7}{RESET}   "
                   f"BBN trend: {bbn_spark}")
        # Line 7: ITM agreement
        out.append(f"  {CYAN}ITM Agree {RESET}  "
                   f"{itm_vis}  "
                   f"{WHITE}{pred.itm_agree:>+3}/5{RESET}   "
                   f"history:  {itm_spark}")
        # Line 8: Sweep
        sc = pred.sweep_score
        sc_col = GREEN if sc > 0 else RED if sc < 0 else GRAY
        out.append(f"  {CYAN}OTM Sweep {RESET}  "
                   f"{sc_col}{'▲' if sc>0 else '▼' if sc<0 else '─'} "
                   f"Call={pred.raw_proba[CALL]*100:4.1f}  "
                   f"Put={pred.raw_proba[PUT]*100:4.1f}{RESET}   "
                   f"dir trend: {dir_spark}")
        # Line 9: sep
        out.append(SEP)
        # Line 10: Strike heatmap header
        out.append(f"  {CYAN}Strike Map{RESET}  "
                   f"{GRAY}ITM←500 ──────────── ATM ──────────── OTM→+500{RESET}")
        # Line 11: strike heatmap
        out.append(f"  {strike_heat}")
        # Line 12: strike labels
        out.append(f"  {GRAY}  k    i    j    c    d  {RESET}"
                   f"{BOLD}   B  {RESET}"
                   f"{GRAY}  bn   e    f    g    h{RESET}")
        # Line 13: sep
        out.append(SEP)
        # Line 14: Active flags
        out.append(f"  {CYAN}Signals   {RESET}  {flags_str}")
        # Line 15: sep
        out.append(SEP)
        # Line 16: Divergence detail
        div_s = (f"{YELLOW}⚡ Active {pred.diverge_ticks} ticks{RESET}"
                 if pred.divergence else f"{GRAY}none{RESET}")
        out.append(f"  {CYAN}Divergence{RESET}  "
                   f"BBN vs Flow: {div_s}   "
                   f"Trap: {YELLOW+'active'+RESET if pred.trap_active else GRAY+'none'+RESET}")
        # Line 17: OTM lead
        otm_s = (f"{CYAN}⚡ Active — smart money detected{RESET}"
                 if pred.otm_lead else f"{GRAY}not detected{RESET}")
        out.append(f"  {CYAN}OTM Lead  {RESET}  {otm_s}")
        # Line 18: sep
        out.append(SEP)
        # Line 19: model stats
        out.append(f"  {CYAN}Model     {RESET}  "
                   f"Val acc: {acc_col}{self._model_acc:.1%}{RESET}   "
                   f"Conf history: {conf_spark}")
        # Line 20-27: per-strike detail (2 per line, 11 strikes)
        out.append(SEP)
        out.append(f"  {CYAN}Per-Strike Flow Detail{RESET}  "
                   f"{GRAY}(net = sum of 4 signals){RESET}")
        strike_names = ["k(-500)","i(-400)","j(-300)","c(-200)","d(-100)",
                        "b(ATM) ","bn(+100)","e(+200)","f(+300)","g(+400)","h(+500)"]
        net_vals = features[0:11]
        for si in range(0, 11, 2):
            parts = []
            for idx in [si, si+1]:
                if idx >= 11: break
                nv  = net_vals[idx]
                nc  = GREEN if nv > 0 else (RED if nv < 0 else GRAY)
                tag = "ITM" if idx < 5 else ("ATM" if idx == 5 else "OTM")
                tg_col = RED if idx<5 else (CYAN if idx==5 else GREEN)
                parts.append(f"  {tg_col}{strike_names[idx]}{RESET} "
                              f"{nc}{nv:>+10,.0f}{RESET}")
            out.append("".join(parts))
        # Line 27: bottom sep
        out.append(SEP)

        # Pad to exactly 28 lines
        while len(out) < 28:
            out.append("")

        return out[:28]

    # ──────────────────────────────────────────
    def _bar(self, value: float, length: int, color: str) -> str:
        filled = int(value * length)
        empty  = length - filled
        return f"{color}{'█'*filled}{'░'*empty}{RESET}"

    def _dir_sparkline(self, history: list) -> str:
        chars = {CALL: GREEN+"▲"+RESET, NEUTRAL: GRAY+"─"+RESET, PUT: RED+"▼"+RESET}
        return "".join(chars.get(d, "?") for d in history[-20:])

    def _num_sparkline(self, vals: list) -> str:
        if not vals: return "─" * 10
        blocks = " ▁▂▃▄▅▆▇█"
        mn, mx = min(vals), max(vals)
        rng    = mx - mn or 1
        out    = []
        for v in vals[-20:]:
            idx = int((v - mn) / rng * (len(blocks)-1))
            out.append(CYAN + blocks[idx] + RESET)
        return "".join(out)

    def _itm_sparkline(self, vals: list) -> str:
        """ITM agreement history -5 to +5."""
        out = []
        for v in vals[-20:]:
            if   v >= 3:  out.append(GREEN + BOLD + "█" + RESET)
            elif v >= 1:  out.append(GREEN + "▄" + RESET)
            elif v == 0:  out.append(GRAY  + "─" + RESET)
            elif v >= -2: out.append(RED   + "▄" + RESET)
            else:         out.append(RED   + BOLD + "█" + RESET)
        return "".join(out)

    def _itm_visual(self, agree: int) -> str:
        """Visual bar for ITM agreement -5 to +5."""
        bars = ""
        for i in range(-5, 6):
            if agree > 0 and i > 0 and i <= agree:
                bars += GREEN + BOLD + "█" + RESET
            elif agree < 0 and i < 0 and i >= agree:
                bars += RED + BOLD + "█" + RESET
            elif i == 0:
                bars += WHITE + "|" + RESET
            else:
                bars += GRAY + "░" + RESET
        return bars

    def _strike_heatmap(self, features: np.ndarray) -> str:
        """Compact heatmap — each strike = one colored block."""
        net_vals = features[0:11]
        out      = []
        for si, nv in enumerate(net_vals):
            if   nv > 10000:  c = Back.GREEN  + Fore.BLACK + " ▲ " + RESET
            elif nv > 0:      c = Back.GREEN  + Fore.BLACK + " ↑ " + RESET
            elif nv < -10000: c = Back.RED    + Fore.WHITE + " ▼ " + RESET
            elif nv < 0:      c = Back.RED    + Fore.WHITE + " ↓ " + RESET
            else:             c = Back.BLACK  + Fore.WHITE + " ─ " + RESET
            if si == 5:       # ATM — highlight with border
                c = (Back.CYAN + Fore.BLACK + BOLD + " ◆ " + RESET
                     if nv >= 0 else Back.MAGENTA + Fore.WHITE + BOLD + " ◆ " + RESET)
            out.append(c)
        return "  ".join(out)

    # ──────────────────────────────────────────
    def show_retrain(self):
        print(f"\n  {CYAN}🔄  Retraining model on fresh data...{RESET}")

    def show_error(self, msg: str):
        print(f"  {RED}⚠  {msg}{RESET}")

    def show_waiting(self, msg: str):
        print(f"  {GRAY}⏳  {msg}{RESET}", end="\r")
