"""
Layer 1: Feature Extraction Engine
Converts raw 44 order flow values into 31 meaningful signals per tick.
Optimised for minimal memory allocation — uses numpy arrays throughout,
no pandas in the hot path.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

# ── Strike index constants (order matches InfluxDB field list)
# ITM side  : k(-500), i(-400), j(-300), c(-200), d(-100)
# ATM       : b(0)
# OTM side  : bnnew(+100), e(+200), f(+300), g(+400), h(+500)

STRIKE_OFFSETS = [-500, -400, -300, -200, -100, 0, 100, 200, 300, 400, 500]
N_STRIKES      = 11
N_SIGNALS      = 4    # callbs, putss, putbs, callbb per strike
N_FEATURES     = 31   # total output features per tick

# Field names in InfluxDB for each strike × signal
# Order: [callbs, putss, putbs, callbb]
STRIKE_FIELDS = [
    # k  ATM-500
    ["kcallbs","kputss","kputbs","kcallbb"],
    # i  ATM-400
    ["icallbs","iputss","iputbs","icallbb"],
    # j  ATM-300
    ["jcallbs","jputss","jputbs","jcallbb"],
    # c  ATM-200
    ["ccallbs","cputss","cputbs","ccallbb"],
    # d  ATM-100
    ["dcallbs","dputss","dputbs","dcallbb"],
    # b  ATM
    ["bcallbs","bputss","bputbs","bcallbb"],
    # bnnew ATM+100
    ["bncallbs","bnputss","bnputbs","bncallbb"],
    # e  ATM+200
    ["ecallbs","eputss","eputbs","ecallbb"],
    # f  ATM+300
    ["fcallbs","fputss","fputbs","fcallbb"],
    # g  ATM+400
    ["gcallbs","gputss","gputbs","gcallbb"],
    # h  ATM+500
    ["hcallbs","hputss","hputbs","hcallbb"],
]

# Flat list of all 44 field names (for fast batch fetch)
ALL_FLOW_FIELDS = [f for strike in STRIKE_FIELDS for f in strike]

# Feature name map (for display / logging)
FEATURE_NAMES = [
    # Group A: per-strike net flow (11)
    "net_k","net_i","net_j","net_c","net_d",
    "net_b","net_bn","net_e","net_f","net_g","net_h",
    # Group B: zone aggregates (3)
    "itm_zone","atm_zone","otm_zone",
    # Group C: ITM agreement (3)
    "itm_agree","near_itm_agree","far_itm_agree",
    # Group D: OTM lead (2)
    "otm_lead_score","otm_lead_dir",
    # Group E: sweep (2)
    "call_sweep","put_sweep",
    # Group F: divergence (3)
    "divergence_flag","bbn_velocity","bbn_accel",
    # Group G: trap (2)
    "trap_flag","trap_direction",
    # Group H: BBN (5)
    "bbn_norm","bbn_chg1","bbn_chg3","bbn_chg5","bbn_dir",
]

assert len(FEATURE_NAMES) == N_FEATURES, \
    f"Feature count mismatch: {len(FEATURE_NAMES)} vs {N_FEATURES}"


@dataclass(slots=True)
class RawTick:
    """One raw tick from InfluxDB — pre-parsed into numpy array."""
    ts:        float          # unix timestamp
    bbn:       float          # Bank Nifty price
    flow:      np.ndarray     # shape (11, 4) — [strike, signal]


def parse_row(row: dict, prev_bbn: float = 0.0) -> Optional[RawTick]:
    """
    Parse one InfluxDB row dict into RawTick.
    Returns None if critical fields missing.
    Zero-allocation hot path: pre-allocated array filled in-place.
    """
    try:
        bbn  = float(row.get("BBN", 0) or 0)
        ts   = float(row.get("_time_unix", 0) or 0)
        flow = np.empty((N_STRIKES, N_SIGNALS), dtype=np.float32)
        for si, fields in enumerate(STRIKE_FIELDS):
            for fi, fname in enumerate(fields):
                flow[si, fi] = float(row.get(fname, 0) or 0)
        return RawTick(ts=ts, bbn=bbn, flow=flow)
    except Exception:
        return None


class FeatureExtractor:
    """
    Stateful extractor — maintains BBN history for velocity/accel.
    Thread-safe for single-threaded use.
    Pre-allocates output buffer to avoid GC pressure.
    """

    def __init__(self, bbn_window: int = 5):
        self._bbn_buf  = np.zeros(bbn_window + 1, dtype=np.float64)
        self._bbn_win  = bbn_window
        self._out      = np.zeros(N_FEATURES, dtype=np.float32)
        self._tick     = 0
        self._prev_bbn_chg = 0.0

    def extract(self, tick: RawTick) -> np.ndarray:
        """
        Extract 31 features from one RawTick.
        Returns VIEW into internal buffer — copy if you need to store it.
        """
        flow = tick.flow       # (11, 4) float32
        bbn  = tick.bbn
        out  = self._out       # reuse buffer

        # ── Update BBN ring buffer
        idx = self._tick % (self._bbn_win + 1)
        self._bbn_buf[idx] = bbn
        self._tick += 1

        # ── Group A: per-strike net flow (sum of 4 signals)
        net = flow.sum(axis=1)   # shape (11,)  — one value per strike
        out[0:11] = net

        # ── Group B: zone aggregates
        itm_zone = net[0:5].sum()    # k,i,j,c,d
        atm_zone = net[5]            # b
        otm_zone = net[6:11].sum()   # bnnew,e,f,g,h
        out[11]  = itm_zone
        out[12]  = atm_zone
        out[13]  = otm_zone

        # ── Group C: ITM agreement
        itm_nets  = net[0:5]
        itm_signs = np.sign(itm_nets)
        itm_agree      = itm_signs.sum()            # -5 to +5
        near_itm_agree = itm_signs[3:5].sum()       # c,d  (nearest ITM)
        far_itm_agree  = itm_signs[0:2].sum()       # k,i  (deepest ITM)
        out[14] = itm_agree
        out[15] = near_itm_agree
        out[16] = far_itm_agree

        # ── Group D: OTM lead score
        far_otm_net  = net[8:11].sum()              # f,g,h (+300,+400,+500)
        atm_calm     = 1.0 / (abs(atm_zone) + 1.0)
        otm_lead     = far_otm_net * atm_calm       # large when far OTM active + ATM calm
        out[17] = otm_lead
        out[18] = np.sign(far_otm_net)

        # ── Group E: sweep score
        otm_signs  = np.sign(net[6:11])             # bnnew→h
        call_sweep = (otm_signs > 0).sum()          # 0-5
        put_sweep  = (otm_signs < 0).sum()          # 0-5
        out[19] = call_sweep
        out[20] = put_sweep

        # ── Group F: BBN divergence + velocity
        if self._tick >= 2:
            prev_idx = (self._tick - 2) % (self._bbn_win + 1)
            bbn_chg1 = bbn - self._bbn_buf[prev_idx]
        else:
            bbn_chg1 = 0.0

        if self._tick >= 4:
            p3_idx   = (self._tick - 4) % (self._bbn_win + 1)
            bbn_chg3 = bbn - self._bbn_buf[p3_idx]
        else:
            bbn_chg3 = 0.0

        bbn_accel   = bbn_chg1 - self._prev_bbn_chg
        flow_dir    = np.sign(itm_zone + atm_zone)
        bbn_dir_now = np.sign(bbn_chg3)
        diverge     = 1.0 if (flow_dir != 0 and bbn_dir_now != 0
                              and flow_dir != bbn_dir_now) else 0.0

        self._prev_bbn_chg = bbn_chg1
        out[21] = diverge
        out[22] = bbn_chg1
        out[23] = bbn_accel

        # ── Group G: trap detection (ITM vs ATM disagreement)
        itm_dir = np.sign(itm_zone)
        atm_dir = np.sign(atm_zone)
        trap    = 1.0 if (itm_dir != 0 and atm_dir != 0
                          and itm_dir != atm_dir) else 0.0
        out[24] = trap
        out[25] = itm_dir   # trust ITM direction when trap active

        # ── Group H: BBN normalised features
        # Normalise BBN to ~0 mean within session (use first seen as anchor)
        if self._tick == 1:
            self._bbn_anchor = bbn
        bbn_norm = (bbn - self._bbn_anchor) / 100.0   # in hundreds of points

        if self._tick >= 6:
            p5_idx   = (self._tick - 6) % (self._bbn_win + 1)
            bbn_chg5 = bbn - self._bbn_buf[p5_idx]
        else:
            bbn_chg5 = 0.0

        out[26] = bbn_norm
        out[27] = bbn_chg1
        out[28] = bbn_chg3
        out[29] = bbn_chg5
        out[30] = bbn_dir_now

        return out   # caller must .copy() to retain

    def reset(self):
        self._bbn_buf[:] = 0
        self._out[:]     = 0
        self._tick       = 0
        self._prev_bbn_chg = 0.0
