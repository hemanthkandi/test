"""
Layer 3: Confidence + Context Engine
Applies rule-based filters on top of LSTM probabilities.
Maintains running state for divergence counters and OTM lead tracking.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple
from features import FEATURE_NAMES

# ── Output classes
CALL    = 0
NEUTRAL = 1
PUT     = 2
CLASS_LABELS = {CALL: "CALL", NEUTRAL: "NEUTRAL", PUT: "PUT"}

# ── Confidence thresholds
MIN_CONFIDENCE   = 0.60    # below this → output NEUTRAL regardless
BOOST_CAP        = 0.97    # max confidence after boosts


@dataclass
class EngineState:
    """
    Running counters maintained across ticks.
    Resets on session start.
    """
    divergence_ticks:    int   = 0
    otm_lead_tick:       int   = -99    # tick when OTM lead was last detected
    otm_lead_direction:  int   = 0      # +1 call, -1 put
    current_tick:        int   = 0
    last_direction:      int   = NEUTRAL
    direction_streak:    int   = 0      # consecutive same-direction outputs
    itm_agree_history:   list  = field(default_factory=list)  # last 5


@dataclass
class Prediction:
    """Final output of the confidence engine."""
    direction:     int      # CALL=0, NEUTRAL=1, PUT=2
    confidence:    float    # 0.0 – 1.0
    raw_proba:     np.ndarray    # (3,) from LSTM
    # Context flags
    trap_active:   bool
    itm_agree:     int           # -5 to +5
    sweep_score:   int           # -5 to +5
    otm_lead:      bool
    divergence:    bool
    diverge_ticks: int
    bbn:           float
    bbn_chg:       float
    tick:          int


def _feat(features: np.ndarray, name: str) -> float:
    """Look up feature value by name from the 31-feature vector."""
    idx = FEATURE_NAMES.index(name)
    return float(features[idx])


class ConfidenceEngine:
    """
    Stateful filter applied every tick.
    Takes LSTM output + extracted features → final Prediction.
    """

    def __init__(self):
        self.state = EngineState()

    def reset(self):
        self.state = EngineState()

    def evaluate(
        self,
        raw_proba:  np.ndarray,   # (3,) from LSTM: [P(CALL), P(NEUTRAL), P(PUT)]
        features:   np.ndarray,   # (N_FEATURES,) from Layer 1
        bbn:        float,
    ) -> Prediction:

        st  = self.state
        st.current_tick += 1
        t   = st.current_tick

        # ── Pull key features
        itm_agree      = int(_feat(features, "itm_agree"))       # -5 to +5
        near_itm       = int(_feat(features, "near_itm_agree"))  # -2 to +2
        far_itm        = int(_feat(features, "far_itm_agree"))   # -2 to +2
        otm_lead_score = _feat(features, "otm_lead_score")
        otm_lead_dir   = int(_feat(features, "otm_lead_dir"))    # +1/-1/0
        call_sweep     = int(_feat(features, "call_sweep"))      # 0-5
        put_sweep      = int(_feat(features, "put_sweep"))       # 0-5
        diverge_flag   = int(_feat(features, "divergence_flag")) # 0/1
        trap_flag      = int(_feat(features, "trap_flag"))       # 0/1
        trap_dir       = int(_feat(features, "trap_direction"))  # ITM direction
        bbn_chg        = _feat(features, "bbn_chg1")
        atm_zone       = _feat(features, "atm_zone")
        itm_zone       = _feat(features, "itm_zone")

        sweep_score = call_sweep - put_sweep   # -5 to +5

        # ── Update divergence counter
        if diverge_flag:
            st.divergence_ticks += 1
        else:
            st.divergence_ticks = 0

        # ── Detect OTM lead
        if abs(otm_lead_score) > 5000 and abs(atm_zone) < abs(otm_lead_score) * 0.3:
            # Far OTM active, ATM relatively calm → smart money loading
            st.otm_lead_tick      = t
            st.otm_lead_direction = otm_lead_dir

        otm_lead_active = (
            0 < (t - st.otm_lead_tick) <= 8   # detected in last 8 ticks
            and st.otm_lead_direction != 0
        )
        otm_atm_confirm = (
            otm_lead_active
            and np.sign(atm_zone) == st.otm_lead_direction
        )

        # ── Track ITM agreement history (last 5 ticks)
        st.itm_agree_history.append(itm_agree)
        if len(st.itm_agree_history) > 5:
            st.itm_agree_history.pop(0)
        itm_agree_trend = (
            st.itm_agree_history[-1] - st.itm_agree_history[0]
            if len(st.itm_agree_history) >= 2 else 0
        )

        # ── Start with LSTM base confidence
        lstm_class  = int(np.argmax(raw_proba))
        confidence  = float(raw_proba[lstm_class])
        direction   = lstm_class

        # ════════════════════════════════════════
        #  FILTER 1: ITM minimum threshold
        #  At least 2 of 5 ITM strikes must agree
        # ════════════════════════════════════════
        if direction != NEUTRAL:
            if abs(itm_agree) < 2:
                confidence *= 0.55   # ITM not convinced — soften signal

            elif abs(itm_agree) >= 4:
                confidence *= 1.25   # strong ITM agreement — boost

            # Near ITM more important than far ITM
            if abs(near_itm) == 2:
                confidence *= 1.15   # both nearest ITM strikes agree

        # ════════════════════════════════════════
        #  FILTER 2: Trap detection
        #  ITM vs ATM disagreement → trust ITM
        # ════════════════════════════════════════
        trap_active = bool(trap_flag)
        if trap_active:
            if direction != NEUTRAL:
                expected_dir = CALL if trap_dir > 0 else PUT
                if direction == expected_dir:
                    confidence *= 1.20   # LSTM agrees with ITM → boost
                else:
                    confidence *= 0.35   # LSTM agrees with trap (ATM) → penalise
                    direction   = expected_dir   # override to ITM direction
                    confidence  = max(confidence, 0.55)

        # ════════════════════════════════════════
        #  FILTER 3: Divergence duration
        #  BBN and flow disagree
        # ════════════════════════════════════════
        if diverge_flag:
            dticks = st.divergence_ticks
            if dticks <= 2:
                # Very fresh divergence — could be noise
                confidence *= 0.85
            elif 3 <= dticks <= 7:
                # Sweet spot — mechanical divergence likely to resolve
                # Flow direction is the predictor
                confidence *= 1.20
            elif 8 <= dticks <= 12:
                # Converging soon
                confidence *= 1.10
            else:
                # Diverged too long — may be real futures selling
                confidence *= 0.60

        # ════════════════════════════════════════
        #  FILTER 4: OTM lead confirmation
        #  Smart money loaded, ATM now confirming
        # ════════════════════════════════════════
        if otm_atm_confirm:
            otm_dir = CALL if st.otm_lead_direction > 0 else PUT
            if direction == otm_dir:
                confidence *= 1.40   # strongest boost — smart money + ATM agree
            else:
                confidence *= 0.50

        elif otm_lead_active and not otm_atm_confirm:
            # OTM lead detected but ATM not yet confirming
            otm_dir = CALL if st.otm_lead_direction > 0 else PUT
            if direction == otm_dir:
                confidence *= 1.10   # mild boost — lead signal, watch for confirm
            # No penalty — wait and see

        # ════════════════════════════════════════
        #  FILTER 5: Sweep score bonus
        # ════════════════════════════════════════
        if direction == CALL and call_sweep >= 4:
            confidence *= 1.35   # 4 or 5 OTM strikes call-sweeping
        elif direction == PUT and put_sweep >= 4:
            confidence *= 1.35
        elif direction == CALL and call_sweep >= 3:
            confidence *= 1.15
        elif direction == PUT and put_sweep >= 3:
            confidence *= 1.15

        # ════════════════════════════════════════
        #  FILTER 6: ITM agree trend (improving or worsening)
        # ════════════════════════════════════════
        if direction == CALL and itm_agree_trend > 0:
            confidence *= 1.10   # ITM getting more bullish tick by tick
        elif direction == CALL and itm_agree_trend < 0:
            confidence *= 0.90   # ITM weakening on call side
        elif direction == PUT and itm_agree_trend < 0:
            confidence *= 1.10
        elif direction == PUT and itm_agree_trend > 0:
            confidence *= 0.90

        # ════════════════════════════════════════
        #  FINAL: Apply threshold
        # ════════════════════════════════════════
        confidence = min(float(confidence), BOOST_CAP)

        if confidence < MIN_CONFIDENCE:
            direction  = NEUTRAL
            confidence = float(raw_proba[NEUTRAL])

        # ── Track streak
        if direction == st.last_direction and direction != NEUTRAL:
            st.direction_streak += 1
        else:
            st.direction_streak = 0
        st.last_direction = direction

        return Prediction(
            direction     = direction,
            confidence    = confidence,
            raw_proba     = raw_proba,
            trap_active   = trap_active,
            itm_agree     = itm_agree,
            sweep_score   = sweep_score,
            otm_lead      = otm_lead_active,
            divergence    = bool(diverge_flag),
            diverge_ticks = st.divergence_ticks,
            bbn           = bbn,
            bbn_chg       = bbn_chg,
            tick          = t,
        )
