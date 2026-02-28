"""
Layer 2: LSTM Sequence Learning Engine
- Lightweight 2-layer LSTM (pure numpy inference, no framework overhead)
- Training uses PyTorch (GPU if available, else CPU)
- Inference uses exported numpy weights — zero framework dependency at runtime
- Memory footprint < 5MB for model weights
"""

import numpy as np
import os
import time
import pickle
from pathlib import Path
from typing import Tuple, Optional

from features import N_FEATURES, FEATURE_NAMES

# ── Model hyperparameters (tuned for speed vs accuracy balance)
SEQ_LEN      = 20      # ticks in one sequence (~60 seconds)
HIDDEN1      = 64      # LSTM layer 1 units  (was 128 — halved for CPU speed)
HIDDEN2      = 32      # LSTM layer 2 units
DENSE_UNITS  = 16      # Dense layer units
N_CLASSES    = 3       # CALL=0, NEUTRAL=1, PUT=2
LOOKAHEAD    = 5       # ticks ahead for label generation
BBN_MOVE_THR = 15.0    # points threshold for CALL/PUT label

MODEL_PATH   = Path("/tmp/bn_lstm_weights.pkl")
SCALER_PATH  = Path("/tmp/bn_scaler.pkl")


# ═══════════════════════════════════════════════════════════
#  PURE NUMPY LSTM INFERENCE
#  No PyTorch/TF at runtime → fast, low memory
# ═══════════════════════════════════════════════════════════

def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0,
                    1 / (1 + np.exp(-x)),
                    np.exp(x) / (1 + np.exp(x)))

def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


class LSTMCell:
    """Single LSTM cell — pure numpy, operates on 1D vectors."""
    __slots__ = ('Wf','Wi','Wo','Wg','bf','bi','bo','bg','_h','_c')

    def __init__(self, input_size: int, hidden_size: int):
        s = 1 / np.sqrt(hidden_size)
        n = input_size + hidden_size
        self.Wf = np.random.uniform(-s, s, (hidden_size, n)).astype(np.float32)
        self.Wi = np.random.uniform(-s, s, (hidden_size, n)).astype(np.float32)
        self.Wo = np.random.uniform(-s, s, (hidden_size, n)).astype(np.float32)
        self.Wg = np.random.uniform(-s, s, (hidden_size, n)).astype(np.float32)
        self.bf = np.ones( hidden_size, dtype=np.float32)
        self.bi = np.zeros(hidden_size, dtype=np.float32)
        self.bo = np.zeros(hidden_size, dtype=np.float32)
        self.bg = np.zeros(hidden_size, dtype=np.float32)
        self._h = np.zeros(hidden_size, dtype=np.float32)
        self._c = np.zeros(hidden_size, dtype=np.float32)

    def reset(self):
        self._h[:] = 0
        self._c[:] = 0

    def step(self, x: np.ndarray) -> np.ndarray:
        """One timestep. x shape: (input_size,). Returns h shape: (hidden_size,)"""
        xh = np.concatenate([x, self._h])
        f  = sigmoid(self.Wf @ xh + self.bf)
        i  = sigmoid(self.Wi @ xh + self.bi)
        o  = sigmoid(self.Wo @ xh + self.bo)
        g  = tanh(   self.Wg @ xh + self.bg)
        self._c = f * self._c + i * g
        self._h = o * tanh(self._c)
        return self._h


class NumpyLSTMModel:
    """
    2-layer LSTM + Dense → Softmax.
    Pure numpy inference. Load weights exported from PyTorch training.
    """
    __slots__ = ('lstm1','lstm2','W_dense','b_dense','W_out','b_out','scaler')

    def __init__(self):
        self.lstm1   = LSTMCell(N_FEATURES, HIDDEN1)
        self.lstm2   = LSTMCell(HIDDEN1, HIDDEN2)
        self.W_dense = np.random.randn(DENSE_UNITS, HIDDEN2).astype(np.float32) * 0.01
        self.b_dense = np.zeros(DENSE_UNITS, dtype=np.float32)
        self.W_out   = np.random.randn(N_CLASSES, DENSE_UNITS).astype(np.float32) * 0.01
        self.b_out   = np.zeros(N_CLASSES, dtype=np.float32)
        self.scaler  = None   # set after training

    def predict_proba(self, seq: np.ndarray) -> np.ndarray:
        """
        seq shape: (SEQ_LEN, N_FEATURES)
        Returns: (N_CLASSES,) probabilities
        """
        self.lstm1.reset()
        self.lstm2.reset()
        x = seq.astype(np.float32)
        if self.scaler is not None:
            x = (x - self.scaler['mean']) / (self.scaler['std'] + 1e-8)
        h = None
        for t in range(SEQ_LEN):
            h1 = self.lstm1.step(x[t])
            h  = self.lstm2.step(h1)
        dense = relu(self.W_dense @ h + self.b_dense)
        logit = self.W_out @ dense + self.b_out
        return softmax(logit)

    def save(self, path: Path = MODEL_PATH):
        weights = {
            'lstm1_Wf': self.lstm1.Wf, 'lstm1_Wi': self.lstm1.Wi,
            'lstm1_Wo': self.lstm1.Wo, 'lstm1_Wg': self.lstm1.Wg,
            'lstm1_bf': self.lstm1.bf, 'lstm1_bi': self.lstm1.bi,
            'lstm1_bo': self.lstm1.bo, 'lstm1_bg': self.lstm1.bg,
            'lstm2_Wf': self.lstm2.Wf, 'lstm2_Wi': self.lstm2.Wi,
            'lstm2_Wo': self.lstm2.Wo, 'lstm2_Wg': self.lstm2.Wg,
            'lstm2_bf': self.lstm2.bf, 'lstm2_bi': self.lstm2.bi,
            'lstm2_bo': self.lstm2.bo, 'lstm2_bg': self.lstm2.bg,
            'W_dense': self.W_dense, 'b_dense': self.b_dense,
            'W_out':   self.W_out,   'b_out':   self.b_out,
            'scaler':  self.scaler,
        }
        with open(path, 'wb') as f:
            pickle.dump(weights, f, protocol=4)

    def load(self, path: Path = MODEL_PATH) -> bool:
        if not path.exists():
            return False
        with open(path, 'rb') as f:
            w = pickle.load(f)
        self.lstm1.Wf = w['lstm1_Wf']; self.lstm1.Wi = w['lstm1_Wi']
        self.lstm1.Wo = w['lstm1_Wo']; self.lstm1.Wg = w['lstm1_Wg']
        self.lstm1.bf = w['lstm1_bf']; self.lstm1.bi = w['lstm1_bi']
        self.lstm1.bo = w['lstm1_bo']; self.lstm1.bg = w['lstm1_bg']
        self.lstm2.Wf = w['lstm2_Wf']; self.lstm2.Wi = w['lstm2_Wi']
        self.lstm2.Wo = w['lstm2_Wo']; self.lstm2.Wg = w['lstm2_Wg']
        self.lstm2.bf = w['lstm2_bf']; self.lstm2.bi = w['lstm2_bi']
        self.lstm2.bo = w['lstm2_bo']; self.lstm2.bg = w['lstm2_bg']
        self.W_dense  = w['W_dense'];  self.b_dense  = w['b_dense']
        self.W_out    = w['W_out'];    self.b_out    = w['b_out']
        self.scaler   = w.get('scaler')
        return True


# ═══════════════════════════════════════════════════════════
#  PYTORCH TRAINING  (only imported when training)
# ═══════════════════════════════════════════════════════════

def train_model(
    sequences: np.ndarray,       # (N, SEQ_LEN, N_FEATURES)
    labels:    np.ndarray,       # (N,) int  0=CALL 1=NEUTRAL 2=PUT
    print_fn = print,
) -> NumpyLSTMModel:
    """
    Train using PyTorch, export weights to NumpyLSTMModel.
    Falls back to sklearn GBM if PyTorch unavailable.
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader
        return _train_pytorch(sequences, labels, print_fn)
    except ImportError:
        print_fn("⚠  PyTorch not found — using GBM fallback trainer")
        return _train_gbm_fallback(sequences, labels, print_fn)


class _TorchLSTM(object):
    pass  # defined inside function to avoid import at module level


def _train_pytorch(sequences, labels, print_fn) -> NumpyLSTMModel:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_fn(f"   PyTorch device : {device}")

    # ── Normalise
    mean = sequences.mean(axis=(0,1), keepdims=True).astype(np.float32)
    std  = sequences.std( axis=(0,1), keepdims=True).astype(np.float32) + 1e-8
    X_n  = ((sequences - mean) / std).astype(np.float32)
    scaler = {'mean': mean[0,0], 'std': std[0,0]}

    # ── Time-based train/val split (NO random shuffle)
    split = int(len(X_n) * 0.85)
    X_tr, X_va = X_n[:split], X_n[split:]
    y_tr, y_va = labels[:split], labels[split:]

    # ── Class weights to handle imbalance
    counts  = np.bincount(y_tr, minlength=3)
    weights = (len(y_tr) / (3 * counts + 1)).astype(np.float32)
    w_t     = torch.tensor(weights).to(device)

    class TorchModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm1  = nn.LSTM(N_FEATURES, HIDDEN1, batch_first=True)
            self.drop1  = nn.Dropout(0.2)
            self.lstm2  = nn.LSTM(HIDDEN1, HIDDEN2, batch_first=True)
            self.drop2  = nn.Dropout(0.2)
            self.dense  = nn.Linear(HIDDEN2, DENSE_UNITS)
            self.out    = nn.Linear(DENSE_UNITS, N_CLASSES)

        def forward(self, x):
            o1, _ = self.lstm1(x)
            o1    = self.drop1(o1)
            o2, (hn, _) = self.lstm2(o1)
            h     = self.drop2(hn[-1])
            d     = torch.relu(self.dense(h))
            return self.out(d)

    model     = TorchModel().to(device)
    criterion = nn.CrossEntropyLoss(weight=w_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.7)

    ds_tr = TensorDataset(
        torch.tensor(X_tr),
        torch.tensor(y_tr, dtype=torch.long)
    )
    loader = DataLoader(ds_tr, batch_size=64, shuffle=False, pin_memory=False)

    EPOCHS = 20
    best_val_acc = 0.0
    best_state   = None

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        # Validation
        model.eval()
        with torch.no_grad():
            xv = torch.tensor(X_va).to(device)
            yv = torch.tensor(y_va, dtype=torch.long).to(device)
            pv = model(xv).argmax(dim=1)
            val_acc = (pv == yv).float().mean().item()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print_fn(f"   Epoch {epoch+1:>2}/{EPOCHS}  "
                 f"loss={total_loss/len(loader):.4f}  "
                 f"val_acc={val_acc:.2%}"
                 + (" ← best" if val_acc == best_val_acc else ""))

    # ── Load best weights
    model.load_state_dict(best_state)
    print_fn(f"\n   Best val accuracy : {best_val_acc:.2%}")

    # ── Export to NumpyLSTMModel
    nm   = NumpyLSTMModel()
    sd   = best_state

    def t(key): return sd[key].numpy().astype(np.float32)

    # PyTorch LSTM weight layout: [hidden*4, input+hidden]
    # Gates order: input(i), forget(f), cell(g), output(o)
    # Our layout:  forget, input, output, cell
    def split_gates(W_ih, W_hh, b_ih, b_hh, h):
        n_in = W_ih.shape[1]
        W    = np.concatenate([W_ih, W_hh], axis=1)
        b    = b_ih + b_hh
        Wi = W[0*h:1*h];   bi = b[0*h:1*h]
        Wf = W[1*h:2*h];   bf = b[1*h:2*h]
        Wg = W[2*h:3*h];   bg = b[2*h:3*h]
        Wo = W[3*h:4*h];   bo = b[3*h:4*h]
        return Wf,Wi,Wo,Wg, bf,bi,bo,bg

    (nm.lstm1.Wf, nm.lstm1.Wi, nm.lstm1.Wo, nm.lstm1.Wg,
     nm.lstm1.bf, nm.lstm1.bi, nm.lstm1.bo, nm.lstm1.bg) = split_gates(
        t('lstm1.weight_ih_l0'), t('lstm1.weight_hh_l0'),
        t('lstm1.bias_ih_l0'),   t('lstm1.bias_hh_l0'), HIDDEN1)

    (nm.lstm2.Wf, nm.lstm2.Wi, nm.lstm2.Wo, nm.lstm2.Wg,
     nm.lstm2.bf, nm.lstm2.bi, nm.lstm2.bo, nm.lstm2.bg) = split_gates(
        t('lstm2.weight_ih_l0'), t('lstm2.weight_hh_l0'),
        t('lstm2.bias_ih_l0'),   t('lstm2.bias_hh_l0'), HIDDEN2)

    nm.W_dense = t('dense.weight')
    nm.b_dense = t('dense.bias')
    nm.W_out   = t('out.weight')
    nm.b_out   = t('out.bias')
    nm.scaler  = scaler

    return nm


def _train_gbm_fallback(sequences, labels, print_fn) -> NumpyLSTMModel:
    """
    Fallback: flatten sequences → GradientBoosting.
    Exports decision boundary as a pseudo-LSTM via calibrated weights.
    """
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler as SKScaler
    from sklearn.multiclass import OneVsRestClassifier

    print_fn("   Using GBM fallback (no PyTorch)")
    X_flat = sequences.reshape(len(sequences), -1)
    split  = int(len(X_flat) * 0.85)
    X_tr, X_va = X_flat[:split], X_flat[split:]
    y_tr, y_va = labels[:split],  labels[split:]

    sc = SKScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_va_s = sc.transform(X_va)

    gbm = GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.08,
        max_depth=4, subsample=0.8, random_state=42
    )
    gbm.fit(X_tr_s, y_tr)
    acc = (gbm.predict(X_va_s) == y_va).mean()
    print_fn(f"   GBM val accuracy : {acc:.2%}")

    # Wrap GBM in NumpyLSTMModel shell with a predict override
    nm = NumpyLSTMModel()
    nm._gbm    = gbm
    nm._sk_sc  = sc
    nm._use_gbm = True

    orig_predict = nm.predict_proba
    def gbm_predict(seq):
        x = seq.reshape(1, -1)
        x = nm._sk_sc.transform(x)
        return nm._gbm.predict_proba(x)[0].astype(np.float32)
    nm.predict_proba = gbm_predict

    return nm


# ── Label generation helper
def make_labels(bbn_series: np.ndarray, lookahead: int = LOOKAHEAD,
                threshold: float = BBN_MOVE_THR) -> np.ndarray:
    """
    0 = CALL  (BBN rises > threshold in next lookahead ticks)
    1 = NEUTRAL
    2 = PUT   (BBN falls > threshold in next lookahead ticks)
    """
    n      = len(bbn_series)
    labels = np.ones(n, dtype=np.int64)   # default NEUTRAL
    for i in range(n - lookahead):
        move = bbn_series[i + lookahead] - bbn_series[i]
        if   move >  threshold: labels[i] = 0   # CALL
        elif move < -threshold: labels[i] = 2   # PUT
    return labels


def build_sequences(feature_matrix: np.ndarray,
                    seq_len: int = SEQ_LEN) -> np.ndarray:
    """
    Sliding window over feature matrix.
    Input:  (T, N_FEATURES)
    Output: (T - seq_len, seq_len, N_FEATURES)
    """
    T = len(feature_matrix)
    if T < seq_len:
        return np.empty((0, seq_len, N_FEATURES), dtype=np.float32)
    n   = T - seq_len
    out = np.empty((n, seq_len, N_FEATURES), dtype=np.float32)
    for i in range(n):
        out[i] = feature_matrix[i:i + seq_len]
    return out
