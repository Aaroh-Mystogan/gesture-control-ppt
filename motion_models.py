"""Motion model zoo + window-level helpers shared by train.py, evaluate_ipn_events.py,
controller.py and webcam_motion_test.py.

Two kinds of model input:
  * "features": motion_features(window)   - RF, MLP, boosting, ensembles
  * "window":   the raw resampled window, flattened (T x 67) - TorchMotionClassifier
model_input() picks the right one, so every caller stays the same.

Mirror augmentation: flipping a window left-right (x -> -x in image space)
turns a throw to the left into a throw to the right, so swipe labels swap;
zoom and none keep their labels.
"""
import numpy as np

from features import MOTION_HZ, N_BASE, N_LANDMARKS, motion_features

MIRROR_LABELS = {"swipe_left": "swipe_right", "swipe_right": "swipe_left"}
N_SAMPLE = N_BASE + 3 * N_LANDMARKS            # 67 columns per resampled time step


# --------------------------------------------------------------------------
# Inputs + augmentation on raw windows
# --------------------------------------------------------------------------
def mirror_window(window):
    """(..., T, 67) raw window -> left-right mirrored copy (image x negated).
    Constant offsets don't matter: every motion feature uses differences."""
    w = np.array(window, dtype=np.float32, copy=True)
    w[..., 0] *= -1                    # wrist x
    w[..., N_BASE::3] *= -1            # x of all 21 landmarks
    return w


def mirror_labels(y):
    return np.array([MIRROR_LABELS.get(str(c), str(c)) for c in y])


def model_input(model, window):
    """What this model's predict_proba expects for one resampled window."""
    if getattr(model, "input_kind", "features") == "window":
        return np.asarray(window, np.float32).ravel()
    return motion_features(window)


def single_thread(model):
    """n_jobs=1 everywhere (event replay calls predict_proba many times in workers)."""
    stack = [model]
    while stack:
        m = stack.pop()
        if hasattr(m, "n_jobs"):
            try:
                m.set_params(n_jobs=1)
            except Exception:
                m.n_jobs = 1
        for attr in ("steps", "estimators_", "named_estimators_"):
            sub = getattr(m, attr, None)
            if isinstance(sub, dict):
                stack.extend(sub.values())
            elif isinstance(sub, list):
                stack.extend(s[1] if isinstance(s, tuple) else s for s in sub)
    return model


# --------------------------------------------------------------------------
# Feature-input models
# --------------------------------------------------------------------------
def make_feature_model(kind, seed, boost="hgb"):
    from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                                  VotingClassifier)
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True,
            max_iter=300, random_state=seed))
    if kind == "rf":
        return make_pipeline(StandardScaler(), RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed))
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
            early_stopping=False, random_state=seed)
    if kind == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=seed,
            n_jobs=4, verbose=-1)
    if kind == "ensemble":
        return VotingClassifier([("rf", make_feature_model("rf", seed)),
                                 ("mlp", make_feature_model("mlp", seed)),
                                 ("boost", make_feature_model(boost, seed))], voting="soft")
    raise ValueError(f"unknown model kind {kind!r}")


# --------------------------------------------------------------------------
# Sequence model: small 1D temporal CNN in PyTorch, sklearn-style wrapper
# --------------------------------------------------------------------------
def window_to_sequence(W):
    """(n, T, 67) raw windows -> (n, 65, T) channels:
    63 = 21 landmarks (x, y, z) relative to the wrist, in hand-lengths,
     2 = wrist trajectory (x, y) relative to the window start, in hand-lengths
         (keeps the arm motion a swipe is made of; relative-to-wrist alone loses it)."""
    W = np.asarray(W, np.float32)
    scale = np.median(W[:, :, 2], axis=1)[:, None, None]
    scale = np.maximum(scale, 1e-6)
    P = W[:, :, N_BASE:].reshape(len(W), W.shape[1], N_LANDMARKS, 3)
    rel = (P - P[:, :, :1]) / scale[..., None]
    traj = (P[:, :, 0, :2] - P[:, :1, 0, :2]) / scale
    seq = np.concatenate([rel.reshape(len(W), W.shape[1], -1), traj], axis=2)
    return np.transpose(seq, (0, 2, 1)).astype(np.float32)


def augment_sequences(seq, rng, mirror_p=0.5, rot_deg=15.0, scale_j=0.1, stretch=(0.8, 1.2)):
    """Batch augmentation on (n, 65, T) sequences. Returns (seq, mirrored_mask)."""
    n, c, T = seq.shape
    out = seq.copy()
    xs, ys = np.r_[np.arange(0, 63, 3), 63], np.r_[np.arange(1, 63, 3), 64]   # x/y channels
    mir = rng.random(n) < mirror_p
    out[np.ix_(mir, xs)] *= -1
    a = np.deg2rad(rng.uniform(-rot_deg, rot_deg, n))[:, None, None]
    x, y = out[:, xs].copy(), out[:, ys].copy()
    out[:, xs] = np.cos(a) * x - np.sin(a) * y
    out[:, ys] = np.sin(a) * x + np.cos(a) * y
    out *= rng.uniform(1 - scale_j, 1 + scale_j, n)[:, None, None]
    # time stretch anchored at the window end (the decision moment)
    f = rng.uniform(*stretch, n)
    t = np.arange(T, dtype=np.float32)
    for i in range(n):
        src = np.clip((T - 1) - ((T - 1) - t) * f[i], 0, T - 1)
        lo = np.floor(src).astype(int)
        hi = np.minimum(lo + 1, T - 1)
        wgt = (src - lo)[None]
        out[i] = out[i][:, lo] * (1 - wgt) + out[i][:, hi] * wgt
    return out.astype(np.float32), mir


class TorchMotionClassifier:
    """sklearn-like: fit(X, y) / predict_proba(X) / classes_, where each row of X
    is a flattened raw window (T x 67). Trains on GPU if available; inference on
    CPU. Pickles via state_dict, so joblib bundles work."""

    input_kind = "window"

    def __init__(self, epochs=40, batch_size=128, lr=2e-3, weight_decay=1e-3, width=96,
                 dropout=0.3, augment=True, seed=0, device=None):
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.weight_decay, self.width, self.dropout = weight_decay, width, dropout
        self.augment, self.seed, self.device = augment, seed, device
        self.net_ = None

    # -- network --
    def _build(self, n_in, n_out):
        import torch
        import torch.nn as nn
        w, dropout = self.width, self.dropout

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.body = nn.Sequential(
                    nn.BatchNorm1d(n_in),
                    nn.Conv1d(n_in, w, 3, padding=1), nn.BatchNorm1d(w), nn.ReLU(),
                    nn.Conv1d(w, w, 3, padding=1), nn.BatchNorm1d(w), nn.ReLU(),
                    nn.Conv1d(w, 2 * w, 3, padding=2, dilation=2), nn.BatchNorm1d(2 * w), nn.ReLU(),
                    nn.Conv1d(2 * w, 2 * w, 3, padding=4, dilation=4), nn.BatchNorm1d(2 * w), nn.ReLU())
                s.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * w, n_out))

            def forward(s, x):
                h = s.body(x)
                return s.head(torch.cat([h.mean(2), h.amax(2)], 1))

        return Net()

    def _windows(self, X):
        X = np.asarray(X, np.float32)
        return X.reshape(len(X), -1, N_SAMPLE)

    def fit(self, X, y):
        import torch
        import torch.nn.functional as F
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y)
        swap = np.searchsorted(self.classes_, mirror_labels(self.classes_))
        seq = window_to_sequence(self._windows(X))
        self.T_ = seq.shape[2]
        net = self._build(seq.shape[1], len(self.classes_)).to(dev)
        counts = np.bincount(yi, minlength=len(self.classes_))
        wts = torch.tensor((counts.max() / counts) ** 0.5, dtype=torch.float32, device=dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = self.epochs * int(np.ceil(len(seq) / self.batch_size))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        net.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(seq))
            for b in range(0, len(seq), self.batch_size):
                idx = order[b:b + self.batch_size]
                if len(idx) < 2:
                    continue
                xb, lab = seq[idx], yi[idx].copy()
                if self.augment:
                    xb, mir = augment_sequences(xb, rng)
                    lab[mir] = swap[lab[mir]]                    # mirrored swipes swap labels
                xt = torch.from_numpy(xb).to(dev)
                lt = torch.from_numpy(lab).long().to(dev)
                loss = F.cross_entropy(net(xt), lt, weight=wts, label_smoothing=0.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        self.net_ = net.cpu().eval()
        self.n_in_ = seq.shape[1]
        return self

    def predict_proba(self, X):
        import torch
        torch.set_num_threads(1)
        seq = window_to_sequence(self._windows(X))
        out = []
        with torch.no_grad():
            for b in range(0, len(seq), 2048):
                out.append(torch.softmax(self.net_(torch.from_numpy(seq[b:b + 2048])), 1).numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes_)))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    # -- pickling via state_dict --
    def __getstate__(self):
        d = dict(self.__dict__)
        if self.net_ is not None:
            d["net_"] = {k: v.cpu() for k, v in self.net_.state_dict().items()}
        return d

    def __setstate__(self, d):
        state = d.get("net_")
        self.__dict__.update(d)
        if isinstance(state, dict):
            self.net_ = self._build(self.n_in_, len(self.classes_))
            self.net_.load_state_dict(state)
            self.net_.eval()


def make_model(kind, seed, boost="hgb", epochs=40):
    if kind == "cnn":
        return TorchMotionClassifier(epochs=epochs, seed=seed)
    return make_feature_model(kind, seed, boost)


__all__ = ["MIRROR_LABELS", "mirror_window", "mirror_labels", "model_input", "single_thread",
           "make_model", "window_to_sequence", "augment_sequences", "TorchMotionClassifier",
           "MOTION_HZ"]
