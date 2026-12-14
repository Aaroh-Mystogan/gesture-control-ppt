"""Learned hand-shape classifier (replaces the hand-written rules in final_gestures.py).

Input : 21 hand landmarks of ONE frame, x/y in pixels (or any consistent unit), UNMIRRORED frame.
Output: one of CLASSES = none, next, prev, ok, write, fist (+ a confidence).

Features are invariant to where the hand is and how big it is (centre on the wrist, divide by the
wrist-to-middle-knuckle distance). They are NOT mirrored by handedness, because next/prev are defined
by thumb direction in the image. Training mirrors the image on purpose (flip augmentation) and swaps
the labels next<->prev, so the model works for left and right hands.
"""
import numpy as np

from final_gestures import CLASSES

FLIP = {"next": "prev", "prev": "next"}
WRIST, THUMB_MCP, THUMB_TIP, INDEX_MCP, INDEX_PIP, INDEX_TIP = 0, 2, 4, 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP, RING_PIP, RING_TIP, PINKY_PIP, PINKY_TIP = 9, 10, 12, 14, 16, 18, 20


def features(P):
    """P: (N, 21, 2) -> (N, 49) float32."""
    P = np.asarray(P, np.float32)
    C = P - P[:, :1]
    s = np.maximum(np.linalg.norm(C[:, MIDDLE_MCP], axis=1), 1e-6)
    Z = C / s[:, None, None]
    d = lambda a, b: np.linalg.norm(Z[:, a] - Z[:, b], axis=1)
    ext = [d(t, WRIST) / np.maximum(d(p, WRIST), 1e-6)
           for t, p in ((INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP), (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP))]
    extra = np.stack(ext + [d(THUMB_TIP, INDEX_TIP), d(THUMB_TIP, INDEX_MCP),
                            Z[:, THUMB_TIP, 0] - Z[:, THUMB_MCP, 0]], axis=1)
    return np.concatenate([Z.reshape(len(P), -1), extra], axis=1).astype(np.float32)


def augment(P, y, rng, max_rot_deg=12.0, noise=0.01):
    """Returns P and y plus a mirrored copy (labels next<->prev swapped) and a randomly rotated copy."""
    P = np.asarray(P, np.float32)
    y = np.asarray(y, dtype=object)
    flipP = P.copy()
    flipP[..., 0] *= -1
    flipy = np.array([FLIP.get(v, v) for v in y], dtype=object)
    Pa, ya = np.concatenate([P, flipP]), np.concatenate([y, flipy])
    th = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg, len(Pa)))
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    R = Pa.copy()
    R[..., 0], R[..., 1] = c * Pa[..., 0] - s * Pa[..., 1], s * Pa[..., 0] + c * Pa[..., 1]
    R += rng.normal(0, noise, R.shape).astype(np.float32) * (np.abs(Pa).max(axis=(1, 2), keepdims=True) + 1e-6)
    return np.concatenate([Pa, R]), np.concatenate([ya, ya])


class PoseClassifier:
    """Wraps a fitted sklearn pipeline. predict(P) -> labels (strings) with a confidence floor."""

    def __init__(self, model, conf=0.8, name=""):
        self.model, self.conf, self.name = model, float(conf), name

    def proba(self, P):
        return self.model.predict_proba(features(P))

    def predict(self, P):
        pr = self.proba(P)
        cls = np.asarray(self.model.classes_, dtype=object)
        lab = cls[pr.argmax(1)]
        lab[pr.max(1) < self.conf] = "none"
        return lab
