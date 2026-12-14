"""Rule-based recognition + hold logic for the FINAL gesture set (no model training).

One module shared by the live demo (gesture_demo.py) and the own-data evaluation
(evaluate_own.py), so what you see live is exactly what gets measured.

Gestures (all held hand shapes, no motion):
  next     thumb pointing sideways to the person's OWN right (fist, thumb out)
  prev     thumb pointing sideways to the person's OWN left
  pen_on   OK sign, held ~2 s
  write    index finger up (pen mode only): the fingertip draws red ink
  pen_off  fist held ~2 s (pen mode only): pen off + erase all ink
Everything else is "none" (an upright thumb counts as none).

Camera convention: frames are NOT mirrored (the same as record_own.py and the
training data). In such a frame the person's right is on the image's LEFT, so
"thumb to own right" means thumb tip left of the thumb base in the image.
"""
from dataclasses import dataclass, field

import numpy as np

CLASSES = ("none", "next", "prev", "ok", "write", "fist")     # per-frame shapes
WRIST, THUMB_MCP, THUMB_TIP, INDEX_MCP, INDEX_PIP, INDEX_TIP = 0, 2, 4, 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP, PINKY_PIP, PINKY_TIP = 14, 16, 18, 20


@dataclass
class Rules:
    # Thresholds: set from hand geometry, then checked on HaGRID with a person-grouped split
    # (half the people to choose them, the other half to report). No model is trained.
    curled: float = 1.05          # finger counts as curled if tip/pip distance from wrist < this
    extended: float = 1.12        # ... as extended if > this (in between = undecided -> none)
    thumb_out: float = 0.55       # thumb tip this far (x hand size) from the index base = thumb is out
    thumb_horizontal: float = 1.0    # |dy| <= this * |dx| for a sideways thumb (45 deg)
    ok_pinch: float = 0.30        # thumb tip to index tip (x hand size) for the OK sign
    write_tilt: float = 1.2       # |dx| <= this * |dy| for an upright index finger (about 50 deg)


def _hand_size(P):
    return np.linalg.norm(P[..., MIDDLE_MCP, :] - P[..., WRIST, :], axis=-1)


def classify_batch(P, rules=Rules()):
    """P: (N, 21, 2) landmark positions in PIXELS (x right, y down), UNMIRRORED frame.
    Returns an array of N labels from CLASSES."""
    P = np.asarray(P, dtype=np.float32)
    n = len(P)
    s = np.maximum(_hand_size(P), 1e-6)
    d = lambda a, b: np.linalg.norm(P[:, a] - P[:, b], axis=1)
    ratio = lambda tip, pip: d(tip, WRIST) / np.maximum(d(pip, WRIST), 1e-6)
    r = np.stack([ratio(INDEX_TIP, INDEX_PIP), ratio(MIDDLE_TIP, MIDDLE_PIP),
                  ratio(RING_TIP, RING_PIP), ratio(PINKY_TIP, PINKY_PIP)], axis=1)
    curled, ext = r < rules.curled, r > rules.extended
    th = (P[:, THUMB_TIP] - P[:, THUMB_MCP]) / s[:, None]
    thumb_out = d(THUMB_TIP, INDEX_MCP) / s > rules.thumb_out
    ix = (P[:, INDEX_TIP] - P[:, INDEX_MCP]) / s[:, None]

    out = np.full(n, "none", dtype=object)
    fist_like = curled.all(axis=1)
    sideways = fist_like & thumb_out & (np.abs(th[:, 1]) <= rules.thumb_horizontal * np.abs(th[:, 0]))
    out[fist_like & ~thumb_out] = "fist"
    out[sideways & (th[:, 0] < 0)] = "next"       # tip left of base in the raw frame = own right
    out[sideways & (th[:, 0] > 0)] = "prev"
    ok = (d(THUMB_TIP, INDEX_TIP) / s < rules.ok_pinch) & ext[:, 1:].all(axis=1)
    out[ok] = "ok"
    write = (ext[:, 0] & curled[:, 1:].all(axis=1) & (ix[:, 1] < 0)
             & (np.abs(ix[:, 0]) <= rules.write_tilt * np.abs(ix[:, 1])))
    out[write] = "write"
    return out


def classify(landmarks, w, h, rules=Rules()):
    """One hand: landmarks (21, 3) normalised (x, y in 0..1) -> label from CLASSES."""
    P = np.asarray(landmarks, dtype=np.float32)[:, :2] * np.array([w, h], dtype=np.float32)
    return str(classify_batch(P[None], rules)[0])


# ---------------------------------------------------------------------------
# Hold logic: per-frame labels -> rare, deliberate actions
# ---------------------------------------------------------------------------
@dataclass
class LogicConfig:
    hold_s: dict = field(default_factory=lambda: {
        "next": 0.8, "prev": 0.8, "ok": 2.0, "fist": 2.0, "write": 0.3})
    grace_s: float = 0.25         # a flicker of this length does not reset the hold
    cooldown_s: float = 1.0
    opposite_block_s: float = 1.5     # after next, prev is ignored this long (and vice versa)


class GestureLogic:
    """Feed (t, label) every frame (label None / 'none' when there is no hand).

    update() returns a dict: {"action": str|None, "shape": str, "progress": 0..1,
    "pen": bool, "writing": bool}. Actions: next, prev, pen_on, pen_off_erase.
    While pen mode is on and the index finger is up, "writing" is True (ink is drawn)."""

    def __init__(self, cfg=LogicConfig()):
        self.cfg = cfg
        self.pen = False
        self.shape, self.since, self.last_seen = "none", 0.0, 0.0
        self.latched = False
        self.last_action, self.last_action_t = None, -1e9

    def _usable(self, shape):
        if shape in ("next", "prev"):
            return True
        if shape == "ok":
            return not self.pen
        if shape in ("fist", "write"):
            return self.pen
        return False

    def update(self, t, label):
        c = self.cfg
        shape = label if label in c.hold_s and self._usable(label) else "none"
        if shape != "none":
            if shape != self.shape:
                self.shape, self.since, self.latched = shape, t, False
            self.last_seen = t
        elif self.shape != "none" and t - self.last_seen > c.grace_s:
            self.shape, self.latched = "none", False
        action, progress = None, 0.0
        if self.shape != "none":
            need = c.hold_s[self.shape]
            progress = min(1.0, (t - self.since) / need) if not self.latched else 1.0
            ready = (t - self.since) >= need and not self.latched
            cooling = t - self.last_action_t < c.cooldown_s
            if self.shape == "write":
                pass                                        # continuous, never an action
            elif ready and not cooling:
                a = {"next": "next", "prev": "prev", "ok": "pen_on", "fist": "pen_off_erase"}[self.shape]
                opposite = {"next": "prev", "prev": "next"}.get(a)
                blocked = (self.last_action == opposite and opposite is not None
                           and t - self.last_action_t < c.opposite_block_s)
                if not blocked:
                    action = a
                    self.latched = True
                    self.last_action, self.last_action_t = a, t
                    if a == "pen_on":
                        self.pen = True
                    elif a == "pen_off_erase":
                        self.pen = False
        writing = self.pen and self.shape == "write" and (t - self.since) >= c.hold_s["write"]
        return {"action": action, "shape": self.shape, "progress": progress,
                "pen": self.pen, "writing": writing}


class StillnessFilter:
    """Deliberate holds are still; natural talking gestures move. Tracks how fast the hand centre moves
    (in hand sizes per second, smoothed) so a shape only counts while the hand is held steady."""

    def __init__(self, tau=0.25):
        self.tau, self.prev, self.speed = tau, None, 0.0

    def update(self, t, P):
        """P: (21, 2) landmark pixels or None. Returns the smoothed speed (hand sizes / s)."""
        if P is None:
            self.prev, self.speed = None, 0.0
            return self.speed
        c = P[[0, 5, 9, 13, 17]].mean(axis=0)
        size = max(float(np.linalg.norm(P[MIDDLE_MCP] - P[WRIST])), 1e-6)
        if self.prev is not None and 0 < t - self.prev[0] <= 0.5:
            dt = t - self.prev[0]
            v = float(np.linalg.norm(c - self.prev[1])) / (size * dt)
            a = 1 - np.exp(-dt / self.tau)
            self.speed += a * (v - self.speed)
        self.prev = (t, c)
        return self.speed


def hand_speed(t, P):
    """Batch version over a recording: P (N, 21, 2) with NaN rows where no hand -> speed array (N,)."""
    f, out = StillnessFilter(), np.zeros(len(t))
    for i in range(len(t)):
        out[i] = f.update(float(t[i]), None if np.isnan(P[i, 0, 0]) else P[i])
    return out
