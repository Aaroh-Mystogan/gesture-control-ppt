"""Decision layer: turns noisy per-frame predictions into rare, deliberate actions.

Kept separate from the webcam loop so it can be unit-tested and reused by the
offline evaluation on your own recordings. Every layer can be switched off for
the ablation table (classifier only -> +persistence -> +pose gate -> +cooldown).
"""
from collections import deque
from dataclasses import dataclass, field


# Old motion mapping (1D CNN, IPN throws), used only by the CNN evaluation/debug tools.
# Image-space direction: IPN "throw left" = toward the person's own left.
SWIPE_ACTIONS = {"swipe_left": "next", "swipe_right": "prev"}


@dataclass
class GateConfig:
    pose_threshold: float = 0.8
    # Motion operating point chosen on IPN (evaluate_ipn_events.py, out-of-fold:
    # best detection with <= 1 false trigger/min during non-gesture time).
    # A model file can carry its own ("gate" in the bundle), which then wins.
    motion_threshold: float = 0.5
    hold_s: float = 0.8              # static pose must be held this long
    motion_confirm_s: float = 0.10   # same confident motion label for this long
    cooldown_s: float = 1.0
    # After an action, its OPPOSITE (next<->prev) is blocked this long, so the
    # return stroke of a gesture doesn't undo it.
    opposite_block_s: float = 1.5
    opposite_actions: dict = field(default_factory=lambda: {"next": "prev", "prev": "next"})
    # Require this pose for most of a swipe window (None = no pose gate).
    swipe_pose: str | None = "palm"
    swipe_pose_fraction: float = 0.5
    zoom_pose: str | None = None
    # Project gesture set (user decision 2026-11-27): ALL commands are held hand
    # shapes, no motion detection. Pose class -> action, fires once per hold (hold_s):
    #   two_right = fist with index + middle out pointing to the person's OWN right
    #   two_left  = same, pointing to their own left;  fist = erase all ink.
    # "point" (index finger, traced) = highlight: a continuous mode, not built yet.
    static_actions: dict = field(default_factory=lambda: {
        "two_right": "next",
        "two_left": "prev",
        "fist": "erase",
    })
    # Motion class -> action: EMPTY by default (no motion detection in the app).
    # The swipe CNN is kept for the model comparison; its tools pass SWIPE_ACTIONS.
    motion_actions: dict = field(default_factory=dict)
    use_persistence: bool = True
    use_pose_gate: bool = True
    use_cooldown: bool = True
    use_opposite_block: bool = True


class Gate:
    def __init__(self, cfg: GateConfig, pose_negative="no_gesture",
                 motion_negative="none", window_s=1.0):
        self.cfg = cfg
        self.pose_negative = pose_negative
        self.motion_negative = motion_negative
        self.window_s = window_s
        self.poses = deque()          # (t, label, conf)
        self.motion_streak = (None, None)   # (label, start time)
        self.last_action_t = -1e9
        self.last_action = None
        self.latched_pose = None      # static pose that already fired

    def _confident_pose(self, label, conf):
        return label if (label != self.pose_negative
                         and conf >= self.cfg.pose_threshold) else None

    def _pose_fraction(self, t_now, wanted):
        rec = [lab for (t, lab, c) in self.poses if t >= t_now - self.window_s]
        if not rec:
            return 0.0
        return sum(1 for lab in rec if lab == wanted) / len(rec)

    def _held(self, t_now, label):
        if not self.cfg.use_persistence:
            return True
        span = [p for p in self.poses if p[0] >= t_now - self.cfg.hold_s]
        if not span or span[0][0] > t_now - self.cfg.hold_s * 0.9:
            return False
        return all(self._confident_pose(lab, c) == label for _, lab, c in span)

    def update(self, t, pose=None, motion=None):
        """pose / motion: (label, confidence) or None when no hand/window.
        Returns an action name or None."""
        if pose is not None:
            self.poses.append((t, pose[0], pose[1]))
        while self.poses and self.poses[0][0] < t - max(self.window_s, self.cfg.hold_s) - 0.5:
            self.poses.popleft()

        in_cooldown = self.cfg.use_cooldown and (t - self.last_action_t) < self.cfg.cooldown_s

        # ---- motion gestures (swipes) ----
        if motion is not None:
            label, conf = motion
            ok = label != self.motion_negative and conf >= self.cfg.motion_threshold
            prev, start = self.motion_streak
            if not ok:
                self.motion_streak = (None, None)
            elif label != prev:
                self.motion_streak = (label, t)
        else:
            self.motion_streak = (None, None)

        mlabel, start = self.motion_streak
        need = self.cfg.motion_confirm_s if self.cfg.use_persistence else 0.0
        if (mlabel in self.cfg.motion_actions and start is not None
                and t - start >= need - 1e-9 and not in_cooldown):
            gate_pose = (self.cfg.swipe_pose if mlabel.startswith("swipe")
                         else self.cfg.zoom_pose)
            action = self.cfg.motion_actions[mlabel]
            if self._opposite_blocked(t, action):
                self.motion_streak = (None, None)    # return stroke: drop it entirely
            elif (not self.cfg.use_pose_gate or gate_pose is None
                    or self._pose_fraction(t, gate_pose) >= self.cfg.swipe_pose_fraction):
                return self._fire(t, action)

        # ---- static held poses ----
        cur = self._confident_pose(*pose) if pose is not None else None
        if cur != self.latched_pose:
            self.latched_pose = None          # pose changed -> may fire again
        if (cur in self.cfg.static_actions and cur != self.latched_pose
                and not in_cooldown and self._held(t, cur)):
            self.latched_pose = cur
            return self._fire(t, self.cfg.static_actions[cur])
        return None

    def _opposite_blocked(self, t, action):
        return (self.cfg.use_opposite_block
                and self.last_action is not None
                and self.cfg.opposite_actions.get(self.last_action) == action
                and t - self.last_action_t < self.cfg.opposite_block_s)

    def _fire(self, t, action):
        self.last_action_t = t
        self.last_action = action
        self.motion_streak = (None, None)
        return action
