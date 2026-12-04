"""Record our own webcam sessions with automatically logged ground truth.

Two modes:

  scripted  The participant gives a mock presentation (their own topic). At
            scripted times a prompt appears ("do NEXT now") and they make that
            gesture. Every prompt's on/off time is logged automatically against
            the video's own frame clock: that is the ground truth.
  talk      Natural talking, no prompts at all: negative footage (nothing in it
            should trigger an action). Used for the "none" class of TRAINING people
            and for the headline false-triggers/min metric on TEST people.

Easiest: `python recorder_app.py` (a simple form, same questions as the website). Or:

  python record_own.py --name "Alex Smith" --location indoor --place "dorm room" --device laptop --consent-on-file
  python record_own.py --name "Alex Smith" --location outdoor --place "campus lawn" --device laptop --consent-on-file --mode talk
  options: --hand right|left  --lighting daylight|indoor|dim|backlit|mixed  --reps 3

Same details as the web recorder (web_recorder/): name, inside/outside, place name, device,
signing hand, and optionally lighting, session type and repeats per sign.

Output, one folder per session:
  recordings/<session_id>/video.mp4    raw frames, NOT mirrored (pipeline input)
                         frames.csv   frame index -> t (s since first frame)
                         events.csv   prompt_on / prompt_off / marks / pauses, with t and frame
                         meta.json    name, location, place, device, hand, lighting, script, fps, status
  recordings/sessions.csv             one row per session (index)

The video's nominal fps is only approximate (webcams drift): always use
frames.csv for timing. Prompt times are the time of the FIRST frame on which the
prompt was visible.

Train/test split is NOT chosen while recording (same as the website): sessions are
assigned to train or test later, keeping each person (participant_id = slug of the
name) and each place in only one split - check_split() does that check. Names are
stored because every participant signed the consent form (user decision 2026-11-28).

Preview is mirrored (selfie view) for the participant; the recording is not.
The preview also shows the MediaPipe hand landmarks and a rough rule-based reading of
the hand shape (thumb direction, fingers up), and the pen workflow: OK sign held ~2 s =
pen ON, then 'index up' draws red ink that STAYS; fist held ~2 s = erase + pen OFF
(index up does nothing while the pen is off). All of it is computed
in a background thread on a small copy of the frame - never burned into video.mp4
(--no-overlay turns it off).
Researcher keys: SPACE start / pause / resume | x mark last prompt as NOT done
(participant missed or did the wrong gesture) | m free marker | q / Esc stop and save.
"""
import argparse
import csv
import json
import platform
import random
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ROOT = Path(__file__).parent / "recordings"   # own data, kept apart from public data/
INDEX_NAME = "sessions.csv"
INDEX_FIELDS = ["session_id", "name", "participant_id", "location", "place", "device", "hand",
                "lighting", "mode", "started", "duration_s", "n_prompts", "n_marked_bad",
                "status", "path"]
SPLITS = ("train", "test")
LOCATIONS = ("indoor", "outdoor")          # "Inside (a room)" / "Outside"
DEVICES = ("laptop", "phone")
HANDS = ("right", "left")
LIGHTING = ("", "daylight", "indoor", "dim", "backlit", "mixed")   # "" = not sure
TALK_MINUTES = 3.0                         # "Talking only, no signs (3 min)"

# THE project gesture set (user decisions 2026-11-27: sideways thumbs + pen workflow).
# Prompt key -> (big prompt word, how to do it, class name the models use).
# All are held hand shapes (no motion). Directions are the participant's OWN right/left
# (in the raw, un-mirrored video the person's own right is IMAGE LEFT).
GESTURES = {
    "next": ("NEXT", "fist, THUMB pointing sideways to YOUR RIGHT - hold it", "thumb_right"),
    "prev": ("PREVIOUS", "fist, THUMB pointing sideways to YOUR LEFT - hold it", "thumb_left"),
    "pen_on": ("PEN ON", "OK sign (thumb + index make a circle) - hold it", "ok"),
    "write": ("WRITE", "index finger up, other fingers down - trace a line over the slide", "write"),
    "pen_off": ("PEN OFF + ERASE", "close your hand into a fist - hold it", "fist"),
}
COMMANDS = ("next", "prev", "pen_on", "write", "pen_off")      # recorded by default
EXTRAS = ()          # optional extra prompts (thumbs up/down removed 2026-11-28, user decision)
PEN_HOLD_S = 2.0                 # hold OK sign / fist this long (was 1.0; user 2026-11-28)
PROMPT_S = {"write": 5.0, "pen_on": 4.0, "pen_off": 4.0}   # prompt time on screen (default below)
DEFAULT_PROMPT_S = 3.0


# --------------------------------------------------------------------------
# Script and split bookkeeping (pure functions, unit-tested)
# --------------------------------------------------------------------------
def make_schedule(gestures, reps, seed, lead_in_s=15.0, gap_s=(8.0, 14.0)):
    """Prompts in ACTIVE session time (pauses excluded): [{label, on, off}].
    Every gesture `reps` times in random order; no gesture twice in a row when
    avoidable; `gap_s` seconds of plain talking between prompts."""
    rng = random.Random(seed)
    labels = [g for g in gestures for _ in range(reps)]
    for _ in range(200):
        rng.shuffle(labels)
        if all(a != b for a, b in zip(labels, labels[1:])):
            break
    out, t = [], lead_in_s
    for lab in labels:
        dur = PROMPT_S.get(lab, DEFAULT_PROMPT_S)
        out.append({"label": lab, "on": round(t, 3), "off": round(t + dur, 3)})
        t += dur + rng.uniform(*gap_s)
    return out


def schedule_length(schedule, tail_s=8.0):
    return (schedule[-1]["off"] + tail_s) if schedule else tail_s


def read_index(root):
    p = Path(root) / INDEX_NAME
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_index(root, row):
    """Add one session row. If the file was written with other columns (older recorder
    versions), it is rewritten with the union of the columns so old rows are kept."""
    p = Path(root) / INDEX_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    old_fields = []
    if p.exists():
        with open(p, newline="", encoding="utf-8") as f:
            old_fields = next(csv.reader(f), [])
    if not p.exists() or old_fields == INDEX_FIELDS:
        new = not p.exists()
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in INDEX_FIELDS})
        return
    rows = read_index(root)
    fields = INDEX_FIELDS + [k for k in old_fields if k not in INDEX_FIELDS]
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows + [row]:
            w.writerow({k: r.get(k, "") for k in fields})


def check_split(rows, participant, room, split, allow_shared_room=False):
    """Raise ValueError if this session would put a person (or room) in both splits.
    Used when sessions are ASSIGNED to train / test (not while recording)."""
    for r in rows:
        if r["participant"] == participant and r["split"] != split:
            raise ValueError(f"participant {participant} is already in the "
                             f"'{r['split']}' split (session {r['session_id']})")
        if not allow_shared_room and r["room"] == room and r["split"] != split:
            raise ValueError(f"room '{room}' is already used in the '{r['split']}' split "
                             f"(session {r['session_id']}); hold it out or pass --allow-shared-room")


def participant_id(name):
    """Name -> stable id used in file names and for split checks: 'Alex Smith' -> 'alex-smith'
    (same rule as the website's slug())."""
    pid = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")[:40]
    if not pid:
        raise ValueError("enter the participant's name")
    return pid


def slug(s):
    s = re.sub(r"[^a-z0-9]+", "-", s.strip().lower()).strip("-")
    if not s:
        raise ValueError("empty place name")
    return s


class Prompter:
    """Maps active time -> the prompt that is on screen, and reports on/off edges."""

    def __init__(self, schedule):
        self.schedule = schedule
        self.k = 0               # next prompt not yet finished
        self.showing = False

    def step(self, t_active):
        """-> (current prompt index or None, [(event, index)])"""
        ev = []
        while self.k < len(self.schedule):
            p = self.schedule[self.k]
            if not self.showing and t_active >= p["on"]:
                self.showing = True
                ev.append(("prompt_on", self.k))
            if self.showing and t_active >= p["off"]:
                self.showing = False
                ev.append(("prompt_off", self.k))
                self.k += 1
                continue
            break
        return (self.k if self.showing else None), ev


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def banner(view, lines, y0, scale=1.0, color=(255, 255, 255), bg=(30, 30, 30)):
    w = view.shape[1]
    lh = int(36 * scale) + 8
    cv2.rectangle(view, (0, y0 - lh), (w, y0 + lh * (len(lines) - 1) + 14), bg, -1)
    for k, s in enumerate(lines):
        sc = scale * (1.4 if k == 0 else 0.7)
        cv2.putText(view, s, (16, y0 + k * lh), cv2.FONT_HERSHEY_SIMPLEX, sc, color,
                    3 if k == 0 else 1, cv2.LINE_AA)


def status_line(view, text, color=(200, 200, 200)):
    h = view.shape[0]
    cv2.rectangle(view, (0, h - 30), (view.shape[1], h), (0, 0, 0), -1)
    cv2.putText(view, text, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------
# Live MediaPipe overlay (PREVIEW ONLY - the saved video stays raw)
# --------------------------------------------------------------------------
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]
FINGERS = {"index": (6, 8), "middle": (10, 12), "ring": (14, 16), "pinky": (18, 20)}  # (pip, tip)
INK_BGR = (0, 0, 255)          # pen ink is RED (user decision 2026-11-28)


def describe_shape(lms):
    """Rough rule-based readout of a hand from RAW (un-mirrored) normalised landmarks
    (21, >=2). For the researcher's eyes only - this is NOT the pose model.
    -> dict(fingers=[extended fingers], thumb=direction, guess=str).
    The thumb direction is given from the PERSON's point of view: in the raw image their
    own right is image LEFT."""
    p = np.asarray(lms, float)[:, :2]
    wrist = p[0]
    size = np.linalg.norm(p[9] - wrist) + 1e-6                   # wrist -> middle MCP
    # a finger is up when its tip is clearly farther from the wrist than its middle joint
    # (1.2: curled fingers of a turned fist must not count as up)
    ext = [f for f, (pip, tip) in FINGERS.items()
           if np.linalg.norm(p[tip] - wrist) > 1.2 * np.linalg.norm(p[pip] - wrist)]
    v = p[4] - p[2]                                               # thumb MCP -> tip
    # thumb out = tip away from the index knuckle AND not lying over the curled fingers
    thumb_out = (np.linalg.norm(p[4] - p[5]) > 0.5 * size and
                 min(np.linalg.norm(p[4] - p[k]) for k in (6, 10)) > 0.4 * size)
    ang = float(np.degrees(np.arctan2(-v[1], v[0])))              # 0 = image right, 90 = up
    if not thumb_out:
        thumb = "tucked"
    elif abs(ang) <= 50:                                          # sideways = within 50 deg
        thumb = "YOUR LEFT"                                       # image right
    elif abs(ang) >= 130:
        thumb = "YOUR RIGHT"                                      # image left
    elif ang > 0:
        thumb = "up"
    else:
        thumb = "down"
    pinch = np.linalg.norm(p[4] - p[8]) < 0.35 * size
    if pinch and {"middle", "ring", "pinky"} <= set(ext):
        guess = "OK sign -> PEN ON"
    elif not ext and thumb == "YOUR RIGHT":
        guess = "thumb right -> NEXT"
    elif not ext and thumb == "YOUR LEFT":
        guess = "thumb left -> PREVIOUS"
    elif not ext and thumb in ("up", "down"):
        guess = f"thumbs {thumb} (no action)"
    elif not ext:
        guess = "fist -> PEN OFF + ERASE"
    elif ext == ["index"]:
        guess = "index up -> WRITE"
    elif len(ext) == 4:
        guess = "open hand (no action)"
    else:
        guess = "other (no action)"
    return {"fingers": ext, "thumb": thumb, "guess": guess, "thumb_angle": round(ang)}


class GuessSmoother:
    """Majority vote over the last n readouts, so the label doesn't flicker frame to frame."""

    def __init__(self, n=7):
        self.buf = []
        self.n = n

    def __call__(self, guess):
        self.buf = (self.buf + [guess])[-self.n:]
        return max(set(self.buf), key=lambda g: (self.buf.count(g), self.buf[::-1].index(g) * -1))

    def reset(self):
        self.buf = []


class InkCanvas:
    """Pen workflow (user decisions 2026-11-27/28), like PowerPoint pen ink:
      - pen starts OFF: index up draws nothing, a fist does nothing;
      - OK sign held `hold_s` -> pen ON;
      - pen ON: every 'index up' period adds a red stroke; lifting the finger or losing the
        hand only ends the stroke - the ink STAYS;
      - fist held `hold_s` while pen ON -> erase all ink AND pen OFF.
    Points are in display (mirrored) 0..1 coordinates."""

    def __init__(self, hold_s=PEN_HOLD_S):
        self.hold_s = hold_s
        self.pen_on = False
        self.strokes = []          # list of lists of (x, y)
        self._pen_down = False
        self._hold = None          # (kind, since): "ok" or "fist" being held
        self.erases = 0

    def update(self, t, guess, tip=None):
        """guess: (smoothed) describe_shape()['guess'] or None (no hand); tip: index fingertip."""
        g = guess or ""
        if self.pen_on and g.endswith("WRITE") and tip is not None:
            if not self._pen_down:
                self.strokes.append([])
                self._pen_down = True
            self.strokes[-1].append(tuple(tip))
        else:
            self._pen_down = False
        kind = ("ok" if g.startswith("OK sign") and not self.pen_on else
                "fist" if g.startswith("fist") and self.pen_on else None)
        if kind is None:
            self._hold = None
            return
        if self._hold is None or self._hold[0] != kind:
            self._hold = (kind, t)
        elif t - self._hold[1] >= self.hold_s:
            if kind == "ok":
                self.pen_on = True
            else:
                self.strokes, self.pen_on = [], False
                self.erases += 1
            self._hold = None

    def hold_progress(self, t):
        """(kind, 0..1) while an OK sign / fist is being held, else (None, 0)."""
        if self._hold is None:
            return None, 0.0
        return self._hold[0], min(1.0, (t - self._hold[1]) / self.hold_s)

    def draw(self, view, color=None, thickness=5):
        h, w = view.shape[:2]
        for st in self.strokes:
            pts = [(int(x * w), int(y * h)) for x, y in st]
            if len(pts) == 1:
                cv2.circle(view, pts[0], thickness // 2 + 1, color or INK_BGR, -1, cv2.LINE_AA)
            for a, b in zip(pts, pts[1:]):
                cv2.line(view, a, b, color or INK_BGR, thickness, cv2.LINE_AA)


class HandOverlay:
    """Runs MediaPipe (VIDEO mode) in a background thread on a downscaled copy of the
    newest frame, so the recording loop is never slowed down. Frames it can't keep up
    with are skipped (preview only)."""

    def __init__(self, model_path=None, max_width=640):
        from landmarker import DEFAULT_MODEL, HandTracker
        self.tracker = HandTracker(model_path or DEFAULT_MODEL, mode="video", num_hands=1)
        self.max_width = max_width
        self._job, self.result = None, None          # result: (lms, handedness) or None
        self.result_id = 0
        self.n_done = self.n_hand = 0
        self.ink = InkCanvas()                       # pen mode + red ink (OK on, fist off)
        self._seen = -1                              # last result fed to the ink
        self.smooth = GuessSmoother(7)               # ~0.25 s of detections
        self.shown = None                            # smoothed shape guess
        self._cv = threading.Condition()
        self._stop = False
        self._last_ms = -1
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def submit(self, frame_bgr, t):
        h, w = frame_bgr.shape[:2]
        if w > self.max_width:
            frame_bgr = cv2.resize(frame_bgr, (self.max_width, int(h * self.max_width / w)))
        with self._cv:
            self._job = (frame_bgr, t)
            self._cv.notify()

    def _loop(self):
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                frame, t = self._job
                self._job = None
            ms = max(int(t * 1000), self._last_ms + 1)
            self._last_ms = ms
            try:
                det = self.tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ms)
            except Exception:                     # never let the overlay kill a recording
                det = None
            self.n_done += 1
            self.result = det
            self.result_id = self.n_done
            self.n_hand += det is not None

    def draw(self, view):
        """Draw the newest result (and the persistent ink) on the MIRRORED preview `view`."""
        det, rid = self.result, self.result_id
        h, w = view.shape[:2]
        now = time.monotonic()
        d = describe_shape(det[0]) if det is not None else None
        if rid != self._seen:                                   # feed each detection once
            self._seen = rid
            if d is None:
                self.smooth.reset()
                self.shown = None
            else:
                self.shown = self.smooth(d["guess"])
            tip = (1 - float(det[0][8][0]), float(det[0][8][1])) if det is not None else None
            self.ink.update(now, self.shown, tip)
        self.ink.draw(view)
        kind, prog = self.ink.hold_progress(now)
        if prog > 0:
            text, col = (("hold OK sign: pen ON", (0, 200, 0)) if kind == "ok" else
                         ("hold fist: erase + pen OFF", (0, 0, 255)))
            cv2.rectangle(view, (w // 2 - 170, h - 70), (w // 2 + 170, h - 45), (60, 60, 60), -1)
            cv2.rectangle(view, (w // 2 - 170, h - 70), (w // 2 - 170 + int(340 * prog), h - 45),
                          col, -1)
            cv2.putText(view, text, (w // 2 - 160, h - 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        pen = "PEN ON" if self.ink.pen_on else "PEN OFF (OK sign to start)"
        cv2.rectangle(view, (w - 330, 8), (w - 8, 42), (0, 0, 160) if self.ink.pen_on else (50, 50, 50), -1)
        cv2.putText(view, pen, (w - 320, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
                    cv2.LINE_AA)
        if det is None:
            cv2.putText(view, "MediaPipe: no hand", (w - 300, h - 45), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2, cv2.LINE_AA)
            return
        pts = [(int((1 - x) * w), int(y * h)) for x, y, _ in det[0]]   # mirror x for display
        for a, b in HAND_EDGES:
            cv2.line(view, pts[a], pts[b], (0, 255, 0), 2, cv2.LINE_AA)
        for i, q in enumerate(pts):
            cv2.circle(view, q, 7 if i in (4, 8) else 4,
                       (255, 0, 255) if i == 4 else (0, 0, 255), -1, cv2.LINE_AA)
        lines = [self.shown or d["guess"], f"thumb: {d['thumb']}  ({d['thumb_angle']} deg)",
                 "fingers up: " + (", ".join(d["fingers"]) or "none")]
        x0, y0 = w - 420, h - 130
        cv2.rectangle(view, (x0 - 10, y0 - 30), (w, y0 + 2 * 28 + 12), (0, 0, 0), -1)
        for k, txt in enumerate(lines):
            cv2.putText(view, txt, (x0, y0 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75 if k == 0 else 0.6, (0, 255, 255) if k == 0 else (255, 255, 255),
                        2 if k == 0 else 1, cv2.LINE_AA)

    def detection_rate(self):
        return round(self.n_hand / self.n_done, 3) if self.n_done else None

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._th.join(timeout=2)
        self.tracker.close()


# --------------------------------------------------------------------------
# Session loop
# --------------------------------------------------------------------------
class Session:
    """Records one session. cap: has read() -> (ok, frame); clock() -> seconds.
    key_fn(view) shows the preview and returns a key code (-1 = none)."""

    def __init__(self, out_dir, meta, schedule, duration_s, cap, clock=time.monotonic,
                 key_fn=None, codec="mp4v", warmup_s=1.5, overlay=None):
        self.out = Path(out_dir)
        self.meta, self.schedule, self.duration_s = meta, schedule, duration_s
        self.cap, self.clock, self.codec, self.warmup_s = cap, clock, codec, warmup_s
        self.key_fn = key_fn or self._show
        self.overlay = overlay           # HandOverlay or None (preview only)
        self.events = []
        self.frames = []           # (index, t)
        self.status = "incomplete"

    WINDOW = "record_own (q = stop, f = full screen)"
    _window_ready = False

    @classmethod
    def _show(cls, view):
        if not cls._window_ready:
            # resizable window (maximize / drag works), picture keeps its aspect ratio
            cv2.namedWindow(cls.WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(cls.WINDOW, view.shape[1], view.shape[0])
            cls._window_ready = True
        cv2.imshow(cls.WINDOW, view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("f"):                         # toggle full screen
            full = cv2.getWindowProperty(cls.WINDOW, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
            cv2.setWindowProperty(cls.WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
        return k

    def _read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera returned no frame")
        return frame, self.clock()

    def _overlay(self, frame, view, t):
        if self.overlay is not None:
            self.overlay.submit(frame, t)
            self.overlay.draw(view)

    def _log(self, t, event, label="", prompt=""):
        self.events.append({"t": round(t, 4), "frame": len(self.frames) - 1,
                            "event": event, "label": label, "prompt": prompt})

    def wait_for_start(self):
        """Preview until SPACE (nothing recorded). Also measures the camera's fps."""
        times = []
        while True:
            frame, t = self._read()
            times.append(t)
            view = cv2.flip(frame, 1)
            self._overlay(frame, view, t)
            m = self.meta
            banner(view, [f"{m.get('name', '')}  {m['mode'].upper()}",
                          f"{m.get('location', '')} | {m.get('place', '')} | {m.get('device', '')} | "
                          f"{m.get('hand', '')} hand",
                          "check framing: head, shoulders and both hands in view",
                          "SPACE = start recording   f = full screen   q = quit"], 50, 0.8)
            k = self.key_fn(view)
            if k in (ord("q"), 27):
                return False
            if k == ord(" ") and times[-1] - times[0] >= self.warmup_s:
                recent = [x for x in times if x >= times[-1] - 1.0]   # skip camera start-up
                fps = (len(recent) - 1) / max(recent[-1] - recent[0], 1e-6)
                self.meta["nominal_fps"] = round(fps, 2)
                return True

    def run(self):
        self.out.mkdir(parents=True, exist_ok=False)
        self._write_meta()                                  # status incomplete until the end
        frame, _ = self._read()
        h, w = frame.shape[:2]
        self.meta["resolution"] = [w, h]
        fps = self.meta.get("nominal_fps") or 30.0
        video_path = self.out / "video.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*self.codec), fps, (w, h))
        if not writer.isOpened():
            video_path = self.out / "video.avi"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("could not open a video writer")
        self.meta["video"] = video_path.name

        prompter = Prompter(self.schedule)
        t0 = self.clock()                       # t = 0 is the first recorded frame
        paused_total, pause_start = 0.0, None
        bad = set()
        last_prompt = None
        first = True
        try:
            while True:
                if first:
                    t, first = 0.0, False
                else:
                    frame, tw = self._read()
                    t = tw - t0
                self.frames.append((len(self.frames), round(t, 4)))
                writer.write(frame)
                if len(self.frames) == 1:
                    self._log(0.0, "session_start")

                paused = pause_start is not None
                t_active = (pause_start if paused else t) - paused_total
                cur = None
                if not paused:
                    cur, ev = prompter.step(t_active)
                    for name, i in ev:
                        self._log(t, name, self.schedule[i]["label"], i)
                        if name == "prompt_on":
                            last_prompt = i

                view = cv2.flip(frame, 1)
                self._overlay(frame, view, self.clock())
                if cur is not None:
                    lab = self.schedule[cur]["label"]
                    word, how, _ = GESTURES[lab]
                    banner(view, [f"do {word} now", how], 60, 1.0, (0, 0, 0), (0, 220, 255))
                elif paused:
                    banner(view, ["PAUSED", "SPACE = resume"], 60, 1.0, (255, 255, 255), (0, 0, 160))
                elif self.meta["mode"] == "talk":
                    banner(view, ["Talk naturally", "use your hands as you normally would"],
                           60, 0.7)
                left = max(0.0, self.duration_s - t_active)
                n_done = prompter.k
                status_line(view, f"REC {t:6.1f}s  left {left:5.1f}s  "
                                  f"prompts {n_done}/{len(self.schedule)}  marked bad {len(bad)}  "
                                  f"[x] bad  [m] mark  [space] pause  [f] full  [q] stop",
                            (0, 0, 255))
                k = self.key_fn(view)
                if k in (ord("q"), 27):
                    self._log(t, "stopped_by_researcher")
                    self.status = "stopped"
                    break
                if k == ord(" "):
                    if paused:
                        paused_total += t - pause_start
                        pause_start = None
                        self._log(t, "resume")
                    else:
                        pause_start = t
                        self._log(t, "pause")
                elif k == ord("x") and last_prompt is not None:
                    bad.add(last_prompt)
                    self._log(t, "mark_bad", self.schedule[last_prompt]["label"], last_prompt)
                elif k == ord("m"):
                    self._log(t, "marker")
                if not paused and t_active >= self.duration_s:
                    self._log(t, "session_end")
                    self.status = "complete"
                    break
        finally:
            writer.release()
            self.meta.update(status=self.status, duration_s=round(self.frames[-1][1], 3),
                             n_frames=len(self.frames), marked_bad=sorted(bad),
                             measured_fps=round((len(self.frames) - 1) / max(self.frames[-1][1], 1e-6), 2))
            if self.overlay is not None:     # preview-only MediaPipe stats (not ground truth)
                self.meta["preview_overlay"] = {"enabled": True,
                                                "frames_checked": self.overlay.n_done,
                                                "hand_detection_rate": self.overlay.detection_rate()}
            self._save()
        return self.meta

    def _write_meta(self):
        with open(self.out / "meta.json", "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=2)

    def _save(self):
        with open(self.out / "frames.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t"])
            w.writerows(self.frames)
        with open(self.out / "events.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["t", "frame", "event", "label", "prompt"])
            w.writeheader()
            w.writerows(self.events)
        self._write_meta()


# --------------------------------------------------------------------------
def build_meta(args, session_id, schedule, duration_s, seed):
    return {
        "session_id": session_id,
        "name": args.name, "participant_id": args.participant_id,
        "location": args.location, "place": args.place, "device": args.device,
        "hand": args.hand, "lighting": args.lighting, "mode": args.mode, "reps": args.reps,
        "consent_on_file": True,
        "started": datetime.now().isoformat(timespec="seconds"),
        "planned_duration_s": round(duration_s, 2),
        "schedule_seed": seed,
        "schedule": schedule,
        "gestures": {g: {"prompt": GESTURES[g][0], "instruction": GESTURES[g][1],
                         "model_class": GESTURES[g][2]} for g in args.gestures},
        "frames_mirrored": False,
        "camera_index": args.camera_index,
        "platform": platform.platform(), "opencv": cv2.__version__,
        "tool": "record_own.py v3 (simple form, same details as web_recorder)",
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True, help="participant's name (consent form signed)")
    ap.add_argument("--location", required=True, choices=LOCATIONS, help="inside a room or outside")
    ap.add_argument("--place", required=True, help='place name, e.g. "dorm room", "campus lawn"')
    ap.add_argument("--device", required=True, choices=DEVICES, help="device recording the video")
    ap.add_argument("--hand", default="right", choices=HANDS, help="hand used for the signs")
    ap.add_argument("--lighting", default="", choices=LIGHTING, help="optional; empty = not sure")
    ap.add_argument("--consent-on-file", action="store_true",
                    help="required: the participant has signed the consent form")
    ap.add_argument("--mode", default="scripted", choices=["scripted", "talk"],
                    help="scripted = signs + talking (default), talk = talking only, no signs")
    ap.add_argument("--gestures", default=",".join(COMMANDS),
                    help=f"scripted mode, comma separated from {','.join(GESTURES)}")
    ap.add_argument("--reps", type=int, default=3, choices=range(1, 7), metavar="1-6",
                    help="repeats per sign (scripted)")
    ap.add_argument("--gap", type=float, nargs=2, default=(8.0, 14.0), metavar=("MIN", "MAX"),
                    help="seconds of plain talking between prompts")
    ap.add_argument("--lead-in", type=float, default=15.0, help="talking before the first prompt")
    ap.add_argument("--minutes", type=float, default=TALK_MINUTES, help="talk mode length")
    ap.add_argument("--seed", type=int, default=None, help="schedule seed (default: random, saved)")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--no-overlay", action="store_true",
                    help="don't draw MediaPipe landmarks on the preview (recording is raw either way)")
    args = ap.parse_args(argv)
    args.name, args.place = args.name.strip(), args.place.strip()
    try:
        args.participant_id = participant_id(args.name)
        slug(args.place)
    except ValueError as e:
        ap.error(str(e))
    args.gestures = [g.strip() for g in args.gestures.split(",") if g.strip()]
    unknown = [g for g in args.gestures if g not in GESTURES]
    if unknown:
        ap.error(f"unknown gestures {unknown}; choose from {list(GESTURES)}")
    if not args.consent_on_file:
        ap.error("record only after the participant has signed the consent form "
                 "(then pass --consent-on-file)")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.root)

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1 << 30)
    if args.mode == "scripted":
        schedule = make_schedule(args.gestures, args.reps, seed, args.lead_in, tuple(args.gap))
        duration_s = schedule_length(schedule)
    else:
        schedule, duration_s = [], args.minutes * 60.0
    session_id = f"{datetime.now():%Y%m%d-%H%M%S}_{args.participant_id}" + \
        ("_talk" if args.mode == "talk" else "")
    out_dir = root / session_id
    meta = build_meta(args, session_id, schedule, duration_s, seed)

    cap = cv2.VideoCapture(args.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        sys.exit(f"cannot open camera {args.camera_index}")
    print(f"{session_id}: {args.mode}, {len(schedule)} prompts, ~{duration_s / 60:.1f} min. "
          f"Press SPACE in the window to start.")
    overlay = None
    if not args.no_overlay:
        try:
            overlay = HandOverlay()
        except Exception as e:           # missing model etc.: record without the overlay
            print(f"MediaPipe overlay off: {e}")
    meta["preview_overlay"] = {"enabled": overlay is not None}
    sess = Session(out_dir, meta, schedule, duration_s, cap, overlay=overlay)
    try:
        if not sess.wait_for_start():
            print("not started - nothing saved")
            return
        meta = sess.run()
    finally:
        cap.release()
        if overlay is not None:
            overlay.close()
        cv2.destroyAllWindows()

    append_index(root, {**meta, "path": str(out_dir.relative_to(root)),
                        "n_prompts": len(schedule), "n_marked_bad": len(meta["marked_bad"])})
    print(f"saved {out_dir}  [{meta['status']}] {meta['duration_s']:.1f} s, "
          f"{meta['n_frames']} frames at {meta['measured_fps']} fps, "
          f"{len(schedule)} prompts, {len(meta['marked_bad'])} marked bad")
    if meta["measured_fps"] < 20:
        print("WARNING: below 20 fps - check lighting / camera / --width --height")


if __name__ == "__main__":
    main()
