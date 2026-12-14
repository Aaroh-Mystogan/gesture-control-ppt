"""Try the motion model live on your laptop webcam (never sends keys).

  python webcam_motion_test.py                          # free play
  python webcam_motion_test.py --guided --style ipn     # prompted test, per-gesture summary
  python webcam_motion_test.py --guided --style wave    # same with open-palm waves / pinches
  python webcam_motion_test.py --camera 1 --threshold 0.8 --confirm 0.25

Runs exactly the controller.py motion path - un-flipped frames into MediaPipe,
window (length from the model) ending at every frame, model input, classifier, gating.Gate,
track cleared after each action - and shows what it sees:
  * hand landmarks on a mirrored (selfie) preview
  * a live probability bar per motion class, with the threshold marked
  * actions the gate fires (big text) and a running count

Directions: IPN "throw left" (-> swipe_left -> next) is a throw toward the
person's OWN LEFT. In the mirrored preview that also looks like moving left.

--guided: the screen prompts each gesture in random order (--reps times each)
plus "no gesture" periods, then prints per gesture how often the right action
fired, a wrong one fired, or nothing fired, the peak probability of the right
class, and false triggers per minute in the no-gesture periods. Frames and the
summary are saved under logs/debug_sessions/.

These are DEBUG sessions, not the test set: use them to understand failures,
never to pick thresholds or other settings (those come from public data:
train.py --cv, evaluate_ipn_events.py) and keep them out of evaluate_own.py.

If models/pose.joblib exists, the swipe palm gate is used like in
controller.py; otherwise the pose gate is off (motion model only).

Keys: q quit | r reset counts | space pause | s skip guided trial
"""
import argparse
import csv
import json
import random
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from controller import load_model, predict
from features import (MOTION_WINDOW_S, motion_features, motion_sample, pose_features,
                      resample_window)
from gating import SWIPE_ACTIONS, Gate, GateConfig
from motion_models import model_input
from landmarker import DEFAULT_MODEL, HandTracker

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
         (17, 18), (18, 19), (19, 20)]

# What to tell the user for each prompted class, per gesture style.
INSTRUCTIONS = {
    "ipn": {
        "swipe_left": ["THROW TO YOUR LEFT", "open palm -> bunch fingertips -> throw left,",
                       "hand turns flat, fingers point left"],
        "swipe_right": ["THROW TO YOUR RIGHT", "open palm -> bunch fingertips -> throw right,",
                        "hand turns flat, fingers point right"],
    },
    "wave": {
        "swipe_left": ["WAVE TO YOUR LEFT", "flat open palm facing the camera,",
                       "move it sideways to your left"],
        "swipe_right": ["WAVE TO YOUR RIGHT", "flat open palm facing the camera,",
                        "move it sideways to your right"],
    },
}
NONE_TEXT = ["NO GESTURE", "keep your hand in view: rest it, move it",
             "naturally, talk with it - but no command"]


def draw_hand(view, lms, w, h):
    """Draw landmarks on the MIRRORED preview."""
    pts = [(int((1 - x) * w), int(y * h)) for x, y, _ in lms]
    for a, b in BONES:
        cv2.line(view, pts[a], pts[b], (0, 255, 0), 2)
    for p in pts:
        cv2.circle(view, p, 3, (0, 0, 255), -1)


def draw_bars(view, classes, proba, threshold, negative, x0=10, y0=110, bw=220, bh=22):
    for k, (c, p) in enumerate(zip(classes, proba)):
        y = y0 + k * (bh + 6)
        cv2.rectangle(view, (x0, y), (x0 + bw, y + bh), (60, 60, 60), -1)
        col = (160, 160, 160) if c == negative else (0, 200, 255) if p < threshold else (0, 255, 0)
        cv2.rectangle(view, (x0, y), (x0 + int(bw * p), y + bh), col, -1)
        tx = x0 + int(bw * threshold)
        cv2.line(view, (tx, y - 2), (tx, y + bh + 2), (255, 255, 255), 1)
        cv2.putText(view, f"{c} {p:.2f}", (x0 + bw + 8, y + bh - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def draw_text_block(view, lines, y0, scale=0.8, color=(255, 255, 255), bg=(40, 40, 40)):
    h, w = view.shape[:2]
    lh = int(34 * scale) + 6
    cv2.rectangle(view, (0, y0 - lh + 4), (w, y0 + lh * (len(lines) - 1) + 10), bg, -1)
    for k, s in enumerate(lines):
        sc = scale * (1.25 if k == 0 else 0.8)
        cv2.putText(view, s, (12, y0 + k * lh), cv2.FONT_HERSHEY_SIMPLEX, sc, color,
                    2 if k == 0 else 1)


# --------------------------------------------------------------------------
# Guided session: prompts, timing, scoring
# --------------------------------------------------------------------------
class GuidedSession:
    """ready (get ready, shows next instruction) -> go (do it now) -> grace -> next.
    A gesture trial is a HIT if its action fires during go or grace, WRONG if a
    different action fires, MISS if nothing fires. In 'none' trials every action
    is a false trigger."""

    def __init__(self, targets, reps, style, actions, seed, ready_s=2.5, go_s=3.0,
                 none_s=8.0, grace_s=0.5):
        trials = [g for g in targets for _ in range(reps)] + ["none"] * max(2, reps)
        random.Random(seed).shuffle(trials)
        self.trials, self.style, self.actions = trials, style, actions
        self.ready_s, self.go_s, self.none_s, self.grace_s = ready_s, go_s, none_s, grace_s
        self.k, self.phase, self.t_phase = 0, "ready", None
        self.results = []
        self.results_ready_fp = 0                     # actions fired while getting ready
        self._cur = None

    @property
    def done(self):
        return self.k >= len(self.trials)

    @property
    def target(self):
        return None if self.done else self.trials[self.k]

    def _dur(self):
        if self.phase == "ready":
            return self.ready_s
        if self.phase == "go":
            return self.none_s if self.target == "none" else self.go_s
        return self.grace_s

    def update(self, t, proba_by_class, action, skip=False):
        """Advance the clock; returns (phase, target) for logging."""
        if self.done:
            return "done", None
        if self.t_phase is None:
            self.t_phase = t
        if self.phase in ("go", "grace"):
            cur = self._cur
            if self.phase == "go" and self.target != "none":
                cur["peak_p"] = max(cur["peak_p"], float(proba_by_class.get(self.target, 0.0)))
            if action:
                cur["actions"].append(action)
                cur["action_times"].append(round(t - cur["t_go"], 2))
        elif action:                                  # fired while getting ready
            self.results_ready_fp += 1
        if skip or t - self.t_phase >= self._dur():
            self._advance(t, skip)
        return self.phase, self.target

    def _advance(self, t, skipped=False):
        if self.phase == "ready":
            self.phase = "go"
            self._cur = {"target": self.target, "t_go": t, "peak_p": 0.0, "actions": [],
                         "action_times": []}
        elif self.phase == "go" and not skipped:
            self.phase = "grace"
        else:
            cur = self._cur
            cur["skipped"] = skipped
            cur["duration_s"] = t - cur["t_go"]
            want = self.actions.get(cur["target"])
            if cur["target"] == "none":
                cur["outcome"] = "false_trigger" if cur["actions"] else "ok"
            elif want in cur["actions"]:
                cur["outcome"] = "hit" if all(a == want for a in cur["actions"]) else "hit+wrong"
            else:
                cur["outcome"] = "wrong" if cur["actions"] else "miss"
            self.results.append(cur)
            self.k += 1
            self.phase = "ready"
        self.t_phase = t

    def screen_lines(self, t):
        if self.done:
            return ["DONE - see terminal summary", "press q to quit"]
        left = max(0.0, self._dur() - (t - (self.t_phase or t)))
        text = NONE_TEXT if self.target == "none" else INSTRUCTIONS[self.style][self.target]
        head = {"ready": f"GET READY ({left:.1f}s): ", "go": f"NOW ({left:.1f}s): ",
                "grace": "... "}[self.phase]
        return [head + text[0], *text[1:], f"trial {self.k + 1}/{len(self.trials)}"]

    def summary(self):
        rows, scored = {}, [r for r in self.results if not r.get("skipped")]
        for g in sorted({r["target"] for r in scored}):
            rs = [r for r in scored if r["target"] == g]
            if g == "none":
                mins = sum(r["duration_s"] for r in rs) / 60
                n_fp = sum(len(r["actions"]) for r in rs)
                rows[g] = {"trials": len(rs), "false_triggers": n_fp,
                           "false_triggers_per_min": round(n_fp / max(mins, 1e-9), 2),
                           "fired": dict(Counter(a for r in rs for a in r["actions"]))}
            else:
                oc = Counter(r["outcome"] for r in rs)
                rows[g] = {"trials": len(rs),
                           "hit": oc["hit"] + oc["hit+wrong"], "hit_clean": oc["hit"],
                           "wrong": oc["wrong"] + oc["hit+wrong"], "miss": oc["miss"],
                           "median_peak_p": round(float(np.median([r["peak_p"] for r in rs])), 3),
                           "fired": dict(Counter(a for r in rs for a in r["actions"]))}
        return rows


def print_summary(rows, threshold, ready_fp):
    print("\n===== guided session summary (DEBUG data - not the test set) =====")
    print(f"{'gesture':12s} {'trials':>6} {'hit':>5} {'wrong':>6} {'miss':>5} {'peak p':>7}   fired")
    for g, r in rows.items():
        if g == "none":
            continue
        print(f"{g:12s} {r['trials']:6d} {r['hit']:5d} {r['wrong']:6d} {r['miss']:5d} "
              f"{r['median_peak_p']:7.2f}   {r['fired']}")
    if "none" in rows:
        r = rows["none"]
        print(f"no-gesture periods: {r['false_triggers']} false triggers in {r['trials']} trials "
              f"({r['false_triggers_per_min']}/min) {r['fired']}")
    print(f"actions fired while 'getting ready': {ready_fp}")
    print(f"(peak p = median over trials of the highest probability the RIGHT class reached "
          f"while doing it; threshold {threshold}. Low peak p = model doesn't recognise the "
          f"movement at all; high peak p but misses = gate/timing.)")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion-model", default="models/motion.joblib")
    ap.add_argument("--pose-model", default="models/pose.joblib",
                    help="used for the swipe palm gate if the file exists")
    ap.add_argument("--hand-model", default=str(DEFAULT_MODEL))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the model's stored motion_threshold (display/demo only)")
    ap.add_argument("--confirm", type=float, default=None,
                    help="override the model's stored motion_confirm_s")
    ap.add_argument("--log", default=None, help="CSV of per-frame predictions + actions")
    ap.add_argument("--guided", action="store_true", help="prompted test with per-gesture summary")
    ap.add_argument("--style", choices=["ipn", "wave"], default="ipn",
                    help="which way the prompts ask you to perform the gestures")
    ap.add_argument("--reps", type=int, default=5, help="guided: trials per gesture")
    ap.add_argument("--gestures", nargs="+", choices=["swipe_left", "swipe_right"],
                    default=["swipe_left", "swipe_right"],
                    help="motion gestures to prompt (zoom is no longer an action)")
    ap.add_argument("--seed", type=int, default=None, help="guided: trial order (default random)")
    args = ap.parse_args()

    motion_b = load_model(args.motion_model, "motion")
    pose_b = load_model(args.pose_model, "pose") if Path(args.pose_model).exists() else None
    # default = the operating point stored with the model (chosen on IPN, not on own data)
    # CNN debug tool: swipes on (the app itself no longer uses motion, see gating.py)
    cfg = GateConfig(use_pose_gate=pose_b is not None, motion_actions=dict(SWIPE_ACTIONS),
                     **motion_b.get("gate", {}))
    if args.threshold is not None:
        cfg.motion_threshold = args.threshold
    if args.confirm is not None:
        cfg.motion_confirm_s = args.confirm
    window_s = motion_b.get("window_s") or MOTION_WINDOW_S     # the model's window length
    gate = Gate(cfg, pose_negative=pose_b["negative"] if pose_b else "no_gesture",
                motion_negative=motion_b["negative"], window_s=window_s)
    classes, negative = list(motion_b["classes"]), motion_b["negative"]
    print(f"motion model: {args.motion_model} ({motion_b['settings'].get('model')}), classes {classes}")
    print(f"gate: threshold {cfg.motion_threshold}, confirm {cfg.motion_confirm_s}s, "
          f"cooldown {cfg.cooldown_s}s, pose gate {'ON' if pose_b else 'OFF (no pose model)'}, "
          f"window {window_s}s")
    print("actions:", cfg.motion_actions)

    session = None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if args.guided:
        session = GuidedSession(args.gestures, args.reps, args.style, cfg.motion_actions,
                                args.seed if args.seed is not None else int(time.time()))
        args.log = args.log or f"logs/debug_sessions/guided_{args.style}_{stamp}_frames.csv"
        print(f"guided: {len(session.trials)} trials ({args.style} style), "
              f"about {len(session.trials) * 6 / 60:.0f} min")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {args.camera} (try --camera 1)")
    log_f = log = None
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        log_f = open(args.log, "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["t", "hand", "pose", "pose_conf", "motion", "motion_conf", *classes,
                      "action", "phase", "target"])

    track = deque()
    t_start, last_ts_ms = time.monotonic(), -1
    counts, last_action, last_action_t = Counter(), "", -10.0
    proba = np.zeros(len(classes))
    frame_times = deque(maxlen=30)
    paused, skip = False, False

    try:
        with HandTracker(args.hand_model, mode="video") as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = time.monotonic() - t_start
                frame_times.append(t)
                ts_ms = max(int(t * 1000), last_ts_ms + 1)
                last_ts_ms = ts_ms
                h, w = frame.shape[:2]

                det = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ts_ms)  # UN-flipped
                pose = motion = None
                if det is not None:
                    lms, hand = det
                    if pose_b is not None:
                        pf = pose_features(lms, hand, w, h)
                        if pf is not None:
                            pose = predict(pose_b, pf)
                    track.append((t, motion_sample(lms, w, h)))
                while track and track[0][0] < t - window_s - 0.5:
                    track.popleft()
                proba[:] = 0
                if len(track) >= 3:
                    win = resample_window([a for a, _ in track], [b for _, b in track], t, window_s)
                    if win is not None:
                        mf = model_input(motion_b["model"], win)
                        if mf is not None:
                            p = motion_b["model"].predict_proba(mf[None])[0]
                            proba[np.searchsorted(classes, motion_b["model"].classes_)] = p
                            i = int(p.argmax())
                            motion = (motion_b["model"].classes_[i], float(p[i]))

                action = None if paused else gate.update(t, pose, motion)
                if action:
                    counts[action] += 1
                    last_action, last_action_t = action, t
                    print(f"{t:8.2f}s  ACTION: {action}   ({motion[0]} {motion[1]:.2f})")
                    track.clear()
                phase = target = ""
                if session is not None and not paused:
                    phase, target = session.update(t, dict(zip(classes, proba)), action, skip)
                    skip = False
                if log:
                    log.writerow([f"{t:.3f}", det is not None, pose[0] if pose else "",
                                  f"{pose[1]:.3f}" if pose else "", motion[0] if motion else "",
                                  f"{motion[1]:.3f}" if motion else "",
                                  *[f"{x:.3f}" for x in proba], action or "", phase, target or ""])
                    if len(frame_times) == frame_times.maxlen and int(t * 30) % 30 == 0:
                        log_f.flush()                  # keep the log usable if killed

                view = cv2.flip(frame, 1)                      # mirror for display only
                if det is not None:
                    draw_hand(view, det[0], w, h)
                fps = (len(frame_times) - 1) / max(frame_times[-1] - frame_times[0], 1e-6)
                status = ("no hand" if det is None else
                          f"hand - filling {window_s:g} s window" if motion is None else
                          f"motion: {motion[0]} {motion[1]:.2f}")
                lines = [status, f"{fps:4.1f} fps | thr {cfg.motion_threshold} | "
                         f"pose gate {'on' if pose_b else 'off'}" + (" | PAUSED" if paused else ""),
                         f"pose: {pose[0]} {pose[1]:.2f}" if pose else ""]
                for k, s in enumerate(lines):
                    cv2.putText(view, s, (10, 28 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 255, 0), 2)
                draw_bars(view, classes, proba, cfg.motion_threshold, negative)
                if session is not None:
                    col = {"ready": (0, 200, 255), "go": (0, 255, 0)}.get(session.phase,
                                                                         (200, 200, 200))
                    draw_text_block(view, session.screen_lines(t), h - 150, color=col)
                if t - last_action_t < 1.5:
                    cv2.putText(view, f">> {last_action}", (w - 330, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 4)
                if session is None:
                    cv2.putText(view, "fired: " + ", ".join(f"{a} {n}" for a, n in
                                                            sorted(counts.items())),
                                (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                cv2.imshow("motion model test (q quit, r reset, space pause, s skip)", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    counts.clear()
                if key == ord(" "):
                    paused = not paused
                if key == ord("s"):
                    skip = True
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if log_f:
            log_f.close()
    print("fired:", dict(counts))
    if session is not None and session.results:
        rows = session.summary()
        print_summary(rows, cfg.motion_threshold, session.results_ready_fp)
        out = Path(args.log).with_name(Path(args.log).name.replace("_frames.csv", "_summary.json"))
        if out == Path(args.log):
            out = Path(args.log).with_suffix(".summary.json")
        out.write_text(json.dumps({
            "style": args.style, "threshold": cfg.motion_threshold,
            "confirm_s": cfg.motion_confirm_s, "pose_gate": pose_b is not None,
            "motion_model": args.motion_model, "completed_trials": len(session.results),
            "planned_trials": len(session.trials), "summary": rows,
            "ready_phase_false_triggers": session.results_ready_fp,
            "trials": session.results}, indent=2))
        print(f"saved -> {args.log}\n         {out}")


if __name__ == "__main__":
    main()
