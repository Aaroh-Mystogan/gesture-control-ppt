"""Live gesture control for PowerPoint.

  python controller.py --dry-run          # print actions only - start here
  python controller.py                    # actually send keys

Gestures (all held hand shapes, no motion): index + middle pointing to your right =
next, to your left = previous, fist = erase ink. Needs a pose model (models/pose.joblib,
not trained yet). Highlight (index finger traces) is not built yet.

Open your deck in Slide Show mode and make sure it has keyboard focus.
Press q in the preview window to quit.
"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import joblib

from features import (FEATURE_VERSION, MOTION_WINDOW_S, motion_features,
                      motion_sample, pose_features, resample_window)
from gating import Gate, GateConfig
from motion_models import model_input
from landmarker import DEFAULT_MODEL, HandTracker


def send(action, dry_run):
    print(f"{time.strftime('%H:%M:%S')}  ACTION: {action}")
    if dry_run:
        return
    import pyautogui
    if action == "next":
        pyautogui.press("right")
    elif action == "prev":
        pyautogui.press("left")
    elif action == "erase":
        pyautogui.press("e")          # Slide Show: erase all ink on this slide
    # "highlight" (Ctrl+I + mouse drag following the index fingertip) is not built yet.


def load_model(path, kind):
    b = joblib.load(path)
    if b["feature_version"] != FEATURE_VERSION or b["kind"] != kind:
        raise SystemExit(f"{path} doesn't match current {kind} features - retrain")
    return b


def predict(bundle, x):
    p = bundle["model"].predict_proba(x[None])[0]
    i = int(p.argmax())
    return bundle["classes"][i], float(p[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-model", default="models/pose.joblib")
    ap.add_argument("--motion-model", default="models/motion.joblib")
    ap.add_argument("--hand-model", default=str(DEFAULT_MODEL))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    motion_b = load_model(args.motion_model, "motion")
    window_s = motion_b.get("window_s") or MOTION_WINDOW_S     # the model's window length
    # operating point chosen on IPN (evaluate_ipn_events.py) and stored with the model
    cfg = GateConfig(**motion_b.get("gate", {}))
    if Path(args.pose_model).exists():
        pose_b = load_model(args.pose_model, "pose")
    else:
        # No pose model yet: motion gestures only (no palm gate, no fist/like actions).
        print(f"{args.pose_model} not found - no pose model yet, so no gesture can fire")
        pose_b = None
        cfg.use_pose_gate = False
    print(f"motion gate: threshold {cfg.motion_threshold}, confirm {cfg.motion_confirm_s}s, "
          f"window {window_s}s{'  [DRY RUN - no keys sent]' if args.dry_run else ''}")
    gate = Gate(cfg, pose_negative=pose_b["negative"] if pose_b else "no_gesture",
                motion_negative=motion_b["negative"], window_s=window_s)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {args.camera}")
    track = deque()                       # (t, motion_sample)
    t_start = time.monotonic()
    last_ts_ms = -1
    last_action, last_action_t = "", 0.0

    with HandTracker(args.hand_model, mode="video") as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.monotonic() - t_start
            ts_ms = max(int(t * 1000), last_ts_ms + 1)
            last_ts_ms = ts_ms
            h, w = frame.shape[:2]

            # IMPORTANT: landmark the UN-flipped frame (matches training data).
            det = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ts_ms)
            pose = motion = None
            if det is not None:
                lms, hand = det
                pf = pose_features(lms, hand, w, h)
                if pf is not None and pose_b is not None:
                    pose = predict(pose_b, pf)
                track.append((t, motion_sample(lms, w, h)))
            while track and track[0][0] < t - window_s - 0.5:
                track.popleft()
            if cfg.motion_actions and len(track) >= 3:     # motion off by default
                win = resample_window([a for a, _ in track], [b for _, b in track], t, window_s)
                if win is not None:
                    mf = model_input(motion_b["model"], win)
                    if mf is not None:
                        motion = predict(motion_b, mf)

            action = gate.update(t, pose, motion)
            if action:
                send(action, args.dry_run)
                last_action, last_action_t = action, t
                track.clear()             # don't re-detect the same swipe

            if not args.no_preview:
                view = cv2.flip(frame, 1)  # mirror for display only
                lines = [
                    f"pose:   {pose[0]} {pose[1]:.2f}" if pose else "pose:   -",
                    f"motion: {motion[0]} {motion[1]:.2f}" if motion else "motion: -",
                ]
                if t - last_action_t < 1.5 and last_action:
                    lines.append(f">> {last_action}")
                for i, s in enumerate(lines):
                    cv2.putText(view, s, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (0, 255, 0), 2)
                cv2.imshow("gesture control (q to quit)", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
