"""Extract motion (swipe / zoom) features from Jester with MediaPipe.

Jester frames are 12 fps. Each frame gets a timestamp of index/12 s and the
track is resampled onto the same seconds-based grid used live (features.py),
so the 30 fps webcam and the 12 fps dataset line up.

For gesture clips we keep the 1 s window with the most activity (the clip is
~3 s, the gesture is only part of it). For negative clips we keep random windows.

Example:
  python extract_jester.py --frames-root D:/jester/20bn-jester-v1 \
      --csv D:/jester/jester-v1-train.csv --out data/motion_train.npz
"""
import argparse
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from features import (FEATURE_VERSION, MOTION_HZ, MOTION_WINDOW_S,
                      motion_activity, motion_features, motion_sample,
                      resample_window)
from landmarker import DEFAULT_MODEL, HandTracker

JESTER_FPS = 12

# Jester label -> our motion class. Check these strings against
# jester-v1-labels.csv after download.
LABEL_MAP = {
    "Swiping Left": "swipe_left",
    "Swiping Right": "swipe_right",
    "Zooming In With Two Fingers": "zoom_in",
    "Zooming In With Full Hand": "zoom_in",
    "Zooming Out With Two Fingers": "zoom_out",
    "Zooming Out With Full Hand": "zoom_out",
    "No gesture": "none",
    "Doing other things": "none",
}
# Other Jester gestures make good hard negatives (hand moving, but not a command).
HARD_NEGATIVES = {
    "Sliding Two Fingers Left", "Sliding Two Fingers Right",
    "Sliding Two Fingers Up", "Sliding Two Fingers Down",
    "Swiping Up", "Swiping Down", "Shaking Hand", "Drumming Fingers",
    "Rolling Hand Forward", "Rolling Hand Backward",
    "Pushing Hand Away", "Pulling Hand In", "Thumb Up", "Stop Sign",
}


def clip_track(tracker, clip_dir):
    times, samples = [], []
    frames = sorted(Path(clip_dir).glob("*.jpg"))
    for i, f in enumerate(frames):
        img = cv2.imread(str(f))
        if img is None:
            continue
        det = tracker.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if det is None:
            continue
        times.append(i / JESTER_FPS)
        samples.append(motion_sample(det[0], img.shape[1], img.shape[0]))
    return np.array(times), np.array(samples), len(frames)


def windows(times, samples, n_frames):
    """All valid 1 s windows, ending on each frame time."""
    out = []
    for k in range(n_frames):
        t_end = k / JESTER_FPS
        if t_end < MOTION_WINDOW_S:
            continue
        w = resample_window(times, samples, t_end)
        if w is not None:
            out.append(w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-root", required=True, help="folder with <id>/00001.jpg")
    ap.add_argument("--csv", required=True, help="jester-v1-train.csv or -validation.csv (id;label)")
    ap.add_argument("--max-per-class", type=int, default=3000)
    ap.add_argument("--max-hard-negatives", type=int, default=3000)
    ap.add_argument("--neg-windows-per-clip", type=int, default=2)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for line in Path(args.csv).read_text().splitlines():
        if ";" not in line:
            continue
        cid, label = line.split(";", 1)
        if label in LABEL_MAP or label in HARD_NEGATIVES:
            rows.append((cid, label))
    rng.shuffle(rows)
    print(f"{len(rows)} candidate clips")

    X, y, src = [], [], []
    kept, tried, hard = Counter(), Counter(), 0
    with HandTracker(args.model, mode="image", min_detection=0.4) as tracker:
        for n, (cid, label) in enumerate(rows):
            target = LABEL_MAP.get(label, "none")
            is_hard = label in HARD_NEGATIVES
            if kept[target] >= args.max_per_class and not is_hard:
                continue
            if is_hard and hard >= args.max_hard_negatives:
                continue
            stat_key = "hard_negative" if is_hard else target
            tried[stat_key] += 1
            times, samples, n_frames = clip_track(tracker, Path(args.frames_root) / cid)
            if len(times) < 3:
                continue
            ws = windows(times, samples, n_frames)
            if not ws:
                continue
            if target == "none":
                picks = rng.sample(ws, min(args.neg_windows_per_clip, len(ws)))
            else:
                picks = [max(ws, key=motion_activity)]
            for w in picks:
                f = motion_features(w)
                if f is None:
                    continue
                X.append(f); y.append(target); src.append(label)
            kept[stat_key] += 1
            hard += int(is_hard)
            if n % 500 == 0:
                print(f"  {n} clips | kept {dict(kept)}")
            if (all(kept[c] >= args.max_per_class for c in set(LABEL_MAP.values()))
                    and hard >= args.max_hard_negatives):
                break

    print("\nclips with a usable hand track (report this in the write-up):")
    for c in sorted(tried):
        print(f"  {c:12s} {kept[c]:6d} / {tried[c]:6d}  ({kept[c] / tried[c]:.1%})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=np.array(X, np.float32), y=np.array(y),
                        source_label=np.array(src), kind="motion",
                        feature_version=FEATURE_VERSION,
                        window_s=MOTION_WINDOW_S, hz=MOTION_HZ)
    print(f"saved {len(X)} samples -> {args.out}")


if __name__ == "__main__":
    main()
