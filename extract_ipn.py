"""Extract motion (swipe / zoom) features from IPN Hand with MediaPipe.

IPN Hand: 200 continuous webcam videos, 640x480 @ 30 fps, with annotated
segments (start/end frame + class). We track the hand through each whole video
in VIDEO mode (same as the live controller), then cut 1 s windows from the
annotated segments.

Class mapping (IPN label codes):
  G05 Throw left  -> swipe_left      G10 Zoom in  -> zoom_in
  G06 Throw right -> swipe_right     G11 Zoom out -> zoom_out
  D0X Non-gesture -> none            everything else -> none (hard negatives)

Default layout (inside the project folder):
  data/ipn/videos/*.avi
  data/ipn/annotations/Annot_TrainList.txt, Annot_TestList.txt

  python extract_ipn.py --check          # parse + find videos only
  python extract_ipn.py                  # track ALL 200 videos -> data/ipn_tracks/<video>.npz
  python extract_ipn.py --shard 3/10     # one of 10 parallel slices (same cache files)
  python build_motion_dataset.py         # cached tracks -> windows -> data/motion_all.npz

This script only runs MediaPipe and caches the raw landmark tracks (times,
21 x/y/z landmarks, handedness, frame size per detected frame). Windows and
features are built from the cache, so feature experiments never re-run
MediaPipe. The window-selection helpers below are shared with
build_motion_dataset.py.

Our own recordings are the test set, so by default every IPN video is used for
training. Model/threshold choices are made with cross-validation grouped by
subject (train.py --cv). --split train/test is kept for optional experiments.
"""
import argparse
import csv
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from features import (FEATURE_VERSION, MOTION_HZ, MOTION_WINDOW_S,
                      motion_activity, motion_features, resample_window)

LABEL_MAP = {
    "G05": "swipe_left",
    "G06": "swipe_right",
    "G10": "zoom_in",
    "G11": "zoom_out",
    "D0X": "none",
}
TARGETS = sorted(set(LABEL_MAP.values()))
VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv")
PROJECT = Path(__file__).resolve().parent
DEFAULT_VIDEOS = PROJECT / "data" / "ipn" / "videos"
DEFAULT_ANNOT_DIR = PROJECT / "data" / "ipn" / "annotations"
SPLIT_FILES = {"train": ["Annot_TrainList.txt"], "test": ["Annot_TestList.txt"],
               "all": ["Annot_TrainList.txt", "Annot_TestList.txt"]}
DEFAULT_OUT = {"train": PROJECT / "data" / "motion_train.npz",
               "test": PROJECT / "data" / "motion_val.npz",
               "all": PROJECT / "data" / "motion_all.npz"}


def subject_id(video):
    """'1CM42_11_R_#205' -> '1CM42_11' (session + subject), used as CV group."""
    return "_".join(video.split("_")[:2])


# --------------------------------------------------------------------------
# Annotations
# --------------------------------------------------------------------------
def parse_annotations(path):
    """Return list of dicts: video, label, start, end (1-based inclusive frames).

    Expected columns (with or without a header row):
        video, label, id, t_start, t_end, frames
    If your file differs, --check will show it; adjust the column indices here.
    """
    rows = []
    with open(path, newline="") as f:
        for rec in csv.reader(f):
            rec = [r.strip() for r in rec if r.strip() != ""]
            if len(rec) < 5:
                continue
            if not rec[3].lstrip("-").isdigit():      # header row
                continue
            rows.append({"video": rec[0], "label": rec[1],
                         "start": int(rec[3]), "end": int(rec[4])})
    return rows


def parse_shard(text):
    """'2/7' -> (2, 7). Shards are 1-based."""
    try:
        i, k = (int(p) for p in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--shard must look like i/K, got {text!r}")
    if not 1 <= i <= k:
        raise argparse.ArgumentTypeError(f"--shard needs 1 <= i <= K, got {text!r}")
    return i, k


def shard_slice(videos, i, k):
    """i-th (1-based) of k contiguous slices of the sorted video list.
    Slices never overlap and together cover every video; concatenating shard
    outputs in order 1..k reproduces the unsharded output exactly."""
    videos = sorted(videos)
    n = len(videos)
    return videos[(i - 1) * n // k: i * n // k]


def video_rng(seed, video):
    """Per-video RNG so random negative windows don't depend on which other
    videos were processed before (i.e. on sharding)."""
    return random.Random(f"{seed}:{video}")


def find_video(root, name, index):
    if not index:
        for p in Path(root).rglob("*"):
            if p.suffix.lower() in VIDEO_EXTS:
                index[p.stem] = p
    return index.get(name) or index.get(Path(name).stem)


# --------------------------------------------------------------------------
# Window selection (pure functions - unit tested)
# --------------------------------------------------------------------------
def gesture_windows(times, samples, t0, t1, n_windows=3, shift_s=0.1, tail_s=0.3,
                    window_s=MOTION_WINDOW_S):
    """Best window_s window around a gesture segment [t0, t1] (seconds), plus
    copies shifted by +/- shift_s for timing robustness."""
    step = 1.0 / MOTION_HZ
    ends = np.arange(t0 + 0.3, t1 + tail_s + 1e-9, step)
    ends = ends[ends >= window_s]
    scored = []
    for e in ends:
        w = resample_window(times, samples, e, window_s)
        if w is not None:
            scored.append((motion_activity(w), e))
    if not scored:
        return []
    _, best = max(scored)
    out = []
    for k in range(n_windows):
        off = 0.0 if k == 0 else shift_s * ((k + 1) // 2) * (1 if k % 2 else -1)
        w = resample_window(times, samples, best + off, window_s)
        if w is not None:
            out.append(w)
    return out


def negative_windows(times, samples, t0, t1, rng, n_windows=3, window_s=MOTION_WINDOW_S):
    """Random window_s windows fully inside a non-gesture segment."""
    lo = t0 + window_s
    if t1 <= lo:
        return []
    out = []
    for _ in range(n_windows * 3):
        if len(out) >= n_windows:
            break
        w = resample_window(times, samples, rng.uniform(lo, t1), window_s)
        if w is not None:
            out.append(w)
    return out


# --------------------------------------------------------------------------
# Landmark track cache: MediaPipe runs ONCE per video; every feature
# experiment afterwards reads data/ipn_tracks/<video>.npz
# --------------------------------------------------------------------------
DEFAULT_TRACKS = PROJECT / "data" / "ipn_tracks"


def track_path(tracks_dir, video):
    return Path(tracks_dir) / f"{video}.npz"


def track_video(path, model):
    """Run HandLandmarker (VIDEO mode, un-flipped frames, like the live
    controller) over every frame. Returns a dict for the track cache."""
    import cv2
    from landmarker import HandTracker

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    times, lms, hands, i, w, h = [], [], [], 0, 0, 0
    with HandTracker(model, mode="video") as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            t = i / fps
            det = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int(t * 1000))
            if det is not None:
                times.append(t)
                lms.append(det[0])
                hands.append(det[1])
            i += 1
    cap.release()
    return {"times": np.array(times, np.float64),
            "landmarks": np.array(lms, np.float32).reshape(-1, 21, 3),  # normalized x, y, z
            "handedness": np.array(hands, dtype="<U5"),
            "width": w, "height": h, "fps": fps, "n_frames": i}


def save_track(path, track, video):
    """Atomic write so a killed shard never leaves a half-written cache file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, video=video, **track)
    os.replace(tmp, path)


def load_track(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["all", "train", "test"], default="all")
    ap.add_argument("--videos-root", default=str(DEFAULT_VIDEOS))
    ap.add_argument("--annotations", nargs="+", default=None,
                    help="defaults to the IPN train+test lists for --split all")
    ap.add_argument("--tracks-dir", default=str(DEFAULT_TRACKS),
                    help="per-video landmark cache (then run build_motion_dataset.py)")
    ap.add_argument("--overwrite", action="store_true", help="re-track videos already cached")
    ap.add_argument("--check", action="store_true", help="only parse annotations and find videos")
    ap.add_argument("--max-videos", type=int, default=0, help="0 = all (use small for a test run)")
    ap.add_argument("--shard", type=parse_shard, default=None, metavar="i/K",
                    help="process only the i-th of K slices of the sorted video list "
                         "(run K processes in parallel; each video gets its own cache file)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--seed", type=int, default=0, help="only used to pick --max-videos")
    args = ap.parse_args()

    args.annotations = args.annotations or [str(DEFAULT_ANNOT_DIR / f) for f in SPLIT_FILES[args.split]]
    print(f"annotations: {args.annotations}\nvideos:      {args.videos_root}\ntracks:      {args.tracks_dir}")
    rows = [r for a in args.annotations for r in parse_annotations(a)]
    by_video = defaultdict(list)
    for r in rows:
        by_video[r["video"]].append(r)
    index = {}
    missing = [v for v in by_video if find_video(args.videos_root, v, index) is None]

    print(f"{len(rows)} segments in {len(by_video)} videos")
    print("first rows:", rows[:3])
    print("label counts:", dict(Counter(r["label"] for r in rows)))
    print("mapped:", dict(Counter(LABEL_MAP.get(r["label"], "none(hard)") for r in rows)))
    print(f"videos found: {len(by_video) - len(missing)} / {len(by_video)}")
    if missing:
        print("  missing e.g.:", missing[:5])
    unknown = set(LABEL_MAP) - {r["label"] for r in rows}
    if unknown:
        print(f"WARNING: expected labels not found: {sorted(unknown)} - check LABEL_MAP")
    if args.check:
        return

    from landmarker import DEFAULT_MODEL
    model = args.model or str(DEFAULT_MODEL)
    videos = sorted(v for v in by_video if v not in missing)
    if args.max_videos:                       # random subset for a test run, kept sorted
        videos = sorted(random.Random(args.seed).sample(videos, min(args.max_videos, len(videos))))
    if args.shard:
        videos = shard_slice(videos, *args.shard)
        print(f"shard {args.shard[0]}/{args.shard[1]}: {len(videos)} videos "
              f"({videos[0] if videos else '-'} .. {videos[-1] if videos else '-'})")

    frames_total = frames_hand = skipped = 0
    for n, v in enumerate(videos, 1):
        out = track_path(args.tracks_dir, v)
        if out.exists() and not args.overwrite:
            skipped += 1
            print(f"  [{n}/{len(videos)}] {v}: cached, skipped", flush=True)
            continue
        tr = track_video(find_video(args.videos_root, v, index), model)
        save_track(out, tr, v)
        frames_total += tr["n_frames"]
        frames_hand += len(tr["times"])
        print(f"  [{n}/{len(videos)}] {v}: hand in {len(tr['times'])}/{tr['n_frames']} frames "
              f"-> {out.name}", flush=True)

    print(f"\nhand detected in {frames_hand / max(frames_total, 1):.1%} of newly tracked frames "
          f"({skipped} videos already cached)")
    print(f"done: {len(videos)} videos -> {args.tracks_dir}")


if __name__ == "__main__":
    main()
