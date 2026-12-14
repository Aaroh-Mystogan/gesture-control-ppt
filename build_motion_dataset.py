"""Build the motion training set from cached IPN landmark tracks (no MediaPipe).

  python extract_ipn.py [--shard i/K]      # once: video -> data/ipn_tracks/<video>.npz
  python build_motion_dataset.py           # tracks -> windows -> data/motion_all.npz
  python build_motion_dataset.py --compare data/motion_all_v2.npz   # exact-reproduction check

Window selection, labels and subject groups are those of extract_ipn.py
(gesture_windows / negative_windows / LABEL_MAP / subject_id), applied to the
per-frame samples features.motion_sample() computes from the cached landmarks.
So a features.py change only needs this script + train.py, never MediaPipe.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from extract_ipn import (DEFAULT_ANNOT_DIR, DEFAULT_TRACKS, LABEL_MAP, SPLIT_FILES,
                         gesture_windows, load_track, negative_windows, parse_annotations,
                         subject_id, track_path, video_rng)
from features import FEATURE_VERSION, MOTION_HZ, MOTION_WINDOW_S, motion_features, motion_sample

PROJECT = Path(__file__).resolve().parent


def track_samples(track):
    """Cached track -> (times, per-frame motion samples) exactly as live/extraction computes them."""
    w, h = int(track["width"]), int(track["height"])
    lms = track["landmarks"]
    samples = np.array([motion_sample(lm, w, h) for lm in lms], np.float32)
    return track["times"], samples.reshape(len(lms), -1) if len(lms) else samples


def video_windows(track, segments, seed, windows_per_gesture=3, windows_per_negative=3,
                  window_s=MOTION_WINDOW_S):
    """Yield (segment, [(window, features)]) for one video, same rules as before the cache."""
    times, samples = track_samples(track)
    fps = float(track["fps"])
    rng = video_rng(seed, str(track["video"]))
    for r in segments:
        t0, t1 = (r["start"] - 1) / fps, (r["end"] - 1) / fps
        if r["label"] == "D0X":
            ws = negative_windows(times, samples, t0, t1, rng, windows_per_negative, window_s)
        else:
            ws = gesture_windows(times, samples, t0, t1,
                                 n_windows=windows_per_gesture if r["label"] in LABEL_MAP else 1,
                                 window_s=window_s)
        pairs = [(w, motion_features(w)) for w in ws]
        yield r, [(w, f) for w, f in pairs if f is not None]


def load_segments(annotations):
    by_video = defaultdict(list)
    for a in annotations:
        for r in parse_annotations(a):
            by_video[r["video"]].append(r)
    return by_video


def compare(out, ref_path):
    ref = np.load(ref_path, allow_pickle=False)
    ok = True
    for k in ("X", "y", "source_label", "groups"):
        same = ref[k].shape == out[k].shape and np.array_equal(ref[k], out[k])
        ok &= same
        print(f"  {k:13s} {'IDENTICAL' if same else 'DIFFERENT'}  {out[k].shape} vs {ref[k].shape}")
    print("reproduction check:", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["all", "train", "test"], default="all")
    ap.add_argument("--annotations", nargs="+", default=None)
    ap.add_argument("--tracks-dir", default=str(DEFAULT_TRACKS))
    ap.add_argument("--out", default=str(PROJECT / "data" / "motion_all.npz"))
    ap.add_argument("--windows-per-gesture", type=int, default=3)
    ap.add_argument("--windows-per-negative", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window-s", type=float, default=MOTION_WINDOW_S,
                    help="motion window length in seconds (stored in the file and the model)")
    ap.add_argument("--compare", default=None,
                    help="existing feature file; exit 1 unless X/y/source_label/groups are identical")
    args = ap.parse_args()

    annotations = args.annotations or [str(DEFAULT_ANNOT_DIR / f) for f in SPLIT_FILES[args.split]]
    by_video = load_segments(annotations)
    videos = sorted(by_video)
    missing = [v for v in videos if not track_path(args.tracks_dir, v).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(videos)} videos have no cached track "
                         f"(e.g. {missing[:3]}) - run extract_ipn.py first")

    X, W, y, src, groups = [], [], [], [], []
    seg_total, seg_used, frames_total, frames_hand = Counter(), Counter(), 0, 0
    for v in videos:
        tr = load_track(track_path(args.tracks_dir, v))
        frames_total += int(tr["n_frames"])
        frames_hand += len(tr["times"])
        for r, feats in video_windows(tr, by_video[v], args.seed, args.windows_per_gesture,
                                      args.windows_per_negative, args.window_s):
            target = LABEL_MAP.get(r["label"], "none")
            key = target if r["label"] in LABEL_MAP else "hard_negative"
            seg_total[key] += 1
            seg_used[key] += bool(feats)
            for w, f in feats:
                X.append(f); W.append(w)
                y.append(target); src.append(r["label"]); groups.append(subject_id(v))

    print(f"{len(videos)} videos, hand detected in {frames_hand / max(frames_total, 1):.1%} "
          f"of {frames_total} frames")
    print("segments with usable windows:")
    for k in sorted(seg_total):
        print(f"  {k:14s} {seg_used[k]:5d} / {seg_total[k]:5d}")
    print("samples per class:", dict(sorted(Counter(y).items())), f"total {len(y)}")
    print(f"feature version {FEATURE_VERSION}, window {args.window_s}s, "
          f"{len(X[0]) if X else 0} features per sample")

    out = {"X": np.array(X, np.float32), "y": np.array(y), "source_label": np.array(src),
           "groups": np.array(groups)}
    if args.compare:
        if not compare(out, args.compare):
            raise SystemExit(1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # W: the raw resampled windows (n, T, 67) - for mirror augmentation and sequence models
    np.savez_compressed(args.out, **out, W=np.array(W, np.float32), kind="motion", feature_version=FEATURE_VERSION,
                        window_s=args.window_s, hz=MOTION_HZ, videos=np.array(videos))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
