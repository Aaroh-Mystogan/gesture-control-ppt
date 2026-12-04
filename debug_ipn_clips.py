"""Look at what IPN gestures actually are (uses cached tracks; video only for pixels).

  python debug_ipn_clips.py                    # debug/<class>.mp4 + debug/<class>_strip.png
  python debug_ipn_clips.py --stats-only       # per-class motion statistics table

Each clip shows N examples (different subjects): landmarks + skeleton, wrist
trail, palm-centre trail, and a bar that is red while the annotated gesture is
active. Played at half speed. The filmstrip PNG shows hand crops across the
gesture. The stats table says WHAT moves (wrist vs fingers vs openness vs
rotation) per class, in hand-lengths.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from extract_ipn import (DEFAULT_ANNOT_DIR, DEFAULT_TRACKS, DEFAULT_VIDEOS, LABEL_MAP,
                         SPLIT_FILES, find_video, load_track, subject_id, track_path)
from build_motion_dataset import load_segments

PROJECT = Path(__file__).resolve().parent
SHOW = {"G05": "swipe_left (IPN throw left)", "G06": "swipe_right (IPN throw right)",
        "G10": "zoom_in (IPN zoom in)", "G11": "zoom_out (IPN zoom out)"}
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
         (17, 18), (18, 19), (19, 20)]
TIPS, PALM = [4, 8, 12, 16, 20], [0, 5, 9, 13, 17]


def pick_examples(by_video, code, n, seed):
    """n segments of `code` from n different subjects, deterministic."""
    rng = np.random.default_rng(seed)
    cands = defaultdict(list)
    for v, segs in sorted(by_video.items()):
        for r in segs:
            if r["label"] == code:
                cands[subject_id(v)].append((v, r))
    subjects = sorted(cands)
    chosen = rng.choice(len(subjects), size=min(n, len(subjects)), replace=False)
    return [cands[subjects[i]][rng.integers(len(cands[subjects[i]]))] for i in sorted(chosen)]


def draw_clip(writer, video_path, track, seg, title, pad_s=0.6, size=(640, 480)):
    fps = float(track["fps"])
    f0 = max(0, seg["start"] - 1 - int(pad_s * fps))
    f1 = seg["end"] - 1 + int(pad_s * fps)
    frame_of = {int(round(t * fps)): k for k, t in enumerate(track["times"])}
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    trail_w, trail_p, crops = [], [], []
    for i in range(f0, f1 + 1):
        ok, img = cap.read()
        if not ok:
            break
        h, w = img.shape[:2]
        active = seg["start"] - 1 <= i <= seg["end"] - 1
        k = frame_of.get(i)
        if k is not None:
            pts = track["landmarks"][k][:, :2] * [w, h]
            for a, b in BONES:
                cv2.line(img, tuple(map(int, pts[a])), tuple(map(int, pts[b])), (0, 255, 0), 2)
            for j, p in enumerate(pts):
                col = (0, 0, 255) if j in TIPS else (255, 0, 0) if j == 0 else (0, 200, 255)
                cv2.circle(img, tuple(map(int, p)), 4 if j in TIPS or j == 0 else 2, col, -1)
            trail_w.append(tuple(map(int, pts[0])))
            trail_p.append(tuple(map(int, pts[PALM].mean(0))))
            if active:
                crops.append((i, pts))
        for tr, col in ((trail_w, (255, 0, 0)), (trail_p, (255, 0, 255))):
            for a, b in zip(tr[-45:], tr[-44:]):
                cv2.line(img, a, b, col, 2)
        cv2.rectangle(img, (0, 0), (w, 34), (0, 0, 200) if active else (60, 60, 60), -1)
        cv2.putText(img, f"{title} | t={i / fps:5.2f}s {'GESTURE' if active else ''}"
                    f"{'' if k is not None else ' (no hand)'}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, "blue=wrist trail  magenta=palm centre  red=fingertips", (8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(cv2.resize(img, size))
    cap.release()
    return crops


def filmstrip(video_path, crops, n=8, cell=180):
    """n hand crops evenly spaced across the gesture, landmarks drawn."""
    if not crops:
        return np.zeros((cell, cell * n, 3), np.uint8)
    pick = [crops[int(j)] for j in np.linspace(0, len(crops) - 1, min(n, len(crops)))]
    all_pts = np.concatenate([p for _, p in crops])
    cx, cy = all_pts.mean(0)
    half = max(np.ptp(all_pts[:, 0]), np.ptp(all_pts[:, 1])) / 2 + 30
    cap = cv2.VideoCapture(str(video_path))
    cells = []
    for i, pts in pick:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        for a, b in BONES:
            cv2.line(img, tuple(map(int, pts[a])), tuple(map(int, pts[b])), (0, 255, 0), 2)
        for j in TIPS:
            cv2.circle(img, tuple(map(int, pts[j])), 4, (0, 0, 255), -1)
        h, w = img.shape[:2]
        x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
        crop = img[y0:int(min(cy + half, h)), x0:int(min(cx + half, w))]
        cells.append(cv2.resize(crop, (cell, cell)))
    cap.release()
    return np.hstack(cells)


# --------------------------------------------------------------------------
def segment_stats(track, seg):
    """What moves during a segment, in hand-lengths (median wrist-middleMCP)."""
    fps = float(track["fps"])
    t0, t1 = (seg["start"] - 1) / fps, (seg["end"] - 1) / fps
    m = (track["times"] >= t0) & (track["times"] <= t1)
    if m.sum() < 5:
        return None
    w, h = float(track["width"]), float(track["height"])
    P = track["landmarks"][m].astype(np.float64) * [w, h, w]
    scale_t = np.linalg.norm(P[:, 9, :2] - P[:, 0, :2], axis=1)
    scale = np.median(scale_t)
    if scale < 1e-6:
        return None
    wrist = P[:, 0, :2] / scale
    palm = P[:, PALM, :2].mean(1) / scale
    tips_rel = (P[:, TIPS, :2] - P[:, :1, :2]) / scale              # fingertips vs wrist
    open_t = np.linalg.norm(P[:, TIPS, :2] - P[:, PALM, :2].mean(1, keepdims=True), axis=2).mean(1) / scale
    ang = np.unwrap(np.arctan2(P[:, 9, 1] - P[:, 0, 1], P[:, 9, 0] - P[:, 0, 0]))
    zrel = (P[:, TIPS, 2] - P[:, :1, 2]).mean(1) / scale            # fingertips depth vs wrist
    pinch = np.linalg.norm(P[:, 4, :2] - P[:, 8, :2], axis=1) / scale
    rng = lambda a: float(np.ptp(a, axis=0).max()) if a.ndim > 1 else float(np.ptp(a))
    return {
        "dur_s": t1 - t0,
        "wrist_net_x": wrist[-1, 0] - wrist[0, 0], "wrist_net_y": wrist[-1, 1] - wrist[0, 1],
        "wrist_range": rng(wrist), "palm_range": rng(palm),
        "tips_rel_range": float(np.ptp(tips_rel, axis=0).max(axis=1).mean()),   # avg over fingers
        "index_rel_net_x": tips_rel[-1, 1, 0] - tips_rel[0, 1, 0],
        "openness_range": rng(open_t), "openness_net": open_t[-1] - open_t[0],
        "pinch_range": rng(pinch), "pinch_net": pinch[-1] - pinch[0],
        "rot_range_deg": float(np.degrees(np.ptp(ang))),
        "scale_ratio": float(scale_t.max() / max(scale_t.min(), 1e-6)),
        "tip_depth_range": rng(zrel),
        "hand_frac": float(m.sum() / max(1, round((t1 - t0) * fps) + 1)),
    }


def stats_table(by_video, tracks_dir, codes):
    acc = defaultdict(list)
    for v, segs in sorted(by_video.items()):
        p = track_path(tracks_dir, v)
        if not p.exists():
            continue
        tr = load_track(p)
        for r in segs:
            if r["label"] in codes:
                s = segment_stats(tr, r)
                if s:
                    acc[r["label"]].append(s)
    keys = list(next(iter(acc.values()))[0])
    print("median over segments (hand-lengths; rot in degrees; scale_ratio = max/min apparent hand size)")
    print(f"{'code':10s} {'n':>4} " + " ".join(f"{k[:14]:>14}" for k in keys))
    for c in codes:
        if c not in acc:
            continue
        name = (LABEL_MAP.get(c, c) if c in LABEL_MAP else c)[:10]
        med = {k: np.median([s[k] for s in acc[c]]) for k in keys}
        print(f"{name:10s} {len(acc[c]):4d} " + " ".join(f"{med[k]:14.2f}" for k in keys))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks-dir", default=str(DEFAULT_TRACKS))
    ap.add_argument("--videos-root", default=str(DEFAULT_VIDEOS))
    ap.add_argument("--out-dir", default=str(PROJECT / "debug"))
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()

    by_video = load_segments([str(DEFAULT_ANNOT_DIR / f) for f in SPLIT_FILES["all"]])
    stats_table(by_video, args.tracks_dir,
                ["G05", "G06", "G10", "G11", "D0X", "G01", "G02", "G03", "G04", "G07", "G08", "G09", "B0A", "B0B"])
    if args.stats_only:
        return
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for code, title in SHOW.items():
        name = LABEL_MAP[code]
        fps_out = 15                                  # IPN is 30 fps -> half speed
        writer = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps_out, (640, 480))
        strips = []
        for v, seg in pick_examples(by_video, code, args.examples, args.seed):
            tr = load_track(track_path(args.tracks_dir, v))
            vp = find_video(args.videos_root, v, index)
            crops = draw_clip(writer, vp, tr, seg, f"{title} | {v}")
            strip = filmstrip(vp, crops)
            cv2.putText(strip, v, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            strips.append(strip)
            print(f"  {name}: {v} frames {seg['start']}-{seg['end']} "
                  f"({(seg['end'] - seg['start'] + 1) / float(tr['fps']):.2f}s)")
        writer.release()
        cv2.imwrite(str(out / f"{name}_strip.png"), np.vstack(strips))
    print(f"saved clips + filmstrips -> {out}")


if __name__ == "__main__":
    main()
