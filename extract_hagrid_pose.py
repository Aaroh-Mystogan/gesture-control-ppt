"""Build the pose dataset (command poses) from the HaGRID 500k/384p sample with MediaPipe.

Classes (PROPOSAL.md, decisions 2026-11-27):
  thumb_left   <- HaGRID "like" box, crop rotated 90 deg CLOCKWISE (thumb points to IMAGE right
                  = the person's own LEFT in our un-flipped webcam image)       -> previous
  thumb_right  <- HaGRID "dislike" box, crop rotated 90 deg CLOCKWISE (thumb points to IMAGE left
                  = the person's own RIGHT)                                      -> next
  ok           <- "ok" box                                                       -> pen on
  fist         <- "fist" box                                                     -> pen off + erase
  none         <- every other gesture class, the relaxed second hand ("no_gesture" boxes) and
                  UPRIGHT like / dislike (people do thumbs up/down while talking); capped per source
Labels depend only on the thumb direction IN THE IMAGE, so they are right whether a HaGRID photo
was mirrored or not (the sample contains both - see REPORT_NOTES.md 2026-11-27).

Per annotated box: square crop around the box enlarged by --pad (hands are only ~60-80 px),
padded with black where it leaves the image, resized to --crop px, rotated if needed, then
MediaPipe HandLandmarker (IMAGE mode, 2 hands; the hand nearest the crop centre is kept).
Raw landmarks are saved (crop-normalised x, y and z), with handedness, crop geometry, source
class, rotation and user_id, so features can be recomputed later without MediaPipe.
Failures are kept too (detected = False) for the detection-rate report.

  python extract_hagrid_pose.py --plan           # job list once -> data/hagrid_pose/jobs.npz
  python extract_hagrid_pose.py --shard 1/4      # one worker; run 1/4 ... 4/4 in parallel
  python extract_hagrid_pose.py --merge          # -> data/hagrid_pose.npz + report
  python extract_hagrid_pose.py --debug          # debug/hagrid_<label>.png from the merged file

There is no official split in this sample: use 5-fold CV grouped by user_id.
"""
import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
DEFAULT_DATA = ROOT / "data" / "hagrid" / "hagrid-sample-500k-384p"
DEFAULT_OUT = ROOT / "data" / "hagrid_pose"
MERGED = ROOT / "data" / "hagrid_pose.npz"

# source class -> (label, rotation code). Rotation in degrees clockwise.
TARGETS = {"like": ("thumb_left", 90), "dislike": ("thumb_right", 90),
           "ok": ("ok", 0), "fist": ("fist", 0)}
LABELS = ["thumb_left", "thumb_right", "ok", "fist", "none"]


def parse_shard(s):
    i, k = (int(x) for x in s.split("/"))
    if not 1 <= i <= k:
        raise ValueError(f"bad shard {s}")
    return i, k


def build_jobs(data_dir, none_cap, no_gesture_cap, max_per_class, seed):
    """Deterministic list of jobs: (source, label, rot, class_dir, image_id, box_idx, bbox, user, lead)."""
    ann_dir = Path(data_dir) / "ann_train_val"
    rng = random.Random(seed)
    by_source = defaultdict(list)
    for jf in sorted(ann_dir.glob("*.json")):
        cls = jf.stem
        ann = json.load(open(jf))
        for image_id in sorted(ann):
            a = ann[image_id]
            for b, (box, lab) in enumerate(zip(a["bboxes"], a["labels"])):
                rec = (cls, image_id, b, box, a.get("user_id", ""), a.get("leading_hand", ""))
                if lab == "no_gesture":
                    by_source["no_gesture"].append(rec)
                elif lab != cls:
                    continue                          # shouldn't happen; keep sources clean
                elif cls in TARGETS:
                    by_source[cls].append(rec)
                    if cls in ("like", "dislike"):     # upright thumbs = hard negatives
                        by_source[cls + "_upright"].append(rec)
                else:
                    by_source[cls].append(rec)
    jobs = []
    for src in sorted(by_source):
        recs = by_source[src]
        if src in TARGETS:
            label, rot = TARGETS[src]
            cap = max_per_class
        else:
            label, rot = "none", 0
            cap = no_gesture_cap if src == "no_gesture" else none_cap
        if cap and len(recs) > cap:
            recs = rng.sample(recs, cap)
            recs.sort(key=lambda r: (r[0], r[1], r[2]))
        jobs += [(src, label, rot) + r for r in recs]
    return jobs


def crop_box(img, box, pad, out):
    """Square crop around a normalised [x, y, w, h] box, enlarged by (1 + pad), black padding
    outside the image, resized to out x out. -> (crop, side_px)."""
    H, W = img.shape[:2]
    x, y, w, h = box
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    side = max(w * W, h * H) * (1 + pad)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = max(int(round(side)), 8)
    padded = cv2.copyMakeBorder(img, s, s, s, s, cv2.BORDER_CONSTANT, value=0)
    c = padded[y0 + s:y0 + 2 * s, x0 + s:x0 + 2 * s]
    return cv2.resize(c, (out, out), interpolation=cv2.INTER_LINEAR), side


def rotate(img, rot):
    if rot == 0:
        return img
    if rot == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if rot == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(rot)


class Detector:
    def __init__(self, model_path, min_conf=0.3):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf)
        self.lm = vision.HandLandmarker.create_from_options(opts)

    def __call__(self, bgr):
        """-> (landmarks (21,3) crop-normalised, handedness, score, n_hands) or None.
        Keeps the hand whose landmark centre is nearest the crop centre."""
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        res = self.lm.detect(img)
        if not res.hand_landmarks:
            return None
        cands = [np.array([(p.x, p.y, p.z) for p in h], np.float32) for h in res.hand_landmarks]
        i = int(np.argmin([np.hypot(*(c[:, :2].mean(0) - 0.5)) for c in cands]))
        hd = res.handedness[i][0]
        return cands[i], hd.category_name, float(hd.score), len(cands)


FIELDS = ["source", "label", "rotation", "image_class", "image_id", "box_idx", "bbox", "user_id",
          "leading_hand"]


def plan(args):
    """Build the job list ONCE (loads all annotation files) and save it, so each worker only
    loads its own slice (keeps worker memory small)."""
    jobs = build_jobs(args.data, args.none_cap, args.no_gesture_cap, args.max_per_class, args.seed)
    cols = list(zip(*jobs))
    out = Path(args.out_dir) / "jobs.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{f: (np.array(c, np.float32) if f == "bbox" else np.array(c))
                                for f, c in zip(FIELDS, cols)},
                        settings=json.dumps({k: getattr(args, k) for k in
                                             ("none_cap", "no_gesture_cap", "max_per_class", "seed")}))
    print(f"{len(jobs)} jobs -> {out}")


def load_jobs(out_dir, i, k):
    p = Path(out_dir) / "jobs.npz"
    if not p.exists():
        raise SystemExit(f"{p} missing - run --plan first")
    with np.load(p, allow_pickle=False) as d:
        cols = [d[f][i - 1::k] for f in FIELDS]               # interleaved -> balanced shards
    return [tuple(x.item() if np.ndim(x) == 0 else x.tolist() for x in row) for row in zip(*cols)]


def run_shard(args):
    i, k = parse_shard(args.shard)
    mine = load_jobs(args.out_dir, i, k)
    out = Path(args.out_dir) / f"shard_{i:02d}of{k:02d}.npz"
    if out.exists() and not args.overwrite:
        print(f"{out} exists - skip (--overwrite to redo)")
        return
    det = Detector(args.model)
    n = len(mine)
    L = np.full((n, 21, 3), np.nan, np.float32)
    detected = np.zeros(n, bool)
    hand = np.empty(n, object)
    hscore = np.zeros(n, np.float32)
    nhands = np.zeros(n, np.int8)
    side = np.zeros(n, np.float32)
    t0 = time.time()
    img_cache = (None, None)
    for j, (src, label, rot, cls, image_id, b, box, user, lead) in enumerate(mine):
        path = Path(args.data) / "hagrid_500k" / f"train_val_{cls}" / f"{image_id}.jpg"
        if img_cache[0] != path:
            img_cache = (path, cv2.imread(str(path)))
        img = img_cache[1]
        hand[j] = ""
        if img is None:
            continue
        crop, side[j] = crop_box(img, box, args.pad, args.crop)
        r = det(rotate(crop, rot))
        if r is not None:
            L[j], hand[j], hscore[j], nhands[j] = r
            detected[j] = True
        if (j + 1) % 2000 == 0:
            el = time.time() - t0
            print(f"shard {i}/{k}: {j + 1}/{n}  {detected[:j + 1].mean():.1%} detected  "
                  f"{el / (j + 1) * 1000:.1f} ms/crop  eta {el / (j + 1) * (n - j - 1) / 60:.1f} min",
                  flush=True)
    col = lambda idx: np.array([m[idx] for m in mine]) if mine else np.array([])
    tmp = out.with_suffix(".tmp.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        tmp, landmarks=L, detected=detected, handedness=hand.astype(str), hand_score=hscore,
        n_hands=nhands, crop_side_px=side, crop_px=np.int32(args.crop), pad=np.float32(args.pad),
        source=col(0).astype(str), label=col(1).astype(str), rotation=col(2).astype(np.int16),
        image_class=col(3).astype(str), image_id=col(4).astype(str), box_idx=col(5).astype(np.int16),
        bbox=np.array([m[6] for m in mine], np.float32).reshape(-1, 4),
        user_id=col(7).astype(str), leading_hand=col(8).astype(str))
    os.replace(tmp, out)
    print(f"shard {i}/{k}: {n} crops, {detected.mean():.1%} detected, "
          f"{(time.time() - t0) / 60:.1f} min -> {out}")


def merge(args):
    files = sorted(Path(args.out_dir).glob("shard_*of*.npz"))
    ks = {f.stem.split("of")[1] for f in files}
    if len(ks) != 1:
        raise SystemExit(f"mixed shard counts in {args.out_dir}: {ks}")
    k = int(ks.pop())
    if len(files) != k:
        raise SystemExit(f"{len(files)} of {k} shards present")
    parts = [dict(np.load(f, allow_pickle=False)) for f in files]
    keys = [x for x in parts[0] if parts[0][x].ndim > 0]
    d = {x: np.concatenate([p[x] for p in parts]) for x in keys}
    order = np.lexsort((d["box_idx"], d["image_id"], d["source"]))   # deterministic order
    d = {x: v[order] for x, v in d.items()}
    d.update(crop_px=parts[0]["crop_px"], pad=parts[0]["pad"])
    np.savez_compressed(MERGED, **d)
    print(f"merged {k} shards -> {MERGED} ({len(order)} crops)\n")
    report(d)


def report(d):
    det = d["detected"]
    print(f"{'label':12s} {'crops':>7} {'detected':>9} {'rate':>7} {'users':>6}")
    for lab in LABELS:
        m = d["label"] == lab
        print(f"{lab:12s} {m.sum():7d} {det[m].sum():9d} {det[m].mean():7.1%} "
              f"{len(set(d['user_id'][m & det])):6d}")
    print(f"{'ALL':12s} {len(det):7d} {det.sum():9d} {det.mean():7.1%} {len(set(d['user_id'][det])):6d}")
    print("\nnone by source (crops, detected, rate):")
    m = d["label"] == "none"
    for src in sorted(set(d["source"][m])):
        s = d["source"] == src
        print(f"  {src:18s} {s.sum():6d} {det[s].sum():6d} {det[s].mean():6.1%}")
    print(f"\nunique user_ids: {len(set(d['user_id']))} total, {len(set(d['user_id'][det]))} with a "
          f"detected hand; crops with 2 hands found: {(d['n_hands'] == 2).mean():.1%}")


BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def debug_sheets(args, per_label=3):
    d = dict(np.load(MERGED, allow_pickle=False))
    rng = np.random.default_rng(args.seed)
    out_dir = ROOT / "debug"
    out_dir.mkdir(exist_ok=True)
    crop_px, pad = int(d["crop_px"]), float(d["pad"])
    for lab in LABELS:
        idx = np.flatnonzero((d["label"] == lab) & d["detected"])
        if lab == "none":      # show a spread of sources
            srcs = rng.permutation(sorted(set(d["source"][idx])))[:per_label]
            pick = [rng.choice(idx[d["source"][idx] == s]) for s in srcs]
        else:
            pick = rng.choice(idx, per_label, replace=False)
        tiles = []
        for j in pick:
            path = (Path(args.data) / "hagrid_500k" / f"train_val_{d['image_class'][j]}" /
                    f"{d['image_id'][j]}.jpg")
            crop, _ = crop_box(cv2.imread(str(path)), d["bbox"][j], pad, crop_px)
            crop = rotate(crop, int(d["rotation"][j]))
            big = cv2.resize(crop, (crop_px * 2, crop_px * 2))
            pts = [(int(x * crop_px * 2), int(y * crop_px * 2)) for x, y, _ in d["landmarks"][j]]
            for a, b in BONES:
                cv2.line(big, pts[a], pts[b], (0, 255, 0), 2)
            for q in pts:
                cv2.circle(big, q, 3, (0, 0, 255), -1)
            cv2.circle(big, pts[4], 7, (255, 0, 255), 2)                # thumb tip
            txt = [f"label: {lab}", f"src: {d['source'][j]}  rot {int(d['rotation'][j])}cw",
                   f"mp hand: {d['handedness'][j]}"]
            cv2.rectangle(big, (0, 0), (big.shape[1], 8 + 24 * len(txt)), (0, 0, 0), -1)
            for t_i, t in enumerate(txt):
                cv2.putText(big, t, (8, 24 + 24 * t_i), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(big)
        cv2.imwrite(str(out_dir / f"hagrid_{lab}.png"), np.hstack(tiles))
    print(f"wrote debug/hagrid_<label>.png for {LABELS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--model", default=str(ROOT / "models" / "hand_landmarker.task"))
    ap.add_argument("--shard", help="i/K: run worker i of K")
    ap.add_argument("--plan", action="store_true", help="build the job list (run once first)")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--report", action="store_true", help="report on the merged file")
    ap.add_argument("--count", action="store_true", help="only print how many crops per source")
    ap.add_argument("--pad", type=float, default=1.0, help="crop = box side x (1 + pad)")
    ap.add_argument("--crop", type=int, default=256, help="crop resized to this many px")
    ap.add_argument("--none-cap", type=int, default=1700, help="max boxes per 'none' source class")
    ap.add_argument("--no-gesture-cap", type=int, default=5000, help="max relaxed-hand boxes")
    ap.add_argument("--max-per-class", type=int, default=0, help="cap per target class (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.count:
        jobs = build_jobs(args.data, args.none_cap, args.no_gesture_cap, args.max_per_class, args.seed)
        c = Counter((j[1], j[0]) for j in jobs)
        for (lab, src), n in sorted(c.items()):
            print(f"{lab:12s} {src:18s} {n}")
        print("total", len(jobs))
    elif args.plan:
        plan(args)
    elif args.shard:
        run_shard(args)
    elif args.merge:
        merge(args)
    elif args.report:
        report(dict(np.load(MERGED, allow_pickle=False)))
    elif args.debug:
        debug_sheets(args)
    else:
        ap.error("give --shard i/K, --merge, --report, --debug or --count")


if __name__ == "__main__":
    main()
