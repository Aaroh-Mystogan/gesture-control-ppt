"""Extract pose features from HaGRIDv2 with MediaPipe.

We run MediaPipe ourselves (instead of using HaGRID's provided landmarks) so
training and test features come from exactly the same extractor.

Example:
  python extract_hagrid.py --images-root D:/hagrid/images \
      --annotations-root D:/hagrid/annotations --split train \
      --out data/pose_train.npz --max-per-class 4000
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from features import FEATURE_VERSION, pose_features
from landmarker import DEFAULT_MODEL, HandTracker

DEFAULT_CLASSES = ["palm", "fist", "like", "one", "no_gesture"]


def crop_box(img, bbox, pad):
    """bbox = [x, y, w, h] normalized, top-left origin (HaGRID/COCO style)."""
    H, W = img.shape[:2]
    x, y, w, h = bbox
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    side = max(w * W, h * H) * (1 + pad)
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return img[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-root", required=True)
    ap.add_argument("--annotations-root", required=True)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--image-pattern", default="{root}/{gesture}/{image_id}.jpg",
                    help="where images live; adjust to your download layout")
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    ap.add_argument("--max-per-class", type=int, default=4000)
    ap.add_argument("--pad", type=float, default=0.6, help="bbox expansion")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    targets = set(args.classes)
    ann_dir = Path(args.annotations_root) / args.split
    # Gesture files for our classes; no_gesture boxes also appear as the
    # "other hand" inside every gesture file, plus its own file in v2.
    files = [ann_dir / f"{c}.json" for c in targets if (ann_dir / f"{c}.json").exists()]
    if not files:
        raise SystemExit(f"No annotation files for {sorted(targets)} in {ann_dir}")

    jobs = []
    for f in files:
        gesture = f.stem
        for image_id, ann in json.loads(f.read_text()).items():
            for bbox, label in zip(ann["bboxes"], ann["labels"]):
                if label in targets:
                    jobs.append((gesture, image_id, bbox, label, ann.get("user_id", "")))
    random.Random(args.seed).shuffle(jobs)
    print(f"{len(jobs)} candidate boxes in {len(files)} files")

    X, y, users = [], [], []
    kept, tried, missing = Counter(), Counter(), 0
    by_img = defaultdict(list)
    for j in jobs:                       # group boxes per image (read once)
        by_img[(j[0], j[1])].append(j)

    with HandTracker(args.model, mode="image", min_detection=0.3) as tracker:
        for n, ((gesture, image_id), boxes) in enumerate(by_img.items()):
            boxes = [b for b in boxes if kept[b[3]] < args.max_per_class]
            if not boxes:
                continue
            path = args.image_pattern.format(root=args.images_root,
                                             gesture=gesture, image_id=image_id)
            img = cv2.imread(path)
            if img is None:
                missing += 1
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            for _, _, bbox, label, user in boxes:
                tried[label] += 1
                crop = crop_box(rgb, bbox, args.pad)
                if crop is None:
                    continue
                det = tracker.detect(crop)
                if det is None:
                    continue
                feat = pose_features(det[0], det[1], crop.shape[1], crop.shape[0])
                if feat is None:
                    continue
                X.append(feat); y.append(label); users.append(user)
                kept[label] += 1
            if n % 500 == 0:
                print(f"  {n} images | kept {dict(kept)}")
            if all(kept[c] >= args.max_per_class for c in targets):
                break

    print("\nper-class MediaPipe detection rate (report this in the write-up):")
    for c in sorted(targets):
        rate = kept[c] / tried[c] if tried[c] else 0
        print(f"  {c:12s} kept {kept[c]:6d} / tried {tried[c]:6d}  ({rate:.1%})")
    if missing:
        print(f"WARNING: {missing} images not found - check --image-pattern")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=np.array(X, np.float32), y=np.array(y),
                        groups=np.array(users), kind="pose",
                        feature_version=FEATURE_VERSION)
    print(f"saved {len(X)} samples -> {args.out}")


if __name__ == "__main__":
    main()
