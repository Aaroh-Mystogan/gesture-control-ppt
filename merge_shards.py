"""Merge shard files from `extract_ipn.py --shard i/K` into one feature file.

  python merge_shards.py                       # data/shards/motion_all_*ofK.npz -> data/motion_all.npz
  python merge_shards.py --shards-dir data/shards --stem motion_all --out data/motion_all.npz

Refuses to merge if any shard 1..K is missing, if several K values are present,
or if shards disagree on feature_version / kind / window_s / hz.
Shards are concatenated in order 1..K, which reproduces an unsharded run exactly.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np

from features import FEATURE_VERSION

PROJECT = Path(__file__).resolve().parent
CONCAT = ("X", "y", "source_label", "groups")
SAME = ("kind", "feature_version", "window_s", "hz")


def find_shards(shards_dir, stem):
    """Return {i: path} for one K; raise SystemExit if incomplete or ambiguous."""
    pat = re.compile(rf"^{re.escape(stem)}_(\d+)of(\d+)\.npz$")
    found = {}
    for p in Path(shards_dir).glob(f"{stem}_*of*.npz"):
        m = pat.match(p.name)
        if m:
            found.setdefault(int(m.group(2)), {})[int(m.group(1))] = p
    if not found:
        raise SystemExit(f"no shard files {stem}_<i>of<K>.npz in {shards_dir}")
    if len(found) > 1:
        raise SystemExit(f"shards for several K values in {shards_dir}: K={sorted(found)}; "
                         f"delete the stale ones")
    (k, shards), = found.items()
    missing = [i for i in range(1, k + 1) if i not in shards]
    if missing:
        raise SystemExit(f"missing shard(s) {missing} of K={k} in {shards_dir} - not merging")
    return k, [shards[i] for i in range(1, k + 1)]


def merge(paths):
    parts = [np.load(p, allow_pickle=False) for p in paths]
    ref = parts[0]
    for p, d in zip(paths, parts):
        for key in SAME:
            if key not in d.files:
                raise SystemExit(f"{p.name}: no '{key}' field - not merging")
            if str(d[key]) != str(ref[key]):
                raise SystemExit(f"{p.name}: {key}={d[key]} differs from {paths[0].name} "
                                 f"({ref[key]}) - not merging")
    if int(ref["feature_version"]) != FEATURE_VERSION:
        raise SystemExit(f"shards have feature_version {int(ref['feature_version'])}, "
                         f"features.py is {FEATURE_VERSION} - re-extract")

    out = {key: np.concatenate([d[key] for d in parts]) for key in CONCAT}
    out.update({key: ref[key] for key in SAME})
    videos = np.concatenate([d["videos"] for d in parts]) if all("videos" in d.files for d in parts) else None
    if videos is not None and len(set(videos)) != len(videos):
        dup = [v for v, c in Counter(videos).items() if c > 1]
        raise SystemExit(f"videos appear in more than one shard, e.g. {dup[:3]} - not merging")
    stats = {}
    if all("frames_total" in d.files for d in parts):
        stats["frames_total"] = sum(int(d["frames_total"]) for d in parts)
        stats["frames_hand"] = sum(int(d["frames_hand"]) for d in parts)
        seg_total, seg_used = Counter(), Counter()
        for d in parts:
            for key, t, u in zip(d["seg_keys"], d["seg_total"], d["seg_used"]):
                seg_total[str(key)] += int(t)
                seg_used[str(key)] += int(u)
        stats["seg_total"], stats["seg_used"] = seg_total, seg_used
    return out, videos, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", default=str(PROJECT / "data" / "shards"))
    ap.add_argument("--stem", default="motion_all")
    ap.add_argument("--out", default=None, help="default data/<stem>.npz")
    ap.add_argument("--expect-videos", type=int, default=None,
                    help="refuse to write unless the shards cover exactly this many videos")
    args = ap.parse_args()
    out_path = Path(args.out or PROJECT / "data" / f"{args.stem}.npz")

    k, paths = find_shards(args.shards_dir, args.stem)
    out, videos, stats = merge(paths)
    print(f"merging {k} shards from {args.shards_dir}")
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            nv = len(d["videos"]) if "videos" in d.files else "?"
            print(f"  {p.name}: {len(d['y'])} samples, {nv} videos")

    if videos is not None:
        print(f"videos: {len(videos)}")
        if args.expect_videos is not None and len(videos) != args.expect_videos:
            raise SystemExit(f"expected {args.expect_videos} videos, shards cover {len(videos)} - not writing")
    if stats:
        print(f"hand detected in {stats['frames_hand'] / max(stats['frames_total'], 1):.1%} "
              f"of {stats['frames_total']} frames")
        print("segments with usable windows:")
        for key in sorted(stats["seg_total"]):
            print(f"  {key:14s} {stats['seg_used'][key]:5d} / {stats['seg_total'][key]:5d}")

    print("samples per class:")
    for c, n in sorted(Counter(out["y"].tolist()).items()):
        print(f"  {c:12s} {n:6d}")
    print(f"total samples: {len(out['y'])}  (subjects: {len(set(out['groups'].tolist()))})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra = {"videos": videos} if videos is not None else {}
    np.savez_compressed(out_path, **out, **extra)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
