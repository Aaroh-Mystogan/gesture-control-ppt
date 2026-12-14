"""Event-level evaluation on IPN Hand with out-of-fold models.

Every IPN video is replayed frame by frame at its real frame rate through the
same path as controller.py (window ending at each frame -> motion_features ->
classifier -> gating.Gate, track cleared after each action). Each subject is
scored by a model from a fold that never saw that subject (same GroupKFold
folds as train.py --cv). Uses cached tracks only, no MediaPipe.

  python evaluate_ipn_events.py --model rf
  python evaluate_ipn_events.py --model mlp --cap-per-class 1500 --thresholds 0.5 0.6 --confirm 0.15

Per gesture: % of annotated gestures that triggered the right action,
% that triggered a wrong action, and false triggers per minute during
non-gesture (D0X) segments and during other IPN gestures (hard negatives).
There is no pose model in this evaluation, so the swipe palm gate is OFF
(that layer can only reduce false triggers further).
"""
import argparse
import csv
import time
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from build_motion_dataset import load_segments, track_samples
from extract_ipn import (DEFAULT_ANNOT_DIR, DEFAULT_TRACKS, LABEL_MAP, SPLIT_FILES,
                         load_track, subject_id, track_path)
from features import MAX_GAP_S, MOTION_WINDOW_S, resample_window
from gating import SWIPE_ACTIONS, Gate, GateConfig
from motion_models import model_input, single_thread
from train import MODELS, cv_folds, fit, load_inputs

PROJECT = Path(__file__).resolve().parent
TARGET_CODES = {c for c, lab in LABEL_MAP.items() if lab != "none"}   # G05 G06 G10 G11


class VideoReplay:
    """Per-frame classifier output for one video, with exact recomputation of
    the windows the live controller would build after clearing its track."""

    def __init__(self, track, model, classes, window_s=MOTION_WINDOW_S):
        self.window_s = window_s
        self.lookback = window_s + MAX_GAP_S                 # window support
        self.times, self.samples = track_samples(track)
        self.fps = float(track["fps"])
        self.n = int(track["n_frames"])
        self.t = np.arange(self.n) / self.fps
        self.model, self.classes = model, np.asarray(classes)
        self.label, self.conf = self._predict(self.t, after=-np.inf)
        self._cache = {}

    def _windows(self, ts, after):
        feats, idx = [], []
        for j, t in enumerate(ts):
            lo = np.searchsorted(self.times, max(t - self.lookback - 1e-6, after), side="right")
            hi = np.searchsorted(self.times, t + 1e-6, side="right")
            w = (resample_window(self.times[lo:hi], self.samples[lo:hi], t, self.window_s)
                 if hi - lo >= 3 else None)
            f = model_input(self.model, w) if w is not None else None
            if f is not None:
                feats.append(f)
                idx.append(j)
        return feats, idx

    def _predict(self, ts, after):
        label = np.full(len(ts), None, dtype=object)
        conf = np.zeros(len(ts))
        feats, idx = self._windows(ts, after)
        if feats:
            p = self.model.predict_proba(np.array(feats))
            label[idx] = self.classes[p.argmax(1)]
            conf[idx] = p.max(1)
        return label, conf

    def after_clear(self, clear_i):
        """Predictions for frames following a track.clear() at frame clear_i."""
        if clear_i not in self._cache:
            t_a = self.t[clear_i]
            stop = min(self.n, int(np.searchsorted(self.t, t_a + self.lookback + 1e-9, side="right")))
            frames = np.arange(clear_i + 1, stop)
            # live track keeps only frames appended AFTER the clear (time > t_a)
            self._cache[clear_i] = (frames[0] if len(frames) else stop,
                                    *self._predict(self.t[frames], after=t_a + 1e-9))
        return self._cache[clear_i]

    def run(self, cfg):
        """Replay through a fresh Gate. Returns [(time_s, action)]."""
        gate = Gate(cfg, motion_negative="none", window_s=self.window_s)
        events, clear = [], None
        for i in range(self.n):
            t = self.t[i]
            if clear is not None and t - self.lookback <= self.t[clear]:
                first, lab, cf = self.after_clear(clear)
                lab, cf = lab[i - first], cf[i - first]
            else:
                lab, cf = self.label[i], self.conf[i]
            action = gate.update(t, None, None if lab is None else (lab, cf))
            if action:
                events.append((t, action))
                clear = i
        return events


def score_video(events, segments, fps, cfg, tol_s):
    """Match actions to annotated gestures; leftover actions are false triggers."""
    res = {"det": defaultdict(int), "wrong": defaultdict(int), "n": defaultdict(int),
           "fp_d0x": 0, "fp_other": 0, "fp_unlabelled": 0, "fp_actions": defaultdict(int),
           "min_d0x": 0.0, "min_other": 0.0}
    seg_t = [(r["label"], (r["start"] - 1) / fps, r["end"] / fps) for r in segments]
    targets = [(lab, a, b + tol_s) for lab, a, b in seg_t if lab in TARGET_CODES]
    used = set()
    for lab, a, b in targets:
        want = cfg.motion_actions[LABEL_MAP[lab]]
        hits = [k for k, (t, _) in enumerate(events) if a <= t <= b]
        used.update(hits)
        res["n"][lab] += 1
        res["det"][lab] += any(events[k][1] == want for k in hits)
        res["wrong"][lab] += any(events[k][1] != want for k in hits)
    for k, (t, action) in enumerate(events):
        if k in used:
            continue
        seg = next((lab for lab, a, b in seg_t if a <= t < b), None)
        key = "fp_unlabelled" if seg is None else "fp_d0x" if seg == "D0X" else "fp_other"
        res[key] += 1
        res["fp_actions"][action] += 1
    # exposure time: segment time not inside a target's match window
    for lab, a, b in seg_t:
        if lab in TARGET_CODES:
            continue
        dur = b - a
        for _, ta, tb in targets:
            dur -= max(0.0, min(b, tb) - max(a, ta))
        res["min_d0x" if lab == "D0X" else "min_other"] += max(dur, 0.0) / 60
    return res


def eval_video(track_file, segments, model, configs, tol_s, window_s=MOTION_WINDOW_S,
               gate_kw=None):
    """All gate configs for one video -> [score dict per config]."""
    rep = VideoReplay(load_track(track_file), model, model.classes_, window_s)
    out = []
    for th, cf in configs:
        cfg = GateConfig(motion_threshold=th, motion_confirm_s=cf, use_pose_gate=False,
                         motion_actions=dict(SWIPE_ACTIONS),
                         **(gate_kw or {}))
        out.append(score_video(rep.run(cfg), segments, rep.fps, cfg, tol_s))
    return out


def summarize(results):
    tot = {"det": defaultdict(int), "wrong": defaultdict(int), "n": defaultdict(int),
           "fp_actions": defaultdict(int)}
    for key in ("fp_d0x", "fp_other", "fp_unlabelled", "min_d0x", "min_other"):
        tot[key] = sum(r[key] for r in results)
    for r in results:
        for key in ("det", "wrong", "n", "fp_actions"):
            for k, v in r[key].items():
                tot[key][k] += v
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(PROJECT / "data" / "motion_all.npz"))
    ap.add_argument("--tracks-dir", default=str(DEFAULT_TRACKS))
    ap.add_argument("--model", default="rf", choices=MODELS)
    ap.add_argument("--boost", default="hgb", choices=["hgb", "lgbm"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--mirror", action="store_true",
                    help="mirror-augment each training fold (as train.py --mirror)")
    ap.add_argument("--tag", default="", help="extra name for the output csv")
    ap.add_argument("--cap-per-class", type=int, default=20000)
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--confirm", type=float, nargs="+", default=[0.0, 0.1, 0.15, 0.25, 0.35])
    ap.add_argument("--tolerance", type=float, default=0.5,
                    help="an action up to this many s after a gesture's end still counts for it")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--no-opposite-block", action="store_true",
                    help="ablation: don't block the opposite action after an action")
    ap.add_argument("--max-fp", type=float, default=1.0,
                    help="operating point = best mean detection with <= this many false "
                         "triggers/min during non-gesture (D0X) time")
    ap.add_argument("--jobs", type=int, default=8, help="parallel worker processes (~300 MB each)")
    args = ap.parse_args()

    X, y, groups, kind, extra, window_s = load_inputs(args.data, args.model, args.mirror)
    window_s = window_s or MOTION_WINDOW_S
    by_video = load_segments([str(DEFAULT_ANNOT_DIR / f) for f in SPLIT_FILES["all"]])
    videos_by_subject = defaultdict(list)
    for v in sorted(by_video):
        videos_by_subject[subject_id(v)].append(v)
    train_args = Namespace(cap_per_class=args.cap_per_class, augment=False, model=args.model,
                           seed=args.seed, boost=args.boost, epochs=args.epochs)
    rng = np.random.default_rng(args.seed)          # same sequence as train.py --cv
    configs = [(th, cf) for th in args.thresholds for cf in args.confirm]
    per_cfg = defaultdict(list)
    t_start = time.time()

    for k, (tr, te) in enumerate(cv_folds(X, y, groups, args.cv, args.seed), 1):
        ex = (extra[0][tr], extra[1][tr]) if extra is not None else None   # training fold only
        model = single_thread(fit(X[tr], y[tr], train_args, rng, kind, ex))
        held_out = sorted(set(groups[te]))
        vids = [v for s in held_out for v in videos_by_subject[s]]
        scored = Parallel(n_jobs=args.jobs)(
            delayed(eval_video)(str(track_path(args.tracks_dir, v)), by_video[v], model,
                                configs, args.tolerance, window_s,
                                {"use_opposite_block": not args.no_opposite_block}) for v in vids)
        for per_video in scored:
            for c, res in zip(configs, per_video):
                per_cfg[c].append(res)
        print(f"  fold {k}: {len(held_out)} subjects, {len(vids)} videos "
              f"({time.time() - t_start:.0f} s)", flush=True)

    codes = sorted(TARGET_CODES)
    names = {c: LABEL_MAP[c] for c in codes}
    print(f"\nmodel={args.model} cap={args.cap_per_class} window={window_s:g}s  opposite block "
          f"{'OFF' if args.no_opposite_block else 'ON'}, pose gate OFF, cooldown "
          f"{GateConfig().cooldown_s}s, match tolerance {args.tolerance}s, "
          f"out-of-fold over {sum(len(v) for v in videos_by_subject.values())} videos")
    head = "".join(f"{names[c][:11]:>12}" for c in codes)
    print(f"{'thr':>5} {'conf_s':>6} |{head} {'mean':>6} | {'wrong%':>6} | {'FP/min D0X':>10} {'FP/min oth':>10}")
    rows = []
    for (th, cf), res in per_cfg.items():
        s = summarize(res)
        det = [s["det"][c] / max(s["n"][c], 1) for c in codes]
        wrong = sum(s["wrong"].values()) / max(sum(s["n"].values()), 1)
        fp_d = s["fp_d0x"] / max(s["min_d0x"], 1e-9)
        fp_o = s["fp_other"] / max(s["min_other"], 1e-9)
        print(f"{th:5.2f} {cf:6.2f} |" + "".join(f"{d:12.1%}" for d in det)
              + f" {np.mean(det):6.1%} | {wrong:6.1%} | {fp_d:10.2f} {fp_o:10.2f}")
        rows.append({"threshold": th, "confirm_s": cf,
                     **{f"detected_{names[c]}": round(d, 4) for c, d in zip(codes, det)},
                     "detected_mean": round(float(np.mean(det)), 4),
                     **{f"wrong_{names[c]}": round(s["wrong"][c] / max(s["n"][c], 1), 4) for c in codes},
                     "wrong_all": round(wrong, 4), "fp_per_min_d0x": round(fp_d, 3),
                     "fp_per_min_other_gestures": round(fp_o, 3),
                     "fp_unlabelled": s["fp_unlabelled"],
                     "fp_actions": dict(s["fp_actions"]),
                     "minutes_d0x": round(s["min_d0x"], 2), "minutes_other": round(s["min_other"], 2)})
    ok = [r for r in rows if r["fp_per_min_d0x"] <= args.max_fp]
    if ok:
        b = max(ok, key=lambda r: (r["detected_mean"], -r["fp_per_min_d0x"]))
        print(f"\nOPERATING POINT (best detection, <= {args.max_fp} FP/min non-gesture): "
              f"threshold {b['threshold']} confirm {b['confirm_s']}s -> detected "
              f"{b['detected_mean']:.1%}, wrong {b['wrong_all']:.1%}, "
              f"FP/min {b['fp_per_min_d0x']:.2f}, other-gesture FP/min {b['fp_per_min_other_gestures']:.2f}")
    print("(wrong% = annotated gestures during which a different action fired; "
          "FP/min oth = during other IPN gestures, e.g. pointing/clicking)")
    out = Path(args.out_csv or PROJECT / "results" / f"ipn_events_{args.model}{'_' + args.boost if args.model == 'ensemble' else ''}"
               f"{'_mirror' if args.mirror else ''}{args.tag}_cap{args.cap_per_class}_w{window_s:g}"
               f"{'_noblock' if args.no_opposite_block else ''}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
