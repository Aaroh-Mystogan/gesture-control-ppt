"""Train the pose or motion classifier on public data.

Our own recordings are the test set, so all public data can go into training.
Settings (model type, class cap, augmentation, threshold) are chosen with --cv:
k-fold cross-validation grouped by subject, so no person is in both sides of a
fold. The final model is then fit on ALL the data.

  python train.py --train data/motion_all_w1.5.npz --cv 5 --negative none --model rf --out models/motion.joblib
  python train.py --train data/motion_all_w1.5.npz --cv 5 --negative none --model rf --mirror ...
  python train.py ... --model hgb | lgbm | ensemble --boost hgb | cnn
  python train.py --train data/pose_train.npz --val data/pose_val.npz \
      --negative no_gesture --augment --out models/pose.joblib

Motion models (motion_models.py): mlp, rf, hgb (HistGradientBoosting), lgbm,
ensemble (soft vote of rf + mlp + --boost), cnn (1D temporal CNN on the raw
landmark window, PyTorch; mirror/rotation/scale/time-stretch augmentation built in).

--mirror (feature models): each TRAINING fold also gets left-right mirrored
copies of its windows with swipe_left/swipe_right swapped. Held-out folds are
never augmented.

--gate-threshold / --gate-confirm store the gate operating point (chosen with
evaluate_ipn_events.py) in the model file; controller.py and
webcam_motion_test.py use it.
"""
import argparse

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from features import FEATURE_VERSION, augment_pose, motion_features
from motion_models import make_model, mirror_labels, mirror_window

MODELS = ["mlp", "rf", "hgb", "lgbm", "ensemble", "cnn"]


def load(path):
    d = np.load(path, allow_pickle=False)
    if int(d["feature_version"]) != FEATURE_VERSION:
        raise SystemExit(f"{path}: features v{int(d['feature_version'])}, "
                         f"code is v{FEATURE_VERSION} - re-run extraction")
    groups = d["groups"] if "groups" in d.files else np.array([""] * len(d["y"]))
    return d["X"], d["y"], groups, str(d["kind"])


def load_inputs(path, model, mirror):
    """-> X (model input), y, groups, kind, (X_mirror, y_mirror) or None, window_s.
    cnn uses the raw windows (it mirrors inside its own augmentation)."""
    X, y, groups, kind = load(path)
    with np.load(path, allow_pickle=False) as d:
        window_s = float(d["window_s"]) if "window_s" in d.files else None
        W = d["W"] if "W" in d.files else None
    needs_w = model == "cnn" or mirror
    if needs_w and W is None:
        raise SystemExit(f"{path} has no raw windows (W) - rebuild it with build_motion_dataset.py")
    if model == "cnn":
        return W.reshape(len(W), -1), y, groups, kind, None, window_s
    extra = None
    if mirror:
        Wm = mirror_window(W)
        extra = (np.array([motion_features(w) for w in Wm], np.float32), mirror_labels(y))
    return X, y, groups, kind, extra, window_s


def balance(X, y, rng, cap):
    idx = []
    for c in np.unique(y):
        ci = np.flatnonzero(y == c)
        idx.extend(rng.choice(ci, size=min(cap, len(ci)), replace=False))
    idx = np.array(idx)
    return X[idx], y[idx]


def fit(X, y, args, rng, kind, extra=None):
    """Cap classes, add augmented training copies, train.
    extra = (X_aug, y_aug) for THIS training set only (never the held-out fold)."""
    X, y = balance(X, y, rng, args.cap_per_class)
    if extra is not None:
        X = np.concatenate([X, extra[0]])
        y = np.concatenate([y, extra[1]])
    if getattr(args, "augment", False):
        if kind != "pose":
            raise SystemExit("--augment is for pose features only")
        n = len(X)
        X = augment_pose(X, rng)
        y = np.tile(y, len(X) // n)
    return make_model(args.model, args.seed, getattr(args, "boost", "hgb"),
                      getattr(args, "epochs", 40)).fit(X, y)


def cv_folds(X, y, groups, k, seed):
    if len(set(groups)) >= k and "" not in set(groups):
        print(f"{k}-fold CV grouped by subject ({len(set(groups))} subjects)")
        return list(GroupKFold(n_splits=k).split(X, y, groups))
    print("WARNING: no subject groups in file - plain stratified CV (optimistic)")
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y))


def report(y_true, proba, classes, negative, title):
    pred = classes[proba.argmax(1)]
    print(f"\n===== {title} =====")
    print(classification_report(y_true, pred, digits=3))
    print("confusion matrix (rows = true):", [str(c) for c in classes])
    print(confusion_matrix(y_true, pred, labels=classes))
    print(f"macro F1: {f1_score(y_true, pred, average='macro'):.3f}")
    threshold_sweep(proba, classes, y_true, negative)


def threshold_sweep(proba, classes, y_true, negative):
    neg = y_true == negative
    pred = classes[proba.argmax(1)]
    conf = proba.max(1)
    print(f"\n{'thresh':>7} {'gesture recall':>15} {'false-fire rate':>16}")
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        fires = (pred != negative) & (conf >= t)
        recall = np.mean(fires[~neg] & (pred[~neg] == y_true[~neg])) if (~neg).any() else 0
        false_fire = np.mean(fires[neg]) if neg.any() else 0
        print(f"{t:7.2f} {recall:15.1%} {false_fire:16.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", help="separate validation file (optional)")
    ap.add_argument("--cv", type=int, default=0,
                    help="k-fold CV grouped by subject on --train (use when there is no --val)")
    ap.add_argument("--negative", required=True, help="no_gesture (pose) or none (motion)")
    ap.add_argument("--model", default="mlp", choices=MODELS)
    ap.add_argument("--boost", default="hgb", choices=["hgb", "lgbm"],
                    help="boosting member of --model ensemble")
    ap.add_argument("--epochs", type=int, default=40, help="cnn only")
    ap.add_argument("--mirror", action="store_true",
                    help="motion: add mirrored training copies (swipe labels swapped)")
    ap.add_argument("--augment", action="store_true", help="pose only")
    ap.add_argument("--cap-per-class", type=int, default=20000)
    ap.add_argument("--gate-threshold", type=float, default=None,
                    help="store this motion_threshold operating point in the model file")
    ap.add_argument("--gate-confirm", type=float, default=None,
                    help="store this motion_confirm_s operating point in the model file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.val and not args.cv:
        raise SystemExit("give --val FILE or --cv K so the model is evaluated before use")

    rng = np.random.default_rng(args.seed)
    X, y, groups, kind, extra, window_s = load_inputs(args.train, args.model, args.mirror)
    print(f"{kind}: {len(X)} samples, classes "
          f"{({str(c): int(n) for c, n in zip(*np.unique(y, return_counts=True))})}, "
          f"model {args.model}{' +mirror' if extra is not None else ''}")

    if args.cv:
        classes = np.unique(y)
        oof = np.zeros((len(X), len(classes)))
        for k, (tr, te) in enumerate(cv_folds(X, y, groups, args.cv, args.seed), 1):
            ex = (extra[0][tr], extra[1][tr]) if extra is not None else None
            m = fit(X[tr], y[tr], args, rng, kind, ex)
            p = m.predict_proba(X[te])
            oof[np.ix_(te, np.searchsorted(classes, m.classes_))] = p
            print(f"  fold {k}: macro F1 {f1_score(y[te], m.classes_[p.argmax(1)], average='macro'):.3f}",
                  flush=True)
        report(y, oof, classes, args.negative, "cross-validation (out-of-fold, unseen subjects)")

    clf = fit(X, y, args, rng, kind, extra)          # final model on ALL training data
    if args.val:
        Xva, yva, _, _ = load(args.val)
        report(yva, clf.predict_proba(Xva), clf.classes_, args.negative, "validation file")

    gate = {k: v for k, v in (("motion_threshold", args.gate_threshold),
                              ("motion_confirm_s", args.gate_confirm)) if v is not None}
    joblib.dump({"model": clf, "classes": list(clf.classes_), "kind": kind,
                 "window_s": window_s,   # motion: live code must use this window length
                 "input": getattr(clf, "input_kind", "features"),
                 "gate": gate,           # operating point chosen on IPN (evaluate_ipn_events.py)
                 "negative": args.negative, "feature_version": FEATURE_VERSION,
                 "trained_on": args.train, "settings": vars(args)}, args.out)
    print(f"\nfinal model trained on all {len(X)} samples -> {args.out}")


if __name__ == "__main__":
    main()
