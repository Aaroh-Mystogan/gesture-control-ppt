"""Train the hand-shape classifier on HaGRID landmarks (public data), choose the model on held-out
HaGRID PEOPLE, then save it. Your own recordings are never used here unless --own-people is given
(then only those validation people's frames are added; test people are never touched).

  python train_pose.py                                   # model A: HaGRID only -> models/pose_clf.joblib
  python train_pose.py --own-people P1,P2 --out models/pose_clf_own.joblib   # model B: + own validation people

Classes: none, next, prev, ok, write, fist. HaGRID thumb_right/thumb_left (rotated like/dislike) =
next/prev, `one` = write, everything else = none.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import pose_model as pm
from final_gestures import CLASSES

HERE = Path(__file__).parent
LABEL_MAP = {"thumb_right": "next", "thumb_left": "prev", "fist": "fist", "ok": "ok", "none": "none"}


def load_hagrid(path):
    d = np.load(path, allow_pickle=True)
    det = d["detected"]
    P = d["landmarks"][det][:, :, :2].astype(np.float32)
    y = np.array([LABEL_MAP[v] for v in d["label"][det]], dtype=object)
    y[d["source"][det] == "one"] = "write"
    return P, y, d["user_id"][det]


def own_frames(root, people, cache_dir, settle=0.7, guard=(0.5, 1.5)):
    """Frames of the given own-recording people: prompt frames = the prompted shape, talking frames = none."""
    import evaluate_own as E
    Ps, ys = [], []
    for s in E.find_sessions(root):
        if s["person"] not in people:
            continue
        t, P = E.landmarks(s, cache_dir)
        has = ~np.isnan(P[:, 0, 0])
        wins = E.prompt_windows(s)
        lab = np.full(len(t), "", dtype=object)
        talk = np.ones(len(t), bool)
        for w in wins:
            talk &= ~((t >= w["on"] - guard[0]) & (t <= w["off"] + guard[1]))
            if w["complete"]:
                m = (t >= w["on"] + settle) & (t <= w["off"])
                lab[m] = E.PROMPT_SHAPE[w["label"]]
        lab[talk] = "none"
        k = has & (lab != "")
        Ps.append(P[k]); ys.append(lab[k])
    return np.concatenate(Ps), np.concatenate(ys)


def make_models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0)),
        "mlp_64": make_pipeline(StandardScaler(), MLPClassifier((64,), early_stopping=True, max_iter=60, random_state=0)),
        "mlp_128_64": make_pipeline(StandardScaler(), MLPClassifier((128, 64), early_stopping=True, max_iter=60, random_state=0)),
        "hgb": HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, max_leaf_nodes=31, random_state=0),
    }


def build_xy(P, y, rng, extra=None, extra_rep=3):
    Pa, ya = pm.augment(P, y, rng)
    if extra is not None:                         # own validation frames, repeated so they count
        Pe, ye = pm.augment(extra[0], extra[1], rng)
        Pa = np.concatenate([Pa] + [Pe] * extra_rep)
        ya = np.concatenate([ya] + [ye] * extra_rep)
    w = np.array([4 if v == "write" else 1 for v in ya])          # `one` is rare in HaGRID
    idx = np.repeat(np.arange(len(ya)), w)
    return pm.features(Pa[idx]), ya[idx].astype(str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "hagrid_pose.npz"))
    ap.add_argument("--out", default=str(HERE / "models" / "pose_clf.joblib"))
    ap.add_argument("--own-people", default="", help="own-recording people whose frames are added to training")
    ap.add_argument("--own-root", default=str(HERE / "recordings"))
    ap.add_argument("--cache", default=str(HERE / "own_data" / "landmarks_cache"))
    ap.add_argument("--only", default="", help="train just this model name (skip selection)")
    ap.add_argument("--report", default=str(HERE / "results" / "train_pose.json"))
    args = ap.parse_args()
    rng = np.random.RandomState(0)

    P, y, users = load_hagrid(args.data)
    print(f"HaGRID: {len(P)} hands, {len(set(users))} people; classes", {c: int((y == c).sum()) for c in CLASSES})
    extra = None
    if args.own_people:
        extra = own_frames(args.own_root, set(args.own_people.split(",")), args.cache)
        print("own frames added:", {c: int((extra[1] == c).sum()) for c in CLASSES})

    # person-grouped split: 80% of people train, 20% held out, to CHOOSE the model
    uu = np.unique(users); rng.shuffle(uu)
    held = set(uu[: len(uu) // 5])
    mh = np.array([u in held for u in users])
    Xtr, ytr = build_xy(P[~mh], y[~mh], rng, extra)
    Xho = pm.features(P[mh]); yho = y[mh].astype(str)
    print(f"train rows {len(Xtr)}, held-out people hands {len(Xho)}")

    report, best = {}, None
    models = make_models()
    for name, m in models.items():
        if args.only and name != args.only:
            continue
        t0 = time.time()
        m.fit(Xtr, ytr)
        pred = m.predict(Xho)
        f1 = f1_score(yho, pred, average="macro")
        rec = {c: float(np.mean(pred[yho == c] == c)) for c in CLASSES if (yho == c).any()}
        report[name] = {"macro_f1_heldout_people": float(f1), "recall": rec, "fit_s": round(time.time() - t0, 1)}
        print(f"{name:11s} macro F1 {f1:.3f}  recall {({k: round(v, 3) for k, v in rec.items()})}  ({time.time() - t0:.0f}s)", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, name)
    print("best on held-out HaGRID people:", best[1], round(best[0], 3))

    # refit the chosen model on ALL HaGRID people (+ own frames if given) and save
    Xall, yall = build_xy(P, y, rng, extra)
    final = make_models()[best[1]]
    final.fit(Xall, yall)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "name": best[1], "classes": list(final.classes_), "own_people": args.own_people,
                 "feature": "pose_model.features v1"}, args.out)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps({"chosen": best[1], "models": report, "own_people": args.own_people}, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
