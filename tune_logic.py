"""Choose the confidence floor, hold times and stillness limit on the VALIDATION people only.

  python tune_logic.py --val P1,P2 [--model models/pose_clf.joblib]  -> results/tuned_logic.json
Runs the same grid for the rules and for the trained model so the comparison stays fair.
"""
import argparse, itertools, json
from dataclasses import replace
from pathlib import Path
import joblib, numpy as np
import evaluate_own as E
from final_gestures import LogicConfig, Rules
from pose_model import PoseClassifier

HERE = Path(__file__).parent
STILL = (None, 1.5, 1.0, 0.6, 0.4)
HOLD_SIDE = (0.8, 1.2, 1.6)          # next / prev hold (s)
HOLD_PEN = (2.0, 2.5)                # OK sign / fist hold (s)


def cfg_for(side, pen):
    return LogicConfig(hold_s={"next": side, "prev": side, "ok": pen, "fist": pen, "write": 0.3})


def grid_search(frames_by_conf, sessions, cache):
    best, rows = None, []
    for conf, frames in frames_by_conf.items():
        for still, side, pen in itertools.product(STILL, HOLD_SIDE, HOLD_PEN):
            per = [E.evaluate_session(s, Rules(), cache, cfg=cfg_for(side, pen), still_max=still, frames=frames[s["id"]])
                   for s in sessions]
            A = E.aggregate(per)
            sc = E.score(A)
            rec = [a["ok"] / a["n"] for a in A["gestures"].values() if a["n"]]
            ft = (A["ft"]["pen_off"] + A["ft"]["pen_on"]) / 2 / max(A["talk_min"], 1e-6)
            rows.append({"conf": conf, "still_max": still, "hold_side": side, "hold_pen": pen,
                         "recall": float(np.mean(rec)), "ft_per_min": float(ft), "score": float(sc)})
            if best is None or sc > best["score"]:
                best = rows[-1]
    return best, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE / "recordings"))
    ap.add_argument("--cache", default=str(HERE / "own_data" / "landmarks_cache"))
    ap.add_argument("--val", required=True)
    ap.add_argument("--model", default=str(HERE / "models" / "pose_clf.joblib"))
    ap.add_argument("--out", default=str(HERE / "results" / "tuned_logic.json"))
    a = ap.parse_args()
    val = [s for s in E.find_sessions(a.root) if s["person"] in a.val.split(",")]
    b = joblib.load(a.model)
    out = {}
    # rules (confidence does not apply)
    fr = {None: {s["id"]: E.frames_of(s, a.cache, Rules()) for s in val}}
    out["rules"], rows = grid_search(fr, val, a.cache)
    print("rules  best:", out["rules"])
    out["rules_grid"] = rows
    fr = {c: {s["id"]: E.frames_of(s, a.cache, clf=PoseClassifier(b["model"], c)) for s in val} for c in (0.6, 0.8, 0.9, 0.95)}
    out["model"], rows = grid_search(fr, val, a.cache)
    print("model  best:", out["model"])
    out["model_grid"] = rows
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for name in ("rules", "model"):
        top = sorted(out[name + "_grid"], key=lambda r: -r["score"])[:5]
        print(name, "top 5:"); [print("  ", r) for r in top]


if __name__ == "__main__":
    main()
