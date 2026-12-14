"""Rules vs trained classifier on YOUR recordings, with a fixed person split.

  python compare_models.py --val P1,P2 --test P3,P4 [--model-a models/pose_clf.joblib] [--model-b models/pose_clf_own.joblib]

* confidence floor of each model is chosen on the validation people (model B: its own validation
  people were used in training, so its floor is the one chosen for model A)
* every method is then run ONCE on the test people; per-prompt outcomes are saved so paired tests
  (exact McNemar on prompts, bootstrap over people for false triggers) can be reported.
"""
import argparse, json
from pathlib import Path
import joblib, numpy as np
import evaluate_own as E
from final_gestures import Rules
from pose_model import PoseClassifier

HERE = Path(__file__).parent


def load(path, conf):
    b = joblib.load(path)
    return PoseClassifier(b["model"], conf, name=b["name"])


def run(sessions, cache, rules=None, clf=None):
    return [E.evaluate_session(s, rules or Rules(), cache, clf) for s in sessions]


def prompt_outcomes(per):
    """flat list of (person, gesture, success 0/1) in a fixed order"""
    out = []
    for r in per:
        for g, d in sorted(r["event"]["prompts"].items()):
            out += [(r["person"], g, 1)] * d["ok"] + [(r["person"], g, 0)] * (d["n"] - d["ok"])
    return out


def mcnemar_exact(b, c):
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE / "recordings"))
    ap.add_argument("--cache", default=str(HERE / "own_data" / "landmarks_cache"))
    ap.add_argument("--val", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--model-a", default=str(HERE / "models" / "pose_clf.joblib"))
    ap.add_argument("--model-b", default="")
    ap.add_argument("--out", default=str(HERE / "results" / "compare_models.json"))
    a = ap.parse_args()
    sess = E.find_sessions(a.root)
    val = [s for s in sess if s["person"] in a.val.split(",")]
    test = [s for s in sess if s["person"] in a.test.split(",")]
    res = {"val_people": a.val, "test_people": a.test, "conf_grid": {}}

    # choose the confidence floor of model A on the validation people
    best = None
    for conf in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98):
        A = E.aggregate(run(val, a.cache, clf=load(a.model_a, conf)))
        s = E.score(A); res["conf_grid"][conf] = {"score": float(s)}
        print(f"  model A conf {conf}: validation score {s:.3f}")
        if best is None or s > best[0]:
            best = (s, conf)
    conf = best[1]
    print("chosen confidence floor:", conf)
    methods = {"rules": dict(rules=Rules()), "model_A_hagrid": dict(clf=load(a.model_a, conf))}
    if a.model_b:
        methods["model_B_hagrid_plus_own_val"] = dict(clf=load(a.model_b, conf))
    per_method = {}
    for name, kw in methods.items():
        per = run(test, a.cache, **kw)
        E.print_report(f"TEST - {name}", E.aggregate(per))
        per_method[name] = per
        res[name] = {"per_session": per}
    # paired comparison on prompts (same prompts, same order)
    base = prompt_outcomes(per_method["rules"])
    for name, per in per_method.items():
        if name == "rules":
            continue
        cur = prompt_outcomes(per)
        # per-prompt pairing needs identical order; outcomes are sorted by (session, gesture) so pair by position
        b = sum(1 for x, y in zip(base, cur) if x[2] == 0 and y[2] == 1)
        c = sum(1 for x, y in zip(base, cur) if x[2] == 1 and y[2] == 0)
        p = mcnemar_exact(b, c)
        print(f"\n{name} vs rules on {len(cur)} test prompts: model-only correct {b}, rules-only correct {c}, exact McNemar p = {p:.3f}")
        res[name]["mcnemar_vs_rules"] = {"model_only": b, "rules_only": c, "p": p}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print("saved", a.out)


if __name__ == "__main__":
    main()
