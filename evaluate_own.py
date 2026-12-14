"""Accuracy on YOUR OWN recordings (the held-out people), for the final gesture set.

  python evaluate_own.py                              # every session in recordings/
  python evaluate_own.py --val P01,P02 --test P03,P04 # tune thresholds on val people, report on test people
  python evaluate_own.py --test P03,P04               # report on these people only, default rules

Ground truth is what the recorder logged: events.csv (prompt_on / prompt_off per gesture) and the
talking time between prompts. Each recording is replayed through the SAME rules and hold logic as
the live demo (final_gestures.py). No model is trained; with --val the only thing fitted is the
handful of rule thresholds, on the validation people, and test people are never touched.

Reported (per split):
  * frame level  - hand shape seen during each prompt vs the prompted shape, and how often a
                   gesture shape is seen while the person is just talking
  * event level  - did the right action fire during the prompt (recall, with a 95% Wilson interval),
                   wrong actions, latency, and FALSE TRIGGERS PER MINUTE of talking
Landmarks are cached in own_data/landmarks_cache/ so repeated runs are fast.
"""
import argparse
import csv
import itertools
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from final_gestures import GestureLogic, LogicConfig, Rules, classify_batch, hand_speed

HERE = Path(__file__).parent
PROMPT_SHAPE = {"next": "next", "prev": "prev", "pen_on": "ok", "pen_off": "fist", "write": "write"}
PROMPT_ACTION = {"next": "next", "prev": "prev", "pen_on": "pen_on", "pen_off": "pen_off_erase"}
SETTLE_S = 0.7            # time to get the hand into shape after the prompt appears
GUARD_BEFORE, GUARD_AFTER = 0.5, 1.5     # around a prompt: not counted as "just talking"
CFG = LogicConfig()


# ---------------------------------------------------------------- data
def find_sessions(root):
    out = []
    for d in sorted(Path(root).iterdir()):
        if d.is_dir() and (d / "meta.json").exists() and (d / "events.csv").exists() \
                and (d / "video.mp4").exists() and (d / "frames.csv").exists():
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            out.append({"dir": d, "id": meta["session_id"], "person": meta.get("participant_id", ""),
                        "mode": meta.get("mode", "scripted"), "meta": meta})
    return out


def landmarks(sess, cache_dir):
    """-> t (N,), P (N, 21, 2) pixels (NaN = no hand). Cached."""
    cache = Path(cache_dir) / f"{sess['id']}.npz"
    video = sess["dir"] / "video.mp4"
    if cache.exists() and cache.stat().st_mtime > video.stat().st_mtime:
        z = np.load(cache)
        return z["t"], z["P"]
    import cv2
    from landmarker import HandTracker
    ts = [float(r["t"]) for r in csv.DictReader(open(sess["dir"] / "frames.csv"))]
    cap = cv2.VideoCapture(str(video))
    t_out, P_out, last, i = [], [], -1, 0
    with HandTracker(mode="video") as tr:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t = ts[i] if i < len(ts) else i / 30.0
            ms = max(int(t * 1000), last + 1)
            last = ms
            h, w = f.shape[:2]
            det = tr.detect(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), ms)      # un-mirrored frame
            t_out.append(t)
            P_out.append(np.full((21, 2), np.nan, np.float32) if det is None
                         else det[0][:, :2] * np.array([w, h], np.float32))
            i += 1
    t, P = np.array(t_out), np.array(P_out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, t=t, P=P)
    return t, P


def prompt_windows(sess):
    """[{label, on, off, complete}] from events.csv. A prompt cut off by a pause / stop ends there
    and counts only if it lasted long enough for the hold."""
    rows = list(csv.DictReader(open(sess["dir"] / "events.csv")))
    wins, open_ = [], {}
    for k, r in enumerate(rows):
        t = float(r["t"])
        if r["event"] == "prompt_on":
            open_[r["prompt"]] = (r["label"], t, k)
        elif r["event"] == "prompt_off" and r["prompt"] in open_:
            lab, on, _ = open_.pop(r["prompt"])
            wins.append({"label": lab, "on": on, "off": t, "complete": True})
        elif r["event"] in ("pause", "stopped_by_researcher", "session_end", "stopped"):
            for lab, on, _ in open_.values():
                need = CFG.hold_s.get({"pen_on": "ok", "pen_off": "fist"}.get(lab, lab), 0.8) + SETTLE_S
                wins.append({"label": lab, "on": on, "off": t, "complete": (t - on) >= need})
            open_.clear()
    return sorted(wins, key=lambda w: w["on"])


# ---------------------------------------------------------------- evaluation of one session
def run_logic(t, labels, pen, cfg=None):
    """Replay with pen mode forced to `pen`. -> list of (time, action), writing flags per frame."""
    g, acts, writing = GestureLogic(cfg or CFG), [], np.zeros(len(t), bool)
    for i, (ti, lab) in enumerate(zip(t, labels)):
        g.pen = pen
        r = g.update(float(ti), lab)
        if r["action"]:
            acts.append((float(ti), r["action"]))
        writing[i] = r["writing"]
    return acts, writing


def frames_of(sess, cache_dir, rules=None, clf=None):
    """-> (t, P, has, per-frame labels, hand speed). Reusable across logic settings."""
    t, P = landmarks(sess, cache_dir)
    has = ~np.isnan(P[:, 0, 0])
    lab = np.full(len(t), "none", dtype=object)
    if has.any():
        lab[has] = clf.predict(P[has]) if clf is not None else classify_batch(P[has], rules or Rules())
    return t, P, has, lab, hand_speed(t, P)


def evaluate_session(sess, rules, cache_dir, clf=None, cfg=None, still_max=None, frames=None):
    t, P, has, lab, speed = frames if frames is not None else frames_of(sess, cache_dir, rules, clf)
    wins = prompt_windows(sess)
    done = [w for w in wins if w["complete"]]
    res = {"session": sess["id"], "person": sess["person"], "duration_s": float(t[-1] - t[0]),
           "prompts_total": len(wins), "prompts_used": len(done),
           "prompts_skipped": [f"{w['label']}@{w['on']:.1f}s" for w in wins if not w["complete"]],
           "frame": {}, "event": {}}

    # frame level, inside prompts (after the settle time)
    for w in done:
        m = (t >= w["on"] + SETTLE_S) & (t <= w["off"])
        exp = PROMPT_SHAPE[w["label"]]
        d = res["frame"].setdefault(w["label"], {"frames": 0, "hit": 0, "no_hand": 0, "seen": {}})
        d["frames"] += int(m.sum())
        d["hit"] += int(np.sum(has[m] & (lab[m] == exp)))
        d["no_hand"] += int((~has[m]).sum())
        for s in lab[m][has[m]]:
            d["seen"][s] = d["seen"].get(s, 0) + 1
    # talking time: everything not near a prompt (incomplete prompts also guarded)
    talk = np.ones(len(t), bool)
    for w in wins:
        talk &= ~((t >= w["on"] - GUARD_BEFORE) & (t <= w["off"] + GUARD_AFTER))
    res["talk_s"] = float(talk.sum() / max(1.0, (len(t) - 1) / max(1e-6, t[-1] - t[0])))
    th = talk & has
    res["frame"]["talking"] = {"frames_with_hand": int(th.sum()), "shape_seen": int((lab[th] != "none").sum()),
                               "by_shape": {s: int((lab[th] == s).sum()) for s in set(lab[th]) if s != "none"}}

    # event level
    lab_logic = lab if still_max is None else np.where(speed <= still_max, lab, "none")
    acts_off, _ = run_logic(t, lab_logic, pen=False, cfg=cfg)
    acts_on, writing_on = run_logic(t, lab_logic, pen=True, cfg=cfg)
    ev = {"prompts": {}, "false_triggers": {"pen_off": [], "pen_on": []}}
    for w in done:
        a = w["label"]
        lo, hi = w["on"], w["off"] + 0.5
        if a == "write":
            m = (t >= lo) & (t <= hi)
            ok = writing_on[m].sum() / max(1e-6, (len(t) - 1) / (t[-1] - t[0])) >= 0.5
            first = next((float(t[i] - w["on"]) for i in np.where(m & writing_on)[0][:1]), None)
            wrong = [x for x in acts_on if lo <= x[0] <= hi]
        else:
            src = acts_on if a == "pen_off" else acts_off
            hit = [x for x in src if lo <= x[0] <= hi and x[1] == PROMPT_ACTION[a]]
            ok = bool(hit)
            first = hit[0][0] - w["on"] if hit else None
            wrong = [x for x in src if lo <= x[0] <= hi and x[1] != PROMPT_ACTION[a]]
        d = ev["prompts"].setdefault(a, {"n": 0, "ok": 0, "wrong_action": 0, "latency_s": []})
        d["n"] += 1
        d["ok"] += int(ok)
        d["wrong_action"] += int(bool(wrong))
        if first is not None:
            d["latency_s"].append(round(float(first), 2))
    ti = lambda x: float(x[0])
    for name, acts in (("pen_off", acts_off), ("pen_on", acts_on)):
        for x in acts:
            if talk[np.searchsorted(t, x[0]).clip(0, len(t) - 1)]:
                ev["false_triggers"][name].append((round(ti(x), 2), x[1]))
    res["event"] = ev
    return res


# ---------------------------------------------------------------- aggregation
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def aggregate(results):
    A = {"sessions": len(results), "people": len({r["person"] for r in results}),
         "talk_min": sum(r["talk_s"] for r in results) / 60.0, "gestures": {}, "frame": {}, "ft": {"pen_off": 0, "pen_on": 0},
         "talk_frames": 0, "talk_shape": 0, "skipped": [x for r in results for x in r["prompts_skipped"]]}
    for r in results:
        for g, d in r["event"]["prompts"].items():
            a = A["gestures"].setdefault(g, {"n": 0, "ok": 0, "wrong": 0, "lat": []})
            a["n"] += d["n"]; a["ok"] += d["ok"]; a["wrong"] += d["wrong_action"]; a["lat"] += d["latency_s"]
        for g, d in r["frame"].items():
            if g == "talking":
                A["talk_frames"] += d["frames_with_hand"]; A["talk_shape"] += d["shape_seen"]
                continue
            a = A["frame"].setdefault(g, {"frames": 0, "hit": 0, "no_hand": 0, "seen": {}})
            a["frames"] += d["frames"]; a["hit"] += d["hit"]; a["no_hand"] += d["no_hand"]
            for s, c in d["seen"].items():
                a["seen"][s] = a["seen"].get(s, 0) + c
        for k in A["ft"]:
            A["ft"][k] += len(r["event"]["false_triggers"][k])
    return A


def print_report(title, A):
    print(f"\n=== {title}: {A['sessions']} session(s), {A['people']} person(s), "
          f"{A['talk_min']:.1f} min of talking ===")
    if A["skipped"]:
        print("  prompts skipped (cut short, too brief to judge):", ", ".join(A["skipped"]))
    print("  Event level (right action fired during the prompt):")
    tot_n = tot_ok = 0
    for g in ("next", "prev", "pen_on", "write", "pen_off"):
        a = A["gestures"].get(g)
        if not a:
            print(f"    {g:8s} no prompts"); continue
        lo, hi = wilson(a["ok"], a["n"])
        lat = f", median latency {np.median(a['lat']):.2f}s" if a["lat"] else ""
        print(f"    {g:8s} {a['ok']}/{a['n']} = {a['ok'] / a['n']:.0%}  (95% CI {lo:.0%}-{hi:.0%}), wrong action {a['wrong']}{lat}")
        tot_n += a["n"]; tot_ok += a["ok"]
    if tot_n:
        lo, hi = wilson(tot_ok, tot_n)
        print(f"    ALL      {tot_ok}/{tot_n} = {tot_ok / tot_n:.0%}  (95% CI {lo:.0%}-{hi:.0%})")
    if A["talk_min"] > 0:
        print(f"  False triggers while talking: pen off {A['ft']['pen_off']} ({A['ft']['pen_off'] / A['talk_min']:.2f}/min), "
              f"pen on {A['ft']['pen_on']} ({A['ft']['pen_on'] / A['talk_min']:.2f}/min)   [target < 0.1/min]")
    print("  Frame level (hand shape seen during the prompt):")
    for g, a in A["frame"].items():
        if a["frames"]:
            seen = ", ".join(f"{s} {c / a['frames']:.0%}" for s, c in sorted(a["seen"].items(), key=lambda x: -x[1])[:3])
            print(f"    {g:8s} correct {a['hit'] / a['frames']:.0%} of {a['frames']} frames, no hand {a['no_hand'] / a['frames']:.0%}  (saw: {seen})")
    if A["talk_frames"]:
        print(f"  While talking, a gesture shape is seen in {A['talk_shape'] / A['talk_frames']:.1%} of {A['talk_frames']} frames with a hand")
    n_prompts = sum(a["n"] for a in A["gestures"].values())
    if n_prompts < 30 or A["people"] < 3:
        print(f"  NOTE: only {n_prompts} usable prompts from {A['people']} person(s); too few for firm conclusions.")


def score(A):
    rec = [a["ok"] / a["n"] for a in A["gestures"].values() if a["n"]]
    ft = (A["ft"]["pen_off"] + A["ft"]["pen_on"]) / 2 / max(A["talk_min"], 1e-6)
    return (np.mean(rec) if rec else 0.0) - 0.5 * ft


def tune(val_sessions, cache_dir):
    grid = itertools.product([0.45, 0.55, 0.65], [0.85, 1.0, 1.2], [0.25, 0.30, 0.40], [0.95, 1.05])
    best = None
    for to, th, ok, cu in grid:
        r = replace(Rules(), thumb_out=to, thumb_horizontal=th, ok_pinch=ok, curled=cu)
        s = score(aggregate([evaluate_session(x, r, cache_dir) for x in val_sessions]))
        if best is None or s > best[0]:
            best = (s, r)
    return best[1], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE / "recordings"))
    ap.add_argument("--val", default="", help="participant ids used to choose thresholds")
    ap.add_argument("--test", default="", help="participant ids to report on (default: everyone not in --val)")
    ap.add_argument("--cache", default=str(HERE / "own_data" / "landmarks_cache"))
    ap.add_argument("--out", default=str(HERE / "results" / "own_eval.json"))
    args = ap.parse_args()

    sessions = find_sessions(args.root)
    if not sessions:
        raise SystemExit(f"no sessions with video + events in {args.root}")
    val_ids = {x for x in args.val.split(",") if x}
    test_ids = {x for x in args.test.split(",") if x}
    val = [s for s in sessions if s["person"] in val_ids]
    test = [s for s in sessions if (s["person"] in test_ids if test_ids else s["person"] not in val_ids)]
    if val_ids and not val:
        raise SystemExit(f"no sessions for validation people {sorted(val_ids)}")
    if val_ids & {s["person"] for s in test}:
        raise SystemExit("a person is in both --val and --test")
    print("people found:", ", ".join(sorted({s["person"] for s in sessions})))
    rules = Rules()
    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "default_rules": asdict(rules)}
    if val:
        tuned, s = tune(val, args.cache)
        print(f"thresholds chosen on validation people {sorted(val_ids)}: {asdict(tuned)}  (score {s:.3f})")
        print_report("VALIDATION, default rules", aggregate([evaluate_session(x, rules, args.cache) for x in val]))
        print_report("VALIDATION, tuned rules", aggregate([evaluate_session(x, tuned, args.cache) for x in val]))
        out["tuned_rules"] = asdict(tuned)
        rules_for_test = tuned
        print_report("TEST, default rules", aggregate([evaluate_session(x, rules, args.cache) for x in test]))
    else:
        rules_for_test = rules
    per = [evaluate_session(x, rules_for_test, args.cache) for x in test]
    A = aggregate(per)
    print_report("TEST" + (", tuned rules" if val else ""), A)
    out["test"] = {"people": sorted({s["person"] for s in test}), "per_session": per}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
