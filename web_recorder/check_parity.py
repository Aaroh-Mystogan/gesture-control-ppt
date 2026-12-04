"""Check that the website's hand readout (logic.js) matches record_own.describe_shape.

  python web_recorder/check_parity.py        (needs Node.js on PATH)

Generates random synthetic hands (fist, thumbs in all directions, OK sign, index up, open
hand, others) at random rotations / sizes / positions, runs both implementations and
compares class, thumb direction and fingers. Expect 0 mismatches.
"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import record_own as ro  # noqa: E402

rng = np.random.default_rng(0)


def hand(ext, thumb_mode, pinch=False):
    P = np.zeros((21, 3))
    bases = {5: -0.30, 9: -0.10, 13: 0.10, 17: 0.28}
    for name, mcp in {"index": 5, "middle": 9, "ring": 13, "pinky": 17}.items():
        bx = bases[mcp]; P[mcp, :2] = [bx, -1.0]
        if name in ext:
            for k, L in enumerate([0.45, 0.30, 0.25], 1):
                P[mcp + k, :2] = P[mcp + k - 1, :2] + [rng.normal(0, .03), -L]
        else:
            P[mcp + 1, :2] = [bx, -1.25]; P[mcp + 2, :2] = [bx + .02, -0.95]; P[mcp + 3, :2] = [bx + .02, -0.80]
    P[1, :2] = [-0.25, -0.25]; P[2, :2] = [-0.45, -0.45]
    if thumb_mode == "tucked":
        P[3, :2] = [-0.35, -0.75]; P[4, :2] = [-0.15, -0.95]
    else:
        a = np.deg2rad({"up": 95, "down": -95, "imgright": 0, "imgleft": 180, "diag": 45}[thumb_mode])
        d = np.array([np.cos(a), -np.sin(a)])
        P[3, :2] = P[2, :2] + 0.35 * d; P[4, :2] = P[3, :2] + 0.35 * d
    if pinch:
        P[4, :2] = P[8, :2] = [-0.45, -1.15]
    return P


specs = [([], "tucked"), ([], "up"), ([], "down"), ([], "imgright"), ([], "imgleft"), (["index"], "tucked"),
         (["index", "middle", "ring", "pinky"], "imgleft"), (["middle", "ring", "pinky"], "up"),
         (["index", "middle"], "tucked"), (["index", "pinky"], "diag"), ([], "diag")]
cases = []
for _ in range(3000):
    ext, tm = specs[rng.integers(len(specs))]
    P = hand(ext, tm, pinch=(tm == "up" and ext == ["middle", "ring", "pinky"]))
    th = rng.uniform(-np.pi, np.pi) if rng.random() < .4 else rng.normal(0, .3)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    P[:, :2] = P[:, :2] @ R.T * rng.uniform(0.05, 0.2) + rng.uniform(0.3, 0.7, 2)
    P[:, :2] += rng.normal(0, 0.004, P[:, :2].shape)
    cases.append(P.round(5).tolist())

prefix = [("OK sign", "ok"), ("thumb right", "thumb_right"), ("thumb left", "thumb_left"), ("thumbs", "none"),
          ("fist", "fist"), ("index up", "write"), ("open hand", "none"), ("other", "none")]
py = []
for c in cases:
    d = ro.describe_shape(c)
    py.append([next(v for k, v in prefix if d["guess"].startswith(k)), d["thumb"], d["fingers"]])

with tempfile.TemporaryDirectory() as tmp:
    cj = Path(tmp) / "cases.json"; cj.write_text(json.dumps(cases))
    js = ("import {describeShape} from %s; import fs from 'fs';"
          "const c=JSON.parse(fs.readFileSync(%s));"
          "console.log(JSON.stringify(c.map(h=>{const d=describeShape(h);return [d.cls,d.thumb,d.fingers];})));"
          % (json.dumps((HERE / "logic.js").as_uri()), json.dumps(str(cj))))
    out = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, check=True).stdout
jsr = json.loads(out)
bad = [i for i, (a, b) in enumerate(zip(py, jsr)) if a != b]
print(f"{len(cases)} hands, {len(bad)} mismatches")
for i in bad[:10]:
    print(i, "python:", py[i], "js:", jsr[i])
sys.exit(1 if bad else 0)
