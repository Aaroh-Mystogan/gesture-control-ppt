import csv
import json

import cv2
import numpy as np

import import_web_sessions as iw
import record_own as ro


def _web_session(folder, sid, layout="drive"):
    """A tiny fake web-recorder session: 3 s of video at 10 fps + its JSON."""
    folder.mkdir(parents=True, exist_ok=True)
    vpath = folder / (f"{sid}/video.mp4" if layout == "drive" else f"{sid}.mp4")
    vpath.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(30):
        w.write(np.full((48, 64, 3), i * 8, np.uint8))
    w.release()
    data = {
        "meta": {"session_id": sid, "participant_name": "Alex Smith", "participant_id": "alex-smith",
                 "location": "outdoor", "place": "campus lawn", "device": "phone", "hand": "left",
                 "lighting": "", "mode": "gestures", "reps": 1, "seed": 5, "status": "stopped_early",
                 "consent_confirmed": True, "started": "2026-11-28T21:00:00Z"},
        "schedule": [{"label": "next", "on": 1.0, "off": 2.0}],
        "events": [{"t": 1.02, "event": "prompt_on", "label": "next", "prompt": 0},
                   {"t": 1.5, "event": "mark_bad", "label": "next", "prompt": 0},
                   {"t": 2.0, "event": "prompt_off", "label": "next", "prompt": 0}],
        "pen_events": [], "landmarks": [[0.5, "Right", [[0.1, 0.2, 0.0]] * 21]],
    }
    jpath = vpath.parent / "session.json" if layout == "drive" else folder / f"{sid}.json"
    jpath.write_text(json.dumps(data))
    return vpath


def test_import_both_layouts_matches_record_own_format(tmp_path):
    src, root = tmp_path / "src", tmp_path / "recordings"
    _web_session(src, "20261128-210000_alex-smith", "drive")
    _web_session(src, "20261128-220000_alex-smith", "download")
    found = iw.find_sessions(src)
    assert len(found) == 2
    for js, v in found:
        sid, msg = iw.import_one(js, v, root)
        assert msg.startswith("imported"), msg
    d = root / "20261128-210000_alex-smith"
    assert sorted(p.name for p in d.iterdir()) == \
        ["events.csv", "frames.csv", "landmarks_preview.json", "meta.json", "video.mp4"]
    frames = list(csv.DictReader(open(d / "frames.csv")))
    assert len(frames) == 30 and float(frames[0]["t"]) == 0.0
    t = {int(f["frame"]): float(f["t"]) for f in frames}
    ev = list(csv.DictReader(open(d / "events.csv")))
    assert [e["event"] for e in ev] == ["session_start", "prompt_on", "mark_bad", "prompt_off", "session_end"]
    on = ev[1]
    assert t[int(on["frame"])] <= float(on["t"]) < t[int(on["frame"]) + 1]   # frame on screen at that time
    m = json.loads((d / "meta.json").read_text())
    assert (m["source"], m["name"], m["location"], m["device"], m["mode"], m["status"], m["marked_bad"]) == \
        ("web_recorder", "Alex Smith", "outdoor", "phone", "scripted", "stopped", [0])
    assert m["n_frames"] == 30 and m["frames_mirrored"] is False
    rows = ro.read_index(root)
    assert [r["session_id"] for r in rows] == ["20261128-210000_alex-smith", "20261128-220000_alex-smith"]
    # running again skips both
    assert all(iw.import_one(js, v, root)[1].startswith("skipped") for js, v in found)
