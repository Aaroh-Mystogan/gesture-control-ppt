import csv
import json

import numpy as np
import pytest

import record_own as ro


def test_schedule_counts_order_and_gaps():
    g = ["next", "prev", "pen_on"]
    s = ro.make_schedule(g, 3, seed=1, lead_in_s=10, gap_s=(8, 14))
    assert sorted(p["label"] for p in s) == sorted(g * 3)
    assert all(a["label"] != b["label"] for a, b in zip(s, s[1:]))
    assert s[0]["on"] == 10
    for a, b in zip(s, s[1:]):
        assert 8 - 1e-3 <= b["on"] - a["off"] <= 14 + 1e-3
    assert s == ro.make_schedule(g, 3, seed=1, lead_in_s=10, gap_s=(8, 14))
    assert s != ro.make_schedule(g, 3, seed=2, lead_in_s=10, gap_s=(8, 14))


def test_check_split_keeps_people_and_rooms_apart():
    rows = [{"session_id": "a", "participant": "P01", "split": "train", "room": "lab-a"}]
    ro.check_split(rows, "P01", "lab-a", "train")                 # same split: fine
    with pytest.raises(ValueError, match="participant"):
        ro.check_split(rows, "P01", "home", "test")
    with pytest.raises(ValueError, match="room"):
        ro.check_split(rows, "P02", "lab-a", "test")
    ro.check_split(rows, "P02", "lab-a", "test", allow_shared_room=True)


BASE = ["--location", "indoor", "--place", "Dorm Room", "--device", "laptop"]


def test_simple_details_and_consent_are_enforced():
    a = ro.parse_args(["--name", " Alex Smith "] + BASE + ["--consent-on-file"])
    assert (a.name, a.participant_id, a.place, a.hand, a.lighting, a.mode, a.reps, a.minutes) == \
        ("Alex Smith", "alex-smith", "Dorm Room", "right", "", "scripted", 3, 3.0)
    with pytest.raises(SystemExit):
        ro.parse_args(["--name", "Alex"] + BASE)                    # no consent flag
    with pytest.raises(SystemExit):
        ro.parse_args(["--name", "  "] + BASE + ["--consent-on-file"])     # empty name
    with pytest.raises(SystemExit):
        ro.parse_args(["--name", "Alex", "--location", "attic", "--place", "x", "--device", "laptop",
                       "--consent-on-file"])                        # not inside / outside
    with pytest.raises(SystemExit):
        ro.parse_args(["--name", "Alex"] + BASE + ["--reps", "9", "--consent-on-file"])
    assert ro.participant_id("José O'Neil") == "jos-o-neil"         # same rule as the website


def test_prompter_edges():
    p = ro.Prompter([{"label": "next", "on": 1.0, "off": 2.0},
                     {"label": "prev", "on": 2.0, "off": 3.0}])
    assert p.step(0.5) == (None, [])
    assert p.step(1.0) == (0, [("prompt_on", 0)])
    assert p.step(2.5) == (1, [("prompt_off", 0), ("prompt_on", 1)])
    assert p.step(9.0) == (None, [("prompt_off", 1)])


class FakeCam:
    def __init__(self, clock, fps=30):
        self.clock, self.dt = clock, 1.0 / fps

    def read(self):
        self.clock.t += self.dt
        return True, np.zeros((48, 64, 3), np.uint8)


class FakeClock:
    t = 100.0

    def __call__(self):
        return self.t


def test_session_logs_prompts_on_frame_clock_with_pause(tmp_path):
    clock = FakeClock()
    sched = [{"label": "next", "on": 1.0, "off": 2.0}, {"label": "pen_off", "on": 4.0, "off": 5.0}]
    keys = {}                     # frame count -> key, filled once frames exist

    def key_fn(view):
        n = len(sess.frames)
        return keys.get(n, -1)

    meta = {"name": "Alex", "participant_id": "alex", "mode": "scripted", "location": "indoor",
            "place": "r", "device": "laptop", "hand": "right", "lighting": "dim"}
    sess = ro.Session(tmp_path / "s", meta, sched, duration_s=6.0, cap=FakeCam(clock),
                      clock=clock, key_fn=key_fn, warmup_s=0.0)
    # pause at frame 76 (~2.5 s) for 30 frames (1 s), mark the last prompt bad at frame 80
    keys.update({76: ord(" "), 80: ord("x"), 106: ord(" ")})
    out = sess.run()

    assert out["status"] == "complete"
    ev = list(csv.DictReader(open(tmp_path / "s" / "events.csv")))
    frames = list(csv.DictReader(open(tmp_path / "s" / "frames.csv")))
    t_of = {int(f["frame"]): float(f["t"]) for f in frames}
    on = [e for e in ev if e["event"] == "prompt_on"]
    assert [e["label"] for e in on] == ["next", "pen_off"]
    # first prompt: first frame at or after 1.0 s; event frame/time agree with frames.csv
    assert 1.0 <= float(on[0]["t"]) < 1.0 + 1 / 30 + 1e-6
    assert float(on[0]["t"]) == t_of[int(on[0]["frame"])]
    # second prompt is shifted by the 1 s pause
    assert 5.0 - 1e-6 <= float(on[1]["t"]) < 5.0 + 2 / 30 + 1e-6
    assert [e["event"] for e in ev if e["event"] in ("pause", "resume", "mark_bad")] == \
        ["pause", "mark_bad", "resume"]
    assert out["marked_bad"] == [0]
    assert abs(out["duration_s"] - 7.0) < 0.1
    m = json.load(open(tmp_path / "s" / "meta.json"))
    assert m["status"] == "complete" and m["resolution"] == [64, 48]
    assert (tmp_path / "s" / m["video"]).stat().st_size > 0


def test_index_roundtrip(tmp_path):
    ro.append_index(tmp_path, {"session_id": "x", "name": "Alex Smith", "participant_id": "alex-smith",
                               "place": "lab-b", "extra": "ignored"})
    rows = ro.read_index(tmp_path)
    assert rows[0]["name"] == "Alex Smith" and "extra" not in rows[0]


def test_index_keeps_sessions_from_the_old_recorder(tmp_path):
    old = ("session_id,participant,split,mode,room,camera,lighting,hand,started,duration_s,"
           "n_prompts,n_marked_bad,status,path\n"
           "P01_scripted_1,P01,train,scripted,1,laptop,indoor,right,t,228.3,15,0,complete,train\\P01\n")
    (tmp_path / "sessions.csv").write_text(old)
    ro.append_index(tmp_path, {"session_id": "new", "name": "Sam", "location": "outdoor"})
    rows = ro.read_index(tmp_path)
    assert [r["session_id"] for r in rows] == ["P01_scripted_1", "new"]
    assert rows[0]["participant"] == "P01" and rows[0]["split"] == "train"      # old columns kept
    assert rows[1]["name"] == "Sam" and rows[1]["location"] == "outdoor"
    ro.append_index(tmp_path, {"session_id": "third"})                           # still readable
    assert len(ro.read_index(tmp_path)) == 3


def _form(**kw):
    v = {"name": "Alex Smith", "location": "indoor", "place": "dorm room", "device": "laptop",
         "hand": "right", "lighting": "", "mode": "scripted", "reps": "2", "camera_index": "0",
         "consent": True, "root": "unused"}
    v.update(kw)
    return v


def test_recorder_app_form_maps_to_record_own_args():
    import recorder_app as app
    a = ro.parse_args(app.build_argv(_form()))
    assert (a.name, a.participant_id, a.location, a.place, a.device, a.mode, a.reps, a.gestures) == \
        ("Alex Smith", "alex-smith", "indoor", "dorm room", "laptop", "scripted", 2, list(ro.COMMANDS))
    a = ro.parse_args(app.build_argv(_form(mode="talk", device="phone", hand="left", lighting="dim")))
    assert (a.mode, a.minutes, a.device, a.hand, a.lighting) == ("talk", 3.0, "phone", "left", "dim")
    assert app.validate(_form()) is None
    assert "consent" in app.validate(_form(consent=False))
    assert "name" in app.validate(_form(name=" "))
    assert "inside or outside" in app.validate(_form(location=""))
    assert "place" in app.validate(_form(place=""))
    assert "device" in app.validate(_form(device=""))
    assert "between 1 and 6" in app.validate(_form(reps="0"))
    assert "min" in app.session_estimate(_form()) and "3 min" in app.session_estimate(_form(mode="talk"))
    # labels shown in the app are the website's wording
    assert app.LOCATION_LABELS["indoor"] == "Inside (a room)" and app.DEVICE_LABELS["phone"] == "Phone"


def test_gesture_set_matches_pose_dataset_and_default_root():
    import extract_hagrid_pose as hp
    classes = {ro.GESTURES[g][2] for g in ro.GESTURES} - {"write"}   # write = rule-based
    assert classes <= set(hp.LABELS)
    assert ro.GESTURES["next"][2] == "thumb_right" and ro.GESTURES["prev"][2] == "thumb_left"
    assert ro.parse_args(["--name", "A"] + BASE + ["--consent-on-file"]).gestures == list(ro.COMMANDS)
    assert ro.DEFAULT_ROOT.name == "recordings"


def _hand(thumb_dir=None, fingers=(), pinch=False):
    """Synthetic RAW-image landmarks: wrist at the bottom, fingers point up."""
    p = np.zeros((21, 3))
    p[0] = (0.5, 0.8, 0)
    xs = (0.44, 0.5, 0.56, 0.62)
    for k, x in zip((5, 9, 13, 17), xs):                          # MCPs
        p[k] = (x, 0.6, 0)
    for k, x, n in zip((6, 10, 14, 18), xs, ("index", "middle", "ring", "pinky")):
        up = n in fingers
        p[k] = (x, 0.5 if up else 0.55, 0)                        # PIP
        p[k + 1] = (x, 0.45 if up else 0.62, 0)
        p[k + 2] = (x, 0.4 if up else 0.66, 0)                    # tip curls back when down
    p[1], p[2], p[3] = (0.42, 0.72, 0), (0.40, 0.66, 0), (0.40, 0.64, 0)
    p[4] = {None: (0.46, 0.62, 0), "img_right": (0.62, 0.66, 0), "img_left": (0.20, 0.66, 0),
            "up": (0.40, 0.40, 0)}[thumb_dir]
    if pinch:
        p[4] = p[8] = (0.40, 0.52, 0)
    return p


def test_describe_shape_reads_person_side_and_shapes():
    d = ro.describe_shape(_hand("img_left"))
    assert d["thumb"] == "YOUR RIGHT" and "NEXT" in d["guess"]   # image left = own right
    assert "PREVIOUS" in ro.describe_shape(_hand("img_right"))["guess"]
    assert "thumbs up" in ro.describe_shape(_hand("up"))["guess"]
    assert "fist" in ro.describe_shape(_hand(None))["guess"]
    assert "WRITE" in ro.describe_shape(_hand(None, ["index"]))["guess"]
    assert "PEN ON" in ro.describe_shape(_hand(None, ["middle", "ring", "pinky"], pinch=True))["guess"]


def test_app_always_shows_the_overlay():
    import recorder_app as app
    assert not ro.parse_args(app.build_argv(_form())).no_overlay


def test_pen_only_after_ok_sign_and_ink_stays_until_fist():
    ink = ro.InkCanvas(hold_s=1.0)
    W, F, OK = "index up -> WRITE", "fist -> PEN OFF + ERASE", "OK sign -> PEN ON"
    ink.update(0.0, W, (0.1, 0.1)); ink.update(0.1, F); ink.update(1.5, F)
    assert ink.strokes == [] and not ink.pen_on              # pen off: no ink, fist ignored
    ink.update(2.0, OK); ink.update(2.5, OK); assert not ink.pen_on   # too short
    assert ink.hold_progress(2.5) == ("ok", 0.5)
    ink.update(3.05, OK); assert ink.pen_on
    ink.update(3.1, W, (0.1, 0.1)); ink.update(3.2, W, (0.2, 0.2))
    ink.update(3.3, "other (no action)", (0.3, 0.3))       # pen lifted: stroke ends, ink stays
    ink.update(3.4, None)                                    # hand lost: ink stays
    ink.update(3.5, W, (0.5, 0.5))
    assert [len(st) for st in ink.strokes] == [2, 1]
    ink.update(4.0, F); ink.update(4.5, F); assert ink.strokes and ink.pen_on   # short fist
    ink.update(5.05, F)
    assert ink.strokes == [] and not ink.pen_on and ink.erases == 1
    ink.update(5.2, W, (0.4, 0.4)); assert ink.strokes == []  # pen off again


def test_tilted_sideways_thumb_and_smoother():
    h = _hand("img_left")
    h[4] = (0.247, 0.531, 0)                    # thumb 40 deg above horizontal, image left
    d = ro.describe_shape(h)
    assert d["thumb"] == "YOUR RIGHT" and "NEXT" in d["guess"] and d["thumb_angle"] == 140
    sm = ro.GuessSmoother(5)
    out = [sm(g) for g in ["A", "A", "B", "A", "B", "B", "B"]]
    assert out[3] == "A" and out[-1] == "B"     # single flickers don't change the label
